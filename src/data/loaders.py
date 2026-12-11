"""Task-aware PyTorch datasets and padded DataLoaders for LID, sentiment, and multitask training."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import tag_tokens, tokenize

SENTIMENT_IDS: Dict[str, int] = {"Positive": 0, "Negative": 1, "Neutral": 2}
LID_IDS: Dict[str, int] = {"AR": 0, "EN": 1, "OTHER_NE": 2}


def load_vocab(path: Union[str, Path]) -> Dict[str, int]:
    """Load a tab-separated vocabulary file into a token -> ID dictionary."""
    vocab: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            token, idx = line.split("\t")
            vocab[token] = int(idx)
    return vocab


def read_jsonl(path: Union[str, Path]) -> List[dict]:
    """Read UTF-8 JSONL records into a list of dicts."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class NLPTaskDataset(Dataset):
    """Dataset supporting LID, sentiment, and multitask views with raw/normalized ablation toggle."""

    def __init__(
        self,
        jsonl_path: Union[str, Path, List[Union[str, Path]]],
        word_vocab: Dict[str, int],
        char_vocab: Dict[str, int],
        task: str = "lid",
        text_view: str = "normalized",
    ) -> None:
        if task not in {"lid", "sent", "both"}:
            raise ValueError("task must be 'lid', 'sent', or 'both'")
        if text_view not in {"raw", "normalized"}:
            raise ValueError("text_view must be 'raw' or 'normalized'")

        paths = jsonl_path if isinstance(jsonl_path, list) else [jsonl_path]
        all_rows: List[dict] = []
        for p in paths:
            all_rows.extend(read_jsonl(p))

        allowed = {"lid", "both"} if task == "lid" else {"sent", "both"} if task == "sent" else {"lid", "sent", "both"}
        self.rows = [r for r in all_rows if r.get("task") in allowed]
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.task = task
        self.text_view = text_view

        if not self.rows:
            raise ValueError(f"No rows for task={task} in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        raw_text = row["text"]
        norm_text = row.get("normalized_text", raw_text)
        active_text = raw_text if self.text_view == "raw" else norm_text

        if self.text_view == "raw" and "tokens" in row and "lid_tags" in row and len(row["tokens"]) == len(row["lid_tags"]):
            tokens = row["tokens"]
            tags = row["lid_tags"]
        elif self.text_view == "normalized" and "normalized_tokens" in row and "normalized_lid_tags" in row and len(row["normalized_tokens"]) == len(row["normalized_lid_tags"]):
            tokens = row["normalized_tokens"]
            tags = row["normalized_lid_tags"]
        else:
            tokens = tokenize(active_text)
            tags = tag_tokens(tokens)

        row_task = row.get("task", self.task)
        has_lid = (row_task in {"lid", "both"}) and bool(tags)
        has_sentiment = (row_task in {"sent", "both"}) and (row.get("sentiment") in SENTIMENT_IDS)

        unk_w = self.word_vocab["<UNK>"]
        unk_c = self.char_vocab["<UNK>"]
        word_ids = [self.word_vocab.get(tok.lower(), unk_w) for tok in tokens]
        char_ids = [self.char_vocab.get(ch, unk_c) for ch in active_text]
        lid_ids = [LID_IDS.get(tag, LID_IDS["OTHER_NE"]) for tag in tags] if has_lid else [-100] * len(tokens)
        sentiment_id = SENTIMENT_IDS[row["sentiment"]] if has_sentiment else -100

        return {
            "id": row["id"],
            "tokens": tokens,
            "word_ids": word_ids,
            "char_ids": char_ids,
            "lid_ids": lid_ids,
            "sentiment": sentiment_id,
            "has_lid": has_lid,
            "has_sentiment": has_sentiment,
            "raw_text": raw_text,
            "normalized_text": norm_text,
        }


def padded_collate(batch: List[dict]) -> dict:
    """Collate variable-length samples into padded tensors with attention and task masks."""
    batch_size = len(batch)
    max_w = max(1, max(len(x["word_ids"]) for x in batch))
    max_c = max(1, max(len(x["char_ids"]) for x in batch))

    word_tensor = torch.zeros((batch_size, max_w), dtype=torch.long)
    attn_mask = torch.zeros((batch_size, max_w), dtype=torch.bool)
    lid_tensor = torch.full((batch_size, max_w), -100, dtype=torch.long)
    char_tensor = torch.zeros((batch_size, max_c), dtype=torch.long)
    sentiment_tensor = torch.tensor([x["sentiment"] for x in batch], dtype=torch.long)
    lid_mask = torch.zeros((batch_size,), dtype=torch.bool)
    sentiment_mask = torch.zeros((batch_size,), dtype=torch.bool)

    for i, item in enumerate(batch):
        w_len = len(item["word_ids"])
        c_len = len(item["char_ids"])
        if w_len:
            word_tensor[i, :w_len] = torch.tensor(item["word_ids"], dtype=torch.long)
            attn_mask[i, :w_len] = True
            lid_tensor[i, :w_len] = torch.tensor(item["lid_ids"][:w_len], dtype=torch.long)
        if c_len:
            char_tensor[i, :c_len] = torch.tensor(item["char_ids"], dtype=torch.long)
        lid_mask[i] = item["has_lid"]
        sentiment_mask[i] = item["has_sentiment"]

    return {
        "word_ids": word_tensor,
        "attention_mask": attn_mask,
        "char_ids": char_tensor,
        "lid_ids": lid_tensor,
        "sentiment": sentiment_tensor,
        "lid_task_mask": lid_mask,
        "sentiment_task_mask": sentiment_mask,
        "ids": [x["id"] for x in batch],
        "tokens": [x["tokens"] for x in batch],
        "raw_text": [x["raw_text"] for x in batch],
        "normalized_text": [x["normalized_text"] for x in batch],
    }


def make_loader(
    jsonl_path: Union[str, Path, List[Union[str, Path]]],
    word_vocab_path: Union[str, Path],
    char_vocab_path: Union[str, Path],
    task: str = "lid",
    text_view: str = "normalized",
    batch_size: int = 32,
    shuffle: bool = False,
) -> DataLoader:
    """Create a padded PyTorch DataLoader for a given JSONL file and task view."""
    dataset = NLPTaskDataset(
        jsonl_path=jsonl_path,
        word_vocab=load_vocab(word_vocab_path),
        char_vocab=load_vocab(char_vocab_path),
        task=task,
        text_view=text_view,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=padded_collate)


def make_multitask_loaders(
    lid_jsonl: Union[str, Path],
    sent_jsonl: Union[str, Path],
    word_vocab_path: Union[str, Path],
    char_vocab_path: Union[str, Path],
    text_view: str = "normalized",
    batch_size: int = 32,
    shuffle: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Convenience helper returning separate task-masked DataLoaders or combined loader for M4."""
    lid_loader = make_loader(lid_jsonl, word_vocab_path, char_vocab_path, task="lid", text_view=text_view, batch_size=batch_size, shuffle=shuffle)
    sent_loader = make_loader(sent_jsonl, word_vocab_path, char_vocab_path, task="sent", text_view=text_view, batch_size=batch_size, shuffle=shuffle)
    return lid_loader, sent_loader
