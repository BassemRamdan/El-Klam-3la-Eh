"""Task-aware dataset, subword-aligned collator, and batch sampler for Model 3."""

import math
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset, Sampler
from transformers import PreTrainedTokenizerBase

from src.data.loaders import LID_IDS, SENTIMENT_IDS, read_jsonl
from src.data.tokenizer import tag_tokens, tokenize

DIALECT_IDS: Dict[str, int] = {
    "msa": 0,
    "egypt": 1,
    "gulf": 2,
    "levant": 3,
    "magreb": 4,
}


def prepare_sentiment_tokens(tokens: List[str]) -> List[str]:
    """Clean social-tweet artifacts (RT/<USER>: prefixes, #hashtag_underscores) for sentiment modeling."""
    cleaned: List[str] = []
    idx = 0
    n = len(tokens)
    # Strip leading retweet header combinations such as: `"` `RT` `<USER>` `:` `<USER>` `:`
    while idx < n:
        low = tokens[idx].strip()
        if low in {'"', "RT", "<USER>", ":"}:
            if low == "RT" or (cleaned == [] and low in {'"', "<USER>", ":"}):
                idx += 1
                continue
        break

    for tok in tokens[idx:]:
        t = tok.strip()
        if not t or t == "RT":
            continue
        if t.startswith("#") and len(t) > 1:
            parts = [p for p in t[1:].replace("_", " ").split() if p]
            cleaned.extend(parts)
        elif "_" in t and not t.startswith("<"):
            parts = [p for p in t.split("_") if p]
            cleaned.extend(parts)
        else:
            cleaned.append(t)

    return cleaned or list(tokens)


class MultitaskRawDataset(Dataset):
    """JSONL dataset returning raw/normalized word tokens and task labels for AutoTokenizer."""

    def __init__(
        self,
        jsonl_path: Union[str, Path, Sequence[Union[str, Path]]],
        task: str = "lid",
        text_view: str = "normalized",
        limit: Optional[int] = None,
        clean_sentiment_tokens: bool = False,
    ) -> None:
        if task not in {"lid", "sent", "both"}:
            raise ValueError("task must be 'lid', 'sent', or 'both'")
        if text_view not in {"raw", "normalized"}:
            raise ValueError("text_view must be 'raw' or 'normalized'")

        paths = [jsonl_path] if isinstance(jsonl_path, (str, Path)) else list(jsonl_path)
        all_rows: List[dict] = []
        for p in paths:
            all_rows.extend(read_jsonl(p))

        allowed = (
            {"lid", "both"}
            if task == "lid"
            else {"sent", "both"}
            if task == "sent"
            else {"lid", "sent", "both"}
        )
        rows = [r for r in all_rows if r.get("task") in allowed]
        if limit is not None:
            rows = rows[:limit]
        if not rows:
            raise ValueError(f"No rows for task={task} in {jsonl_path}")

        self.rows = rows
        self.task = task
        self.text_view = text_view
        self.clean_sentiment_tokens = clean_sentiment_tokens

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        raw_text = row["text"]
        norm_text = row.get("normalized_text", raw_text)
        active_text = raw_text if self.text_view == "raw" else norm_text

        if (
            self.text_view == "raw"
            and "tokens" in row
            and "lid_tags" in row
            and len(row["tokens"]) == len(row["lid_tags"])
        ):
            tokens = list(row["tokens"])
            tags = list(row["lid_tags"])
        elif (
            self.text_view == "normalized"
            and "normalized_tokens" in row
            and "normalized_lid_tags" in row
            and len(row["normalized_tokens"]) == len(row["normalized_lid_tags"])
        ):
            tokens = list(row["normalized_tokens"])
            tags = list(row["normalized_lid_tags"])
        else:
            tokens = tokenize(active_text)
            tags = tag_tokens(tokens)

        row_task = row.get("task", self.task)
        # If dataset was explicitly loaded for 'lid' or 'sent' only, respect self.task
        # unless self.task == 'both'.
        effective_task = row_task if self.task == "both" else self.task
        has_lid = (effective_task in {"lid", "both"}) and bool(tags)
        has_sentiment = (effective_task in {"sent", "both"}) and (
            row.get("sentiment") in SENTIMENT_IDS
        )

        if self.clean_sentiment_tokens and effective_task == "sent" and not has_lid:
            tokens = prepare_sentiment_tokens(tokens)

        lid_word_ids = (
            [LID_IDS.get(tag, LID_IDS["OTHER_NE"]) for tag in tags] if has_lid else []
        )
        sentiment_id = SENTIMENT_IDS[row["sentiment"]] if has_sentiment else -100
        dialect_str = str(row.get("dialect") or "").strip().lower()
        dialect_id = DIALECT_IDS.get(dialect_str, -100) if has_sentiment else -100

        return {
            "id": row.get("id", str(index)),
            "tokens": tokens,
            "lid_word_ids": lid_word_ids,
            "sentiment": sentiment_id,
            "dialect": dialect_id,
            "has_lid": has_lid,
            "has_sentiment": has_sentiment,
            "task": effective_task,
            "raw_text": raw_text,
            "normalized_text": norm_text,
        }


class MultitaskCollator:
    """Task-aware collator aligning word-level LID tags to first subwords with -100 masking."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
        ignore_index: int = -100,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.ignore_index = ignore_index

    def __call__(self, batch: List[dict]) -> dict:
        token_lists = [item["tokens"] if item["tokens"] else [""] for item in batch]

        encoded = self.tokenizer(
            token_lists,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )

        batch_size, seq_len = encoded["input_ids"].shape
        lid_labels = torch.full(
            (batch_size, seq_len), self.ignore_index, dtype=torch.long
        )
        sentiment_labels = torch.tensor(
            [item["sentiment"] for item in batch], dtype=torch.long
        )
        dialect_labels = torch.tensor(
            [item.get("dialect", -100) for item in batch], dtype=torch.long
        )
        lid_task_mask = torch.tensor(
            [bool(item["has_lid"]) for item in batch], dtype=torch.bool
        )
        sentiment_task_mask = torch.tensor(
            [bool(item["has_sentiment"]) for item in batch], dtype=torch.bool
        )

        word_ids_batch: List[List[Optional[int]]] = []
        for i, item in enumerate(batch):
            word_ids = encoded.word_ids(batch_index=i)
            word_ids_batch.append(word_ids)

            if not item["has_lid"]:
                continue

            item_lid = item["lid_word_ids"]
            prev_word_id: Optional[int] = None
            for pos, word_id in enumerate(word_ids):
                if word_id is None:
                    # Special tokens (<s>, </s>, <pad>) stay -100
                    continue
                if word_id != prev_word_id and word_id < len(item_lid):
                    # First subword of the word receives the gold LID tag
                    lid_labels[i, pos] = item_lid[word_id]
                # Continuation subwords keep -100
                prev_word_id = word_id

        has_lid_any = bool(lid_task_mask.any())
        has_sent_any = bool(sentiment_task_mask.any())
        if has_lid_any and has_sent_any:
            batch_task = "both"
        elif has_lid_any:
            batch_task = "lid"
        elif has_sent_any:
            batch_task = "sent"
        else:
            batch_task = "both"

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "lid_labels": lid_labels,
            "sentiment_labels": sentiment_labels,
            "dialect_labels": dialect_labels,
            "lid_task_mask": lid_task_mask,
            "sentiment_task_mask": sentiment_task_mask,
            "task": batch_task,
            "word_ids": word_ids_batch,
            "ids": [item["id"] for item in batch],
            "tokens": [item["tokens"] for item in batch],
            "raw_text": [item["raw_text"] for item in batch],
            "normalized_text": [item["normalized_text"] for item in batch],
        }


class TaskAwareBatchSampler(Sampler[List[int]]):
    """Yields pure-LID or pure-Sentiment batches over a concatenated [LID, Sent] dataset.

    Supports:
    - ``proportional``: samples tasks proportionally to dataset size ($p_i \\propto N_i$).
    - ``temperature``: samples tasks with $p_i \\propto N_i^\\alpha$ (configurable ``alpha``).
    - ``alternating``: strict 1:1 alternation between LID and Sentiment batches.
    - ``fixed_ratio``: samples LID with probability ``lid_ratio`` and Sentiment with ``1 - lid_ratio``.
    """

    def __init__(
        self,
        lid_size: int,
        sent_size: int,
        batch_size: int,
        strategy: str = "proportional",
        alpha: float = 0.5,
        lid_ratio: float = 0.5,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if strategy not in {"proportional", "temperature", "alternating", "fixed_ratio"}:
            raise ValueError(f"Unsupported sampling strategy: {strategy}")
        self.lid_size = lid_size
        self.sent_size = sent_size
        self.batch_size = batch_size
        self.strategy = strategy
        self.alpha = alpha
        self.lid_ratio = lid_ratio
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

        self.lid_batches_count = self._num_batches(lid_size)
        self.sent_batches_count = self._num_batches(sent_size)

        if strategy == "proportional":
            w_lid = float(lid_size)
            w_sent = float(sent_size)
        elif strategy == "temperature":
            w_lid = float(lid_size) ** alpha
            w_sent = float(sent_size) ** alpha
        elif strategy == "alternating":
            w_lid = 1.0
            w_sent = 1.0
        else:
            w_lid = float(lid_ratio)
            w_sent = max(1e-6, 1.0 - float(lid_ratio))

        total_w = w_lid + w_sent
        self.p_lid = w_lid / total_w
        self.p_sent = w_sent / total_w
        self.batches_per_task: Dict[str, int] = {"lid": 0, "sent": 0}
        self._plan = self._build_epoch_plan(epoch=0)

    def _num_batches(self, n: int) -> int:
        if n <= 0:
            return 0
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def _make_chunks(self, indices: List[int]) -> List[List[int]]:
        chunks = [
            indices[i : i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]
        if self.drop_last and chunks and len(chunks[-1]) < self.batch_size:
            chunks.pop()
        return chunks

    def _build_epoch_plan(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch)
        lid_idx = list(range(self.lid_size))
        sent_idx = [self.lid_size + i for i in range(self.sent_size)]
        rng.shuffle(lid_idx)
        rng.shuffle(sent_idx)

        lid_chunks = self._make_chunks(lid_idx)
        sent_chunks = self._make_chunks(sent_idx)

        if self.strategy == "alternating":
            plan: List[List[int]] = []
            max_len = max(len(lid_chunks), len(sent_chunks))
            for i in range(max_len):
                if i < len(lid_chunks):
                    plan.append(lid_chunks[i])
                if i < len(sent_chunks):
                    plan.append(sent_chunks[i])
            self.batches_per_task = {"lid": len(lid_chunks), "sent": len(sent_chunks)}
            return plan

        if self.strategy == "proportional":
            # Include all batches from both datasets, interleaved proportionally
            tagged = [("lid", c) for c in lid_chunks] + [("sent", c) for c in sent_chunks]
            rng.shuffle(tagged)
            self.batches_per_task = {"lid": len(lid_chunks), "sent": len(sent_chunks)}
            return [c for _, c in tagged]

        # temperature or fixed_ratio: sample total_batches = len(lid_chunks) + len(sent_chunks)
        total_batches = len(lid_chunks) + len(sent_chunks)
        lid_ptr = 0
        sent_ptr = 0
        plan = []
        counts = {"lid": 0, "sent": 0}
        for _ in range(total_batches):
            choose_lid = rng.random() < self.p_lid
            if choose_lid and lid_chunks:
                if lid_ptr >= len(lid_chunks):
                    rng.shuffle(lid_idx)
                    lid_chunks = self._make_chunks(lid_idx)
                    lid_ptr = 0
                plan.append(lid_chunks[lid_ptr])
                lid_ptr += 1
                counts["lid"] += 1
            elif sent_chunks:
                if sent_ptr >= len(sent_chunks):
                    rng.shuffle(sent_idx)
                    sent_chunks = self._make_chunks(sent_idx)
                    sent_ptr = 0
                plan.append(sent_chunks[sent_ptr])
                sent_ptr += 1
                counts["sent"] += 1
        self.batches_per_task = counts
        return plan

    @property
    def effective_ratio(self) -> float:
        """Return effective LID / (LID + Sent) batch ratio for the current epoch plan."""
        total = self.batches_per_task["lid"] + self.batches_per_task["sent"]
        return self.batches_per_task["lid"] / max(1, total)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self._plan = self._build_epoch_plan(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._plan
        self._epoch += 1
        self._plan = self._build_epoch_plan(self._epoch)

    def __len__(self) -> int:
        return len(self._plan)
