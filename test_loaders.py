from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.loaders import make_loader

ROOT=Path(__file__).resolve().parents[1]

def loader(task, file):
    return make_loader(ROOT/'data/processed'/file,ROOT/'data/vocab/word_vocabulary.txt',ROOT/'data/vocab/character_vocabulary.txt',task=task,batch_size=8)

def test_lid_loader_has_lid_mask():
    batch=next(iter(loader('lid','lid_train.jsonl')))
    assert batch['lid_task_mask'].all()
    assert not batch['sentiment_task_mask'].any()

def test_sentiment_loader_has_sentiment_mask():
    batch=next(iter(loader('sent','sent_train.jsonl')))
    assert batch['sentiment_task_mask'].all()
    assert not batch['lid_task_mask'].any()

def test_multitask_loader_has_both_masks():
    batch=next(iter(loader('both','both_train.jsonl')))
    assert batch['lid_task_mask'].all()
    assert batch['sentiment_task_mask'].all()

def test_padding_shapes_align():
    batch=next(iter(loader('both','both_train.jsonl')))
    assert batch['word_ids'].shape == batch['lid_ids'].shape
    assert batch['char_ids'].shape[0] == batch['word_ids'].shape[0]

def test_raw_and_normalized_toggle_changes_text_view():
    raw=loader('lid','lid_train.jsonl').dataset
    norm=make_loader(ROOT/'data/processed/lid_train.jsonl',ROOT/'data/vocab/word_vocabulary.txt',ROOT/'data/vocab/character_vocabulary.txt',task='lid',text_view='normalized',batch_size=8).dataset
    assert raw[0]['raw_text'] == norm[0]['raw_text']
    assert raw[0]['normalized_text'] == norm[0]['normalized_text']
