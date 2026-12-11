"""Task-aware PyTorch datasets and padded DataLoaders for LID, sentiment and multitask."""
import json, re
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

TOKEN_RE = re.compile(r'[\u0600-\u06FF]+|[A-Za-z]+(?:\'[A-Za-z]+)?|\d+|[^\w\s]')
SENTIMENT_IDS = {'Positive': 0, 'Negative': 1, 'Neutral': 2}
LID_IDS = {'AR': 0, 'EN': 1, 'OTHER_NE': 2}


def load_vocab(path):
    vocab={}
    with open(path, encoding='utf-8') as f:
        for line in f:
            token, idx=line.rstrip('\n').split('\t')
            vocab[token]=int(idx)
    return vocab


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


class NLPTaskDataset(Dataset):
    def __init__(self, jsonl_path, word_vocab, char_vocab, task='lid', text_view='normalized'):
        if task not in {'lid','sent','both'}: raise ValueError('task must be lid, sent, or both')
        if text_view not in {'raw','normalized'}: raise ValueError("text_view must be 'raw' or 'normalized'")
        self.rows=[r for r in read_jsonl(jsonl_path) if r.get('task') in ({'lid','both'} if task=='lid' else {'sent','both'} if task=='sent' else {'both'})]
        self.word_vocab=word_vocab; self.char_vocab=char_vocab; self.task=task; self.text_view=text_view
        if not self.rows: raise ValueError(f'No rows for task={task} in {jsonl_path}')

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r=self.rows[i]
        text=r['text'] if self.text_view=='raw' else r.get('normalized_text',r['text'])
        tokens=TOKEN_RE.findall(text)
        tags=[('AR' if re.search(r'[\u0600-\u06FF]',t) else 'EN' if re.search(r'[A-Za-z]',t) else 'OTHER_NE') for t in tokens]
        return {
            'id':r['id'], 'word_ids':[self.word_vocab.get(t.lower(),self.word_vocab['<UNK>']) for t in tokens],
            'char_ids':[self.char_vocab.get(c,self.char_vocab['<UNK>']) for c in text],
            'lid_ids':[LID_IDS[t] for t in tags],
            'sentiment':SENTIMENT_IDS.get(r.get('sentiment'),-100),
            'has_lid':self.task in {'lid','both'}, 'has_sentiment':('sentiment' in r and self.task in {'sent','both'}),
            'raw_text':r['text'], 'normalized_text':r.get('normalized_text',r['text'])
        }


def padded_collate(batch):
    b=len(batch); max_w=max(1,max(len(x['word_ids']) for x in batch)); max_c=max(1,max(len(x['char_ids']) for x in batch))
    word=torch.zeros((b,max_w),dtype=torch.long); lid=torch.full((b,max_w),-100,dtype=torch.long)
    char=torch.zeros((b,max_c),dtype=torch.long); sentiment=torch.tensor([x['sentiment'] for x in batch],dtype=torch.long)
    lid_mask=torch.zeros((b,),dtype=torch.bool); sentiment_mask=torch.zeros((b,),dtype=torch.bool)
    for i,x in enumerate(batch):
        if x['word_ids']: word[i,:len(x['word_ids'])]=torch.tensor(x['word_ids'])
        if x['lid_ids']: lid[i,:len(x['lid_ids'])]=torch.tensor(x['lid_ids'])
        if x['char_ids']: char[i,:len(x['char_ids'])]=torch.tensor(x['char_ids'])
        lid_mask[i]=x['has_lid']; sentiment_mask[i]=x['has_sentiment']
    return {'word_ids':word,'char_ids':char,'lid_ids':lid,'sentiment':sentiment,
            'lid_task_mask':lid_mask,'sentiment_task_mask':sentiment_mask,
            'ids':[x['id'] for x in batch], 'raw_text':[x['raw_text'] for x in batch],
            'normalized_text':[x['normalized_text'] for x in batch]}


def make_loader(jsonl_path, word_vocab_path, char_vocab_path, task='lid', text_view='normalized', batch_size=32, shuffle=False):
    dataset=NLPTaskDataset(jsonl_path,load_vocab(word_vocab_path),load_vocab(char_vocab_path),task,text_view)
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,collate_fn=padded_collate)
