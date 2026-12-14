"""M2 ScratchPredictor adapter for the shared M5 inference contract."""
from pathlib import Path
import torch
from src.data.loaders import load_vocab
from src.data.tokenizer import tokenize
from src.data.normalizer import normalize_arabic
from src.inference.base import BasePredictor, PredictionResult
from src.models.scratch import ScratchTransformerTagger

ID_TO_TAG={0:'AR',1:'EN',2:'OTHER_NE'}
class ScratchPredictor(BasePredictor):
    model_name='scratch_transformer'
    def __init__(self,checkpoint_path='checkpoints/scratch_best.pt',word_vocab_path='data/vocab/word_vocabulary.txt',device=None,normalize=True):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.vocab=load_vocab(word_vocab_path); ckpt=torch.load(checkpoint_path,map_location=self.device,weights_only=False)
        cfg=ckpt['model_config']; self.model=ScratchTransformerTagger(ckpt.get('vocab_size',len(self.vocab)),d_model=cfg['d_model'],num_heads=cfg['num_heads'],num_layers=cfg['num_layers'],d_ff=cfg['d_ff'],dropout=cfg['dropout'],max_len=cfg['max_len']).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict']); self.model.eval(); self.normalize=normalize
    def _predict(self,tokens):
        if not tokens: return []
        ids=torch.tensor([[self.vocab.get(t.lower(),self.vocab['<UNK>']) for t in tokens]],dtype=torch.long,device=self.device)
        mask=torch.ones_like(ids,dtype=torch.bool)
        with torch.no_grad(): pred=self.model(ids,mask).argmax(-1)[0].cpu().tolist()
        return [ID_TO_TAG[i] for i in pred]
    def predict_tokens(self,tokens): return self._predict(tokens)
    def predict(self,text):
        raw_tokens=tokenize(text); norm=normalize_arabic(text) if self.normalize else str(text)
        tokens=tokenize(norm); tags=self._predict(tokens)
        return PredictionResult(raw_text=str(text),tokens=tokens,lid_tags=tags,normalized_text=norm,metadata={'model':self.model_name,'normalization_enabled':self.normalize,'raw_tokens':raw_tokens})
