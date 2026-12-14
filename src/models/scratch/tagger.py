"""Scratch Transformer token classifier for AR / EN / OTHER_NE."""
from torch import nn
from .embeddings import TokenPositionEmbedding
from .encoder import EncoderStack
from .masks import make_padding_mask

class ScratchTransformerTagger(nn.Module):
    def __init__(self,vocab_size,num_classes=3,d_model=128,num_heads=4,num_layers=2,d_ff=256,dropout=0.1,max_len=512,pad_id=0):
        super().__init__(); self.embedding=TokenPositionEmbedding(vocab_size,d_model,max_len,dropout,pad_id)
        self.encoder=EncoderStack(num_layers,d_model,num_heads,d_ff,dropout); self.classifier=nn.Linear(d_model,num_classes)
    def forward(self,word_ids,attention_mask,extra_token_features=None):
        x=self.embedding(word_ids)
        if extra_token_features is not None:
            if extra_token_features.shape != x.shape:
                raise ValueError("extra_token_features must have shape [B, T, d_model]")
            x = x + extra_token_features
        x=self.encoder(x,make_padding_mask(attention_mask)); return self.classifier(x)
