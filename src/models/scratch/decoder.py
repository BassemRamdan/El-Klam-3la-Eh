"""Hand-built Transformer decoder with masked self-attention and cross-attention."""
from torch import nn
from .multihead import MultiHeadAttention
from .ffn import PositionwiseFFN
from .masks import make_padding_mask, make_causal_mask, combine_masks

class DecoderLayer(nn.Module):
    def __init__(self,d_model,num_heads,d_ff,dropout=0.1):
        super().__init__(); self.self_attn=MultiHeadAttention(d_model,num_heads,dropout); self.cross_attn=MultiHeadAttention(d_model,num_heads,dropout)
        self.ffn=PositionwiseFFN(d_model,d_ff,dropout); self.norm1=nn.LayerNorm(d_model); self.norm2=nn.LayerNorm(d_model); self.norm3=nn.LayerNorm(d_model); self.drop=nn.Dropout(dropout)
    def forward(self,x,memory,tgt_mask=None,memory_mask=None):
        x=self.norm1(x+self.drop(self.self_attn(x,mask=tgt_mask)))
        x=self.norm2(x+self.drop(self.cross_attn(x,key=memory,value=memory,mask=memory_mask)))
        return self.norm3(x+self.drop(self.ffn(x)))

class DecoderStack(nn.Module):
    def __init__(self,num_layers,d_model,num_heads,d_ff,dropout=0.1):
        super().__init__(); self.layers=nn.ModuleList([DecoderLayer(d_model,num_heads,d_ff,dropout) for _ in range(num_layers)])
    def forward(self,x,memory,tgt_attention_mask=None,memory_attention_mask=None):
        t=x.size(1); causal=make_causal_mask(t,x.device)
        tgt=causal if tgt_attention_mask is None else combine_masks(make_padding_mask(tgt_attention_mask),causal)
        mem=None if memory_attention_mask is None else make_padding_mask(memory_attention_mask)
        for layer in self.layers: x=layer(x,memory,tgt,mem)
        return x
