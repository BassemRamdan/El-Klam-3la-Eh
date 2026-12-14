"""Hand-built Transformer encoder stack."""
from torch import nn
from .multihead import MultiHeadAttention
from .ffn import PositionwiseFFN

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__(); self.self_attn=MultiHeadAttention(d_model,num_heads,dropout)
        self.norm1=nn.LayerNorm(d_model); self.norm2=nn.LayerNorm(d_model); self.ffn=PositionwiseFFN(d_model,d_ff,dropout); self.drop=nn.Dropout(dropout)
    def forward(self, x, padding_mask=None):
        x=self.norm1(x+self.drop(self.self_attn(x, mask=padding_mask)))
        return self.norm2(x+self.drop(self.ffn(x)))

class EncoderStack(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__(); self.layers=nn.ModuleList([EncoderLayer(d_model,num_heads,d_ff,dropout) for _ in range(num_layers)])
    def forward(self, x, padding_mask=None):
        for layer in self.layers: x=layer(x,padding_mask)
        return x
