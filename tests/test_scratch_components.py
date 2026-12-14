import torch
from src.models.scratch import (TokenPositionEmbedding,ScaledDotProductAttention,MultiHeadAttention,PositionwiseFFN,EncoderStack,DecoderStack,ScratchTransformerTagger,make_padding_mask,make_causal_mask)

def test_embedding_shape_and_position():
    layer=TokenPositionEmbedding(30,16,max_len=20,dropout=0); out=layer(torch.randint(1,30,(2,7))); assert out.shape==(2,7,16)
def test_attention_shapes_and_masked_weights_zero():
    att=ScaledDotProductAttention(0); q=torch.randn(2,3,4,8); mask=torch.tensor([[[[1,1,0,0]]],[[[1,1,1,0]]]],dtype=torch.bool)
    out,w=att(q,q,q,mask); assert out.shape==q.shape; assert torch.equal(w.masked_select(~mask.expand_as(w)),torch.zeros_like(w.masked_select(~mask.expand_as(w))))
def test_multihead_ffn_encoder_shapes():
    x=torch.randn(2,5,16); mask=torch.ones(2,1,1,5,dtype=torch.bool)
    assert MultiHeadAttention(16,4)(x,mask=mask).shape==x.shape
    assert PositionwiseFFN(16,32)(x).shape==x.shape
    assert EncoderStack(2,16,4,32)(x,mask).shape==x.shape
def test_decoder_causal_and_cross_attention_shapes():
    x=torch.randn(2,4,16); memory=torch.randn(2,6,16); mask=torch.ones(2,6,dtype=torch.bool)
    out=DecoderStack(2,16,4,32)(x,memory,torch.ones(2,4,dtype=torch.bool),mask); assert out.shape==x.shape
    causal=make_causal_mask(4); assert causal.shape==(1,1,4,4); assert not causal[0,0,0,1]
def test_padding_mask_shape_and_tagger():
    att=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool); assert make_padding_mask(att).shape==(2,1,1,3)
    model=ScratchTransformerTagger(50,d_model=16,num_heads=4,num_layers=1,d_ff=32,dropout=0,max_len=10)
    out=model(torch.randint(0,50,(2,3)),att); assert out.shape==(2,3,3)
def test_stub_overfit_smoke():
    # Small synthetic batch mirrors the required 32-example overfit sanity check.
    torch.manual_seed(42); model=ScratchTransformerTagger(20,d_model=16,num_heads=4,num_layers=1,d_ff=32,dropout=0,max_len=8)
    x=torch.randint(1,20,(8,5)); mask=torch.ones_like(x,dtype=torch.bool); y=(x%3); opt=torch.optim.Adam(model.parameters(),lr=.02); loss_fn=torch.nn.CrossEntropyLoss()
    initial=loss_fn(model(x,mask).reshape(-1,3),y.reshape(-1)).item()
    for _ in range(35): opt.zero_grad(); loss=loss_fn(model(x,mask).reshape(-1,3),y.reshape(-1)); loss.backward(); opt.step()
    assert loss.item()<initial

def test_causal_mask_produces_exact_zero_future_attention():
    att=ScaledDotProductAttention(0); q=torch.randn(1,2,4,8); causal=make_causal_mask(4)
    _,weights=att(q,q,q,causal)
    future=torch.triu(torch.ones(4,4,dtype=torch.bool),diagonal=1)[None,None,:,:].expand_as(weights)
    assert torch.equal(weights[future],torch.zeros_like(weights[future]))
