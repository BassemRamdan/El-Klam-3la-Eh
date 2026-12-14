"""Run the handoff's 32-example overfit sanity check on data/stub/stub_50.jsonl."""
import argparse,torch
from torch.utils.data import Subset,DataLoader
from src.data.loaders import make_loader,load_vocab
from src.models.scratch import ScratchTransformerTagger

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=150); ap.add_argument('--batch-size',type=int,default=32); args=ap.parse_args()
    loader=make_loader('data/stub/stub_50.jsonl','data/vocab/word_vocabulary.txt','data/vocab/character_vocabulary.txt',task='lid',text_view='normalized',batch_size=args.batch_size)
    loader=DataLoader(Subset(loader.dataset,list(range(min(32,len(loader.dataset))))),batch_size=args.batch_size,shuffle=True,collate_fn=loader.collate_fn)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); vocab=load_vocab('data/vocab/word_vocabulary.txt')
    model=ScratchTransformerTagger(len(vocab),d_model=64,num_heads=4,num_layers=1,d_ff=128,dropout=0,max_len=256).to(device); opt=torch.optim.Adam(model.parameters(),lr=.003); loss_fn=torch.nn.CrossEntropyLoss(ignore_index=-100)
    batches=list(loader)
    def loss_value():
        model.eval(); total=0
        with torch.no_grad():
            for b in batches:
                y=b['lid_ids'].to(device); z=model(b['word_ids'].to(device),b['attention_mask'].to(device)); total+=loss_fn(z.reshape(-1,3),y.reshape(-1)).item()
        return total/len(batches)
    initial=loss_value(); model.train()
    for step in range(args.steps):
        for b in batches:
            opt.zero_grad(); y=b['lid_ids'].to(device); z=model(b['word_ids'].to(device),b['attention_mask'].to(device)); loss=loss_fn(z.reshape(-1,3),y.reshape(-1)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if (step+1)%25==0: print(f'step={step+1} loss={loss_value():.6f}',flush=True)
    final=loss_value(); print({'initial_loss':initial,'final_loss':final,'loss_decreased':final<initial})
    if final>=initial: raise SystemExit('Stub overfit check failed: loss did not decrease.')
if __name__=='__main__': main()
