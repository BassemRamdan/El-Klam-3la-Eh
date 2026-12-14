"""Train the from-scratch Transformer LID tagger with warm-up, clipping and early stopping."""
import argparse, csv, json, math, random
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score, classification_report
from src.data.loaders import make_loader, load_vocab
from src.models.scratch import ScratchTransformerTagger

LABELS=["AR","EN","OTHER_NE"]
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def evaluate(model, loader, device, class_weights=None):
    model.eval(); ys=[]; ps=[]; total_loss=0.; batches=0
    criterion=torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
    with torch.no_grad():
        for b in loader:
            ids=b['word_ids'].to(device); mask=b['attention_mask'].to(device); labels=b['lid_ids'].to(device)
            logits=model(ids,mask); loss=criterion(logits.reshape(-1,3),labels.reshape(-1)); total_loss+=loss.item(); batches+=1
            pred=logits.argmax(-1); valid=labels.ne(-100)
            ys.extend(labels[valid].cpu().tolist()); ps.extend(pred[valid].cpu().tolist())
    return total_loss/max(1,batches), f1_score(ys,ps,average='macro',labels=[0,1,2],zero_division=0), ys, ps

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/scratch.yaml'); ap.add_argument('--epochs',type=int,default=None); ap.add_argument('--batch-size',type=int,default=None); ap.add_argument('--text-view',choices=['raw','normalized'],default=None); ap.add_argument('--limit-train',type=int,default=None); ap.add_argument('--limit-val',type=int,default=None); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.config,encoding='utf-8')); seed_everything(cfg.get('seed',42)); root=Path('.')
    tr=cfg['training']; paths=cfg['paths']; mc=cfg['model']; bs=args.batch_size or tr['batch_size']; epochs=args.epochs or tr['epochs']; view=args.text_view or tr['text_view']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); wv=load_vocab(paths['word_vocab'])
    train=make_loader(paths['train'],paths['word_vocab'],paths['character_vocab'],task='lid',text_view=view,batch_size=bs,shuffle=True)
    val=make_loader(paths['val'],paths['word_vocab'],paths['character_vocab'],task='lid',text_view=view,batch_size=bs)
    if args.limit_train or args.limit_val:
        from torch.utils.data import Subset, DataLoader
        if args.limit_train: train=DataLoader(Subset(train.dataset,list(range(min(args.limit_train,len(train.dataset))))),batch_size=bs,shuffle=True,collate_fn=train.collate_fn)
        if args.limit_val: val=DataLoader(Subset(val.dataset,list(range(min(args.limit_val,len(val.dataset))))),batch_size=bs,shuffle=False,collate_fn=val.collate_fn)
    model=ScratchTransformerTagger(len(wv),d_model=mc['d_model'],num_heads=mc['num_heads'],num_layers=mc['num_layers'],d_ff=mc['d_ff'],dropout=mc['dropout'],max_len=mc['max_len']).to(device)
    cw_cfg=tr.get('class_weights')
    class_weights=torch.tensor(cw_cfg,dtype=torch.float32,device=device) if cw_cfg else None
    optimizer=torch.optim.AdamW(model.parameters(),lr=tr['learning_rate'],weight_decay=tr['weight_decay']); criterion=torch.nn.CrossEntropyLoss(weight=class_weights,ignore_index=-100)
    total_steps=max(1,len(train)*epochs); warmup=max(1,int(total_steps*tr['warmup_ratio']))
    def lr_lambda(step): return min((step+1)/warmup, max(0.,(total_steps-step)/max(1,total_steps-warmup)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda)
    out=Path(paths['output_dir']); out.mkdir(parents=True,exist_ok=True); Path(paths['checkpoint']).parent.mkdir(parents=True,exist_ok=True)
    best=-1.; stale=0; history=[]; global_step=0
    for epoch in range(1,epochs+1):
        model.train(); running=0.; n=0
        for b in train:
            ids=b['word_ids'].to(device); mask=b['attention_mask'].to(device); labels=b['lid_ids'].to(device)
            optimizer.zero_grad(set_to_none=True); logits=model(ids,mask); loss=criterion(logits.reshape(-1,3),labels.reshape(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),tr['gradient_clip']); optimizer.step(); scheduler.step(); global_step+=1; running+=loss.item(); n+=1
        val_loss,val_f1,_,_=evaluate(model,val,device,class_weights=class_weights); row={'epoch':epoch,'train_loss':running/max(1,n),'val_loss':val_loss,'val_macro_f1':val_f1,'lr':optimizer.param_groups[0]['lr']}; history.append(row); print(row,flush=True)
        if val_f1>best+tr['min_delta']:
            best=val_f1; stale=0; torch.save({'model_state_dict':model.state_dict(),'model_config':mc,'vocab_size':len(wv),'label_names':LABELS,'text_view':view,'best_val_macro_f1':best},paths['checkpoint'])
        else:
            stale+=1
            if stale>=tr['patience']: print('Early stopping.'); break
    with open(out/'training_history.csv','w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(history[0])); wr.writeheader(); wr.writerows(history)
    # Write single-run summary without overwriting an existing multi-run hp_search.csv
    run_row={'d_model':mc['d_model'],'num_heads':mc['num_heads'],'num_layers':mc['num_layers'],'d_ff':mc['d_ff'],'dropout':mc['dropout'],'learning_rate':tr['learning_rate'],'batch_size':bs,'best_val_macro_f1':best}
    with open(out/'single_run_summary.csv','w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(run_row)); wr.writeheader(); wr.writerow(run_row)
    if not (out/'hp_search.csv').exists():
        with open(out/'hp_search.csv','w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=list(run_row)); wr.writeheader(); wr.writerow(run_row)
    # Loss curves without imposing a plotting dependency on model execution.
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8,5)); plt.plot([x['epoch'] for x in history],[x['train_loss'] for x in history],label='train loss'); plt.plot([x['epoch'] for x in history],[x['val_loss'] for x in history],label='validation loss'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.tight_layout(); plt.savefig(out/'loss_curves.png',dpi=150); plt.close()
    except Exception as e: print('Plot skipped:',e)
    print(f'Best validation macro-F1: {best:.4f}; checkpoint: {paths["checkpoint"]}')
if __name__=='__main__': main()
