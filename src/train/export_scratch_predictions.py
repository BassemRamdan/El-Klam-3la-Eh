"""Export standardized JSONL token predictions for validation/test/external/Franco splits."""
import argparse,json
from pathlib import Path
import torch
from src.data.loaders import make_loader
from src.inference.scratch_predictor import ScratchPredictor, ID_TO_TAG

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',default='checkpoints/scratch_best.pt'); ap.add_argument('--text-view',choices=['raw','normalized'],default='normalized'); args=ap.parse_args()
    predictor=ScratchPredictor(args.checkpoint,normalize=(args.text_view=='normalized'))
    jobs={'val':'data/processed/lid_val.jsonl','test':'data/processed/lid_test.jsonl','external_test':'data/processed/lid_external_test.jsonl','franco_test':'data/processed/lid_franco_test.jsonl','both_test':'data/processed/both_test.jsonl'}
    out=Path('predictions'); out.mkdir(exist_ok=True)
    for name,path in jobs.items():
        loader=make_loader(path,'data/vocab/word_vocabulary.txt','data/vocab/character_vocabulary.txt',task='both' if name=='both_test' else 'lid',text_view=args.text_view,batch_size=128)
        target=out/f'scratch_lid_{name}.jsonl'; count=0
        with target.open('w',encoding='utf-8') as f:
            for b in loader:
                ids=b['word_ids'].to(predictor.device); mask=b['attention_mask'].to(predictor.device)
                with torch.no_grad(): logits=predictor.model(ids,mask); pred=logits.argmax(-1).cpu()
                for i,tokens in enumerate(b['tokens']):
                    n=len(tokens); tags=[ID_TO_TAG[x] for x in pred[i,:n].tolist()]
                    gold=[ID_TO_TAG[x] if x>=0 else 'IGNORE' for x in b['lid_ids'][i,:n].tolist()]
                    f.write(json.dumps({'id':b['ids'][i],'raw_text':b['raw_text'][i],'normalized_text':b['normalized_text'][i],'tokens':tokens,'predicted_lid_tags':tags,'gold_lid_tags':gold},ensure_ascii=False)+'\n'); count+=1
        print(f'{target}: {count} records')
if __name__=='__main__': main()
