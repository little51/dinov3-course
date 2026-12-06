"""SAM3 LoRA fine-tuning on Kvasir-SEG polyp segmentation.
Uses ground-truth-derived boxes as training prompts; output is clearly labeled
as box-prompted segmentation, not text-prompted zero-shot segmentation.
"""
import os, json, time, random, argparse
from pathlib import Path
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import Sam3ViTLayer
from peft import LoraConfig, get_peft_model

ROOT=Path(r'E:/program/little51/dinov3-course')
DEFAULT_DATA=ROOT/'notebooks/04_deepseek/data/kvasir-seg/Kvasir-SEG'
MODEL='jetjodh/sam3'
# Rebuild 2-D position ids for non-native resolution (verified with Transformers5.22).
_orig_layer_forward=Sam3ViTLayer.forward
def _patched_layer_forward(self,hidden_states,**kwargs):
    if self.window_size>0: h=w=int(self.window_size)
    else: h,w=int(hidden_states.shape[1]),int(hidden_states.shape[2])
    yy,xx=torch.meshgrid(torch.arange(h,device=hidden_states.device),torch.arange(w,device=hidden_states.device),indexing='ij')
    self.position_ids=torch.stack([yy.reshape(-1),xx.reshape(-1)],dim=1).to(dtype=hidden_states.dtype)
    return _orig_layer_forward(self,hidden_states,**kwargs)
Sam3ViTLayer.forward=_patched_layer_forward

def find_pairs(data):
    pairs=[]
    for ip in sorted((data/'images').glob('*')):
        for ext in ('.jpg','.png','.jpeg'):
            mp=data/'masks'/(ip.stem+ext)
            if mp.exists(): pairs.append((ip,mp));break
    if not pairs: raise RuntimeError(f'no image/mask pairs under {data}')
    return pairs

def bbox(mask,pad=5):
    ys,xs=np.where(mask>127)
    if not len(xs): return [0,0,10,10]
    return [max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(mask.shape[1]-1,int(xs.max())+pad),min(mask.shape[0]-1,int(ys.max())+pad)]
def to_device(inputs,device):
    return {k:(v.half().to(device) if isinstance(v,torch.Tensor) and v.dtype==torch.float32 and k!='input_boxes_labels' else v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in inputs.items()}
def best_mask(outputs,gt):
    pm=outputs.pred_masks[0].float(); scores=outputs.pred_logits[0].sigmoid()
    gt=torch.from_numpy(gt).float().to(pm.device)/255
    gt=torch.nn.functional.interpolate(gt[None,None],size=pm.shape[-2:],mode='nearest')[0,0]
    probs=pm.sigmoid(); inter=(probs*gt).sum((1,2)); dice=(2*inter+1e-6)/(probs.sum((1,2))+gt.sum()+1e-6)
    return pm,scores,dice,gt

def dice_eval(model,processor,pairs,size,device,max_n=None):
    vals=[]
    model.eval()
    with torch.no_grad():
        for ip,mp in pairs[:max_n]:
            im=Image.open(ip).convert('RGB'); gt=np.array(Image.open(mp).convert('L'))
            inp=processor(images=[im],input_boxes=[[bbox(gt)]],input_boxes_labels=[[1]],size={'height':size,'width':size},return_tensors='pt')
            out=model(**to_device(inp,device)); pm,scores,dice,_=best_mask(out,gt)
            # score-selected candidate: realistic inference proxy once a box is supplied
            vals.append(float(dice[int(scores.argmax())]))
    return float(np.mean(vals))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=DEFAULT_DATA);ap.add_argument('--out',type=Path,default=Path('sam3_kvasir_lora'))
    ap.add_argument('--size',type=int,default=448);ap.add_argument('--epochs',type=int,default=1);ap.add_argument('--lr',type=float,default=5e-5)
    ap.add_argument('--limit',type=int,default=0,help='limit all pairs for smoke test; 0 uses all 1000')
    ap.add_argument('--val-n',type=int,default=120,help='validation sample count; use 200 for Kvasir-SEG 8:2 split')
    ap.add_argument('--patience',type=int,default=0,help='stop after N validation epochs without Dice improvement; 0 disables')
    ap.add_argument('--seed',type=int,default=51);ap.add_argument('--eval-n',type=int,default=0)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    pairs=find_pairs(args.data);random.Random(args.seed).shuffle(pairs)
    if args.limit: pairs=pairs[:args.limit]
    nval=min(args.val_n,max(1,len(pairs)//5));train_pairs,val_pairs=pairs[nval:],pairs[:nval]
    if not train_pairs: train_pairs,val_pairs=pairs,pairs[:1]
    print(json.dumps({'data':str(args.data),'samples':len(pairs),'train':len(train_pairs),'val':len(val_pairs),'size':args.size,'epochs':args.epochs,'prompt':'GT-derived bounding box'},ensure_ascii=False),flush=True)
    device='cuda'; processor=Sam3Processor.from_pretrained(MODEL);base=Sam3Model.from_pretrained(MODEL,torch_dtype=torch.float16)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','out_proj'],bias='none',task_type='FEATURE_EXTRACTION')).to(device)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad);print('trainable',trainable,flush=True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr)
    history=[];best_val=-1.0;bad_epochs=0
    # warmup
    ip,mp=train_pairs[0];im=Image.open(ip).convert('RGB');gt=np.array(Image.open(mp).convert('L'));inp=processor(images=[im],input_boxes=[[bbox(gt)]],input_boxes_labels=[[1]],size={'height':args.size,'width':args.size},return_tensors='pt')
    model.train();out=model(**to_device(inp,device));pm,scores,dice,gt_r=best_mask(out,gt);idx=(scores*dice).topk(min(5,len(scores))).indices
    loss=sum(torch.nn.functional.binary_cross_entropy_with_logits(pm[i],gt_r)+5*(1-dice[i]) for i in idx)/len(idx);loss.backward();opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    print('warmup_ok',flush=True)
    baseline=dice_eval(model,processor,val_pairs,args.size,device,args.eval_n or None);print('baseline_val_dice',round(baseline,4),flush=True)
    for ep in range(args.epochs):
        model.train(); losses=[]; t0=time.time()
        for step,(ip,mp) in enumerate(train_pairs,1):
            im=Image.open(ip).convert('RGB');gt=np.array(Image.open(mp).convert('L'))
            inp=processor(images=[im],input_boxes=[[bbox(gt)]],input_boxes_labels=[[1]],size={'height':args.size,'width':args.size},return_tensors='pt')
            out=model(**to_device(inp,device));pm,scores,dice,gt_r=best_mask(out,gt);idx=(scores*dice).topk(min(5,len(scores))).indices
            loss=sum(torch.nn.functional.binary_cross_entropy_with_logits(pm[i],gt_r)+5*(1-dice[i]) for i in idx)/len(idx)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();opt.zero_grad(set_to_none=True);losses.append(float(loss.detach()))
            if step%20==0: print(f'epoch={ep+1} step={step}/{len(train_pairs)} loss={np.mean(losses[-20:]):.4f}',flush=True)
        val=dice_eval(model,processor,val_pairs,args.size,device,args.eval_n or None)
        rec={'epoch':ep+1,'train_loss':float(np.mean(losses)),'val_dice_score_selected':val,'seconds':time.time()-t0};history.append(rec);print('epoch_end',json.dumps(rec),flush=True)
        model.save_pretrained(args.out/f'epoch_{ep+1}')
        if val > best_val:
            best_val=val;bad_epochs=0
            model.save_pretrained(args.out/'best')
            print(f'best_saved dice={best_val:.4f}',flush=True)
        else:
            bad_epochs+=1
            print(f'no_improve {bad_epochs}/{args.patience}',flush=True)
            if args.patience and bad_epochs>=args.patience:
                print(f'EARLY_STOP epoch={ep+1} best_dice={best_val:.4f}',flush=True)
                break
    (args.out/'metrics.json').write_text(json.dumps({'args':vars(args),'history':history,'note':'Dice uses GT-derived bbox prompt and score-selected mask candidate.'},ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('COMPLETE',json.dumps(history[-1] if history else {},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
