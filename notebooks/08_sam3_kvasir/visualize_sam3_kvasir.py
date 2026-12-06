"""Visualize frozen SAM3 vs one-epoch LoRA SAM3 on fixed Kvasir-SEG validation samples."""
import os, random
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from transformers import Sam3Model,Sam3Processor
from peft import PeftModel
# Reuse tested helpers and RoPE patch.
from sam3_kvasir_lora import find_pairs,bbox,to_device,best_mask,DEFAULT_DATA,MODEL
OUT=Path('sam3_kvasir_lora_full1/visualizations');OUT.mkdir(parents=True,exist_ok=True)
SIZE=448;SEED=51;VAL_N=120
pairs=find_pairs(DEFAULT_DATA);random.Random(SEED).shuffle(pairs);val=pairs[:VAL_N]
proc=Sam3Processor.from_pretrained(MODEL)
base=Sam3Model.from_pretrained(MODEL,torch_dtype=torch.float16).cuda().eval()
lora=PeftModel.from_pretrained(Sam3Model.from_pretrained(MODEL,torch_dtype=torch.float16), 'sam3_kvasir_lora_full1/epoch_1').cuda().eval()
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
def pred(model,im,gt):
 inp=proc(images=[im],input_boxes=[[bbox(gt)]],input_boxes_labels=[[1]],size={'height':SIZE,'width':SIZE},return_tensors='pt')
 with torch.no_grad():o=model(**to_device(inp,'cuda'))
 pm,scores,dice,_=best_mask(o,gt);idx=int(scores.argmax());prob=torch.sigmoid(pm[idx])[None,None]
 prob=torch.nn.functional.interpolate(prob,size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy();mask=prob>.5
 d=(2*(mask&(gt>127)).sum()+1e-6)/(mask.sum()+(gt>127).sum()+1e-6)
 return mask,d
for j,(ip,mp) in enumerate(val[:6],1):
 im=Image.open(ip).convert('RGB');gt=np.array(Image.open(mp).convert('L'))
 bmask,bd=pred(base,im,gt);lmask,ld=pred(lora,im,gt)
 panes=[]
 for label,mask,color in [('原图',None,None),('真值',gt>127,(40,160,85)),(f'原始SAM3 Dice={bd:.3f}',bmask,(220,75,65)),(f'LoRA-SAM3 Dice={ld:.3f}',lmask,(40,105,210))]:
  a=np.array(im).copy()
  if mask is not None:
   ov=np.zeros_like(a);ov[:]=color;a[mask]=(0.45*a[mask]+0.55*ov[mask]).astype(np.uint8)
  panes.append(Image.fromarray(a).resize((340,290)))
 canvas=Image.new('RGB',(1360,330),'white');d=ImageDraw.Draw(canvas)
 for k,(pane,label) in enumerate(zip(panes,['原图','真值',f'原始SAM3 Dice={bd:.3f}',f'LoRA-SAM3 Dice={ld:.3f}'])):
  canvas.paste(pane,(k*340,0));d.text((k*340+8,298),label,font=font,fill='#163F68')
 canvas.save(OUT/f'sample_{j:02d}_{ip.stem}.png')
print('saved',len(list(OUT.glob('*.png'))),'visualizations')
