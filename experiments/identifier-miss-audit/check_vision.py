"""Check actual PEFT weights and video size via local processor on CPU."""
from pathlib import Path
import inspect, json, math, re, yaml
from collections import Counter, defaultdict
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor
from baseline.agents.identifier import sample_video, identification_prompt, visual_messages, process_visual, VIDEO_DEGRADATIONS
base=Path('experiments/identifier-qwen-reds236-run2-fourlevel/epoch-015')
cfg=yaml.safe_load((base/'identifier.yaml').read_text())['identifier']
tr=yaml.safe_load(Path('configs/train_identifier_reds236_v2.yaml').read_text())['identifier']
adapter=base/'adapter'
ac=json.loads((adapter/'adapter_config.json').read_text())
print('adapter', {k:ac.get(k) for k in ['r','lora_alpha','target_modules']})
for epoch in ['epoch-015','epoch-001']:
 path=base.parent/epoch/'adapter/adapter_model.safetensors'
 if not path.exists():continue
 stats=defaultdict(Counter)
 with safe_open(str(path),framework='pt',device='cpu') as f:
  for k in f.keys():
   w=f.get_tensor(k)
   kind='vision' if 'visual' in k or 'vision' in k else 'language' if 'layers.' in k or 'language_model' in k else 'other'
   row=stats[kind]
   row['params']+=w.numel()
   row['keys']+=1
   if 'lora_B' in k:
    row['B']+=1
    row['nonzero_B']+=int(bool(torch.count_nonzero(w)))
    row[k.split('.lora_B')[0].split('.')[-1]]+=1
    ka=k.replace('lora_B','lora_A')
    if ka in f.keys():
     a=f.get_tensor(ka).float()
     b=w.float()
     row['nonzero_delta']+=int(float(((b.T@b)*(a@a.T)).sum())>0)
  print(epoch,dict(stats))
  print('keys',f.keys()[0],f.keys()[-1])
for name,c in [('train',tr),('inference',cfg)]:
 src=c.get('processor_path') or c['model_path']
 processor=AutoProcessor.from_pretrained(src,local_files_only=True,trust_remote_code=True,min_pixels=c['min_pixels'],max_pixels=c['max_pixels'])
 v=processor.video_processor
 print(name,src,type(v).__name__,{a:getattr(v,a,None) for a in ('size','min_pixels','max_pixels','patch_size','temporal_patch_size','merge_size')})
 for width,height,count in [(512,288,64),(1280,720,100),(1280,720,8),(1280,720,4),(1920,1080,100)]:
  frames=[np.zeros((height,width,3),dtype=np.uint8)]*count
  ev=sample_video(frames,24,c['sample_stride'],c['max_video_frames'])
  prompt=identification_prompt(VIDEO_DEGRADATIONS,evidence=ev,reference_fps=24.)
  txt=processor.apply_chat_template(visual_messages(ev,prompt),tokenize=False,add_generation_prompt=True)
  data=process_visual(processor,ev,txt)
  t,h,w=data['video_grid_thw'][0].tolist()
  tokens=t*h*w//(v.merge_size**2)
  print(name,'input',width,height,count,'sampled',len(ev.frames),'grid',t,h,w,'actual',w*v.patch_size,h*v.patch_size,'visual tokens',tokens,'total tokens',data['input_ids'].shape[-1])
  del data,frames,ev
