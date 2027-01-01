import os,subprocess,time
while True:
    uuid,used,free=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    print(time.ctime(),uuid,used,free,flush=True)
    if int(used)<10000 and int(free)>30000: break
    time.sleep(20)
os.environ['CUDA_VISIBLE_DEVICES']=uuid
args=['/data1/rrj/conda_envs/agentic_video/bin/python', '-u', 'scripts/eval/evaluate_identifier.py', '--config', 'experiments/identifier-reds-v4-train14/epoch-003/identifier.yaml', '--manifest', 'data/benchmark/identifier-reds-v4/val14/val.jsonl', '--train-manifest', 'data/benchmark/identifier-reds-v4/train14/train.jsonl', '--output', 'experiments/identifier-val14-e003-gpu3-20261230/report']
os.execv(args[0],args)
