import os,sys,json,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent
os.chdir(d.parents[1])
def idle():
    while True:
        u,m,a=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        busy=subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        print(time.ctime(),'GPU3',u,m,a,'active',busy,flush=True)
        if not busy and int(m)<10000 and int(a)==0:return u
        time.sleep(30)
cmd=json.loads(Path('experiments/all-video-restoration-v1-gpu3/launch.json').read_text())['command']
assert cmd[cmd.index('--gpu')+1]=='3'
cmd[cmd.index('--output')+1]=str(d/'heavy')
cmd.extend(['--tier','heavy'])
print(cmd,flush=True)
gpu=idle()
os.environ['CUDA_VISIBLE_DEVICES']=gpu
with (d/'temporal.log').open('w') as log:
    rc=subprocess.call([sys.executable,'-Bu','scripts/run/test_vrt_single_blur.py','--device','cuda','--gpu',gpu,'--case','temporal','--out',str(d/'temporal')],stdout=log,stderr=subprocess.STDOUT)
print('temporal',rc,(d/'temporal/results.json').read_text() if (d/'temporal/results.json').exists() else 'missing',flush=True)
with (d/'heavy.log').open('w') as log:
    rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT)
print('heavy',rc,flush=True)
sys.exit(rc)
