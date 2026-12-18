import os,sys,subprocess,time,fcntl
from pathlib import Path
script=Path(__file__).with_name('run.py')
lock=script.with_name('queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def query(q):
    return subprocess.check_output(['nvidia-smi','-i','5','--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
gpu=query('gpu=uuid')
while query('compute-apps=pid') or int(query('gpu=memory.free'))<30000:
    print(time.ctime(),'waiting for GPU 5',gpu,flush=True)
    time.sleep(15)
os.environ['CUDA_VISIBLE_DEVICES']=gpu
print(time.ctime(),'starting GPU 5',gpu,os.getpid(),flush=True)
os.execv(sys.executable,[sys.executable,'-Bu',str(script),'--worker'])
