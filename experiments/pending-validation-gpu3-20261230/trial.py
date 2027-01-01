import sys,os,time,subprocess,signal,json
from pathlib import Path
d=Path(__file__).resolve().parent
os.chdir(d.parents[1])
pid=int((d/'pid').read_text())
def resume():
    f=Path('/proc')/str(pid)/'cmdline'
    if f.exists() and str(d/'queue.py').encode() in f.read_bytes():os.kill(pid,signal.SIGCONT)
try:
    os.kill(pid,signal.SIGSTOP)
    if (d/'temporal.log').exists():sys.exit()
    uuid=sys.argv[1]
    out=d/'trial'
    args=[sys.executable,'-Bu','scripts/run/test_vrt_single_blur.py','--device','cuda','--gpu',uuid,'--case','temporal','--out',str(out)]
    print(args,flush=True)
    p=subprocess.Popen(args,start_new_session=True)
    while p.poll() is None:
        avail=int(subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if avail<6144:
            print('low free memory',avail,flush=True)
            os.killpg(p.pid,signal.SIGTERM)
            p.wait()
            break
        time.sleep(1)
    if p.returncode==0 and json.loads((out/'results.json').read_text())['results'][0]['status']=='ok':
        cmd=json.loads(Path('experiments/all-video-restoration-v1-gpu3/launch.json').read_text())['command']
        cmd[cmd.index('--output')+1]=str(d/'heavy')
        cmd.extend(['--tier','heavy'])
        with (d/'heavy.log').open('x') as log:
            heavy=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (d/'heavy.pid').write_text(str(heavy.pid))
        print('heavy waiter',heavy.pid,flush=True)
        os.kill(pid,signal.SIGTERM)
finally:
    resume()
