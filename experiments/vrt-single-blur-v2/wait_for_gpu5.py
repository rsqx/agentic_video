import subprocess
import time
from pathlib import Path

root = Path('/data1/rrj/code/agentic_video')
log = root / 'experiments/vrt-single-blur-v2/waiter.log'
command = [
    '/data1/rrj/conda_envs/agentic_video/bin/python', '-u',
    'scripts/run/test_vrt_single_blur.py', '--gpu', '5',
    '--out', 'experiments/vrt-single-blur-v2',
]

while True:
    try:
        value = subprocess.check_output(
            ['nvidia-smi', '-i', '5', '--query-gpu=memory.free',
             '--format=csv,noheader,nounits'], text=True, timeout=10
        ).strip().splitlines()[0]
        free_mib = int(value)
    except Exception as exc:
        with log.open('a') as stream:
            stream.write(f'GPU query unavailable: {exc}\n')
        time.sleep(30)
        continue
    if free_mib >= 12000:
        with log.open('a') as stream:
            stream.write(f'GPU5 free={free_mib} MiB, launching experiment\n')
        with log.open('a') as stream:
            subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        break
    time.sleep(30)
