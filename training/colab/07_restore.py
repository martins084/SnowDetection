"""Rebuild /content/data on a fresh runtime from the Drive cache (no re-download).

Restores HF/GitHub tars and Kaggle zips in parallel in the background; log /content/data/_restore.log.
Anything missing from the cache is reported so it can be re-downloaded.
"""
import os
import subprocess
import textwrap

assert os.path.ismount('/content/drive'), 'mount Drive first'
os.makedirs('/content/data', exist_ok=True)
worker = textwrap.dedent(r'''
import glob, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
CACHE = '/content/drive/MyDrive/polareye/cache'
DATA = '/content/data'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def restore_tar(tar):
    name = os.path.basename(tar)[:-4]
    if os.path.exists(f'{DATA}/{name}/.complete'): return log('skip', name)
    t = time.time(); r = subprocess.run(f'tar -xf "{tar}" -C {DATA}', shell=True)
    if r.returncode == 0: open(f'{DATA}/{name}/.complete', 'w').write('restored')
    log('tar', name, 'ok' if r.returncode == 0 else 'FAILED', f'{time.time()-t:.0f}s')
def restore_zip(zdir):
    name = os.path.basename(zdir)
    zips = glob.glob(f'{zdir}/*.zip')
    if not zips: return log('MISSING zip for', name)
    if os.path.exists(f'{DATA}/{name}/.complete'): return log('skip', name)
    t = time.time(); os.makedirs(f'{DATA}/{name}', exist_ok=True)
    # copy locally first: unzip seeks a lot and Drive FUSE random reads are slow
    subprocess.run(f'mkdir -p /content/_dl/{name} && cp "{zips[0]}" /content/_dl/{name}/', shell=True)
    r = subprocess.run(f'cd {DATA}/{name} && unzip -q -o /content/_dl/{name}/*.zip', shell=True)
    subprocess.run(f'rm -rf /content/_dl/{name}', shell=True)
    if r.returncode == 0: open(f'{DATA}/{name}/.complete', 'w').write('restored')
    log('zip', name, 'ok' if r.returncode == 0 else f'FAILED rc={r.returncode}', f'{time.time()-t:.0f}s')
jobs = [(restore_tar, p) for p in sorted(glob.glob(f'{CACHE}/*.tar'))]
jobs += [(restore_zip, p) for p in sorted(glob.glob(f'{CACHE}/kaggle/*')) if os.path.isdir(p)]
log('jobs', [os.path.basename(p) for _, p in jobs])
with ThreadPoolExecutor(4) as ex:
    list(ex.map(lambda j: j[0](j[1]), jobs))
subprocess.run(f'du -sh {DATA}/*', shell=True)
log('RESTORE DONE')
''')
open('/content/data/_restore_worker.py', 'w').write(worker)
subprocess.Popen('nohup python /content/data/_restore_worker.py > /content/data/_restore.log 2>&1 &', shell=True)
print('restore started; log /content/data/_restore.log')
