"""Fetch what the Drive cache lacks, in the background, with .complete markers.

- RDD2022 from HF (plain HTTP, token) -> tar cached on Drive (~11 GB, OK)
- Skoltech + RSCD-1M from Kaggle -> local only (too big to cache raw; processed subsets get cached later)
Log: /content/data/_fetch.log
"""
import json
import os
import subprocess
import textwrap

from google.colab import userdata

assert os.path.ismount('/content/drive')
os.makedirs('/content/data', exist_ok=True)
env = dict(os.environ, HF_TOKEN=userdata.get('HF_TOKEN').strip(), HF_HUB_DISABLE_XET='1')
env.pop('HF_HUB_ENABLE_HF_TRANSFER', None)
tok = userdata.get('polarpro').strip()
if tok.startswith('{'):
    j = json.loads(tok)
    env.update(KAGGLE_USERNAME=j['username'], KAGGLE_KEY=j['key'])
else:
    env['KAGGLE_API_TOKEN'] = tok

worker = textwrap.dedent(r'''
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
DATA, CACHE = '/content/data', '/content/drive/MyDrive/polareye/cache'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: log('FAILED', c[:120], (r.stdout + r.stderr)[-600:])
    return r.returncode == 0
def hf(name, repo):
    dst = f'{DATA}/{name}'
    if os.path.exists(f'{dst}/.complete'): return log('skip', name)
    from huggingface_hub import snapshot_download
    for a in range(5):
        try:
            t = time.time()
            snapshot_download(repo_id=repo, repo_type='dataset', local_dir=dst, max_workers=48)
            open(f'{dst}/.complete', 'w').write('ok'); log('done', name, f'{time.time()-t:.0f}s')
            sh(f'cd {DATA} && tar -cf {CACHE}/{name}.tar.part {name} && mv {CACHE}/{name}.tar.part {CACHE}/{name}.tar')
            return log('cached', name)
        except Exception as e:
            log('retry', name, a, repr(e)[:300]); time.sleep(30)
def kg(name, ref):
    dst = f'{DATA}/{name}'
    if os.path.exists(f'{dst}/.complete'): return log('skip', name)
    tmp = f'/content/_dl/{name}'; os.makedirs(tmp, exist_ok=True)
    t = time.time()
    if not sh(f'kaggle datasets download -d {ref} -p {tmp} -q'): return
    log('downloaded', name, f'{time.time()-t:.0f}s')
    os.makedirs(dst, exist_ok=True)
    if sh(f'cd {dst} && unzip -q -o {tmp}/*.zip'):
        open(f'{dst}/.complete', 'w').write('ok')
        sh(f'rm -rf {tmp}')
        log('done', name, f'{time.time()-t:.0f}s')
sh('pip -q install -U kaggle huggingface_hub')
with ThreadPoolExecutor(3) as ex:
    fs = [ex.submit(hf, 'rdd2022', 'dronefreak/RDD2022'),
          ex.submit(kg, 'skoltech_winter', 'watchman/skoltech-winter-roads-dataset'),
          ex.submit(kg, 'rscd_1m', 'cristvollerei/rscd-dataset-1million')]
    [f.result() for f in fs]
sh(f'du -sh {DATA}/* > {DATA}/_sizes.txt')
log('FETCH DONE')
''')
open('/content/data/_fetch_worker.py', 'w').write(worker)
subprocess.Popen('nohup python /content/data/_fetch_worker.py > /content/data/_fetch.log 2>&1 &', shell=True, env=env)
print('fetch started; log /content/data/_fetch.log')
