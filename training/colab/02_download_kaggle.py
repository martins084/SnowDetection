"""Download the Kaggle datasets in the background (credentials from Colab Secrets).

Log: /content/data/_kaggle.log. Zips are cached on Drive (polareye/cache/kaggle/).
"""
import os
import subprocess
import textwrap

from google.colab import userdata

DATA = '/content/data'
CACHE = '/content/drive/MyDrive/polareye/cache/kaggle'
os.makedirs(CACHE, exist_ok=True)
import json


def _secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None


env = dict(os.environ)
user, key = _secret('KAGGLE_USERNAME'), _secret('KAGGLE_KEY')
token = _secret('KAGGLE_API_TOKEN') or _secret('polarpro')
if user and key:
    env.update(KAGGLE_USERNAME=user, KAGGLE_KEY=key)
elif token and token.strip().startswith('{'):      # pasted kaggle.json content
    j = json.loads(token)
    env.update(KAGGLE_USERNAME=j['username'], KAGGLE_KEY=j['key'])
elif token:                                         # new-style single API token (KGAT_...)
    env.update(KAGGLE_API_TOKEN=token.strip())
else:
    raise SystemExit('No Kaggle credentials readable: enable notebook access for the secret')
print('kaggle credential style:', 'user+key' if 'KAGGLE_KEY' in env else 'api token')

worker = textwrap.dedent(r'''
import os, subprocess, sys, time
DATA, CACHE = sys.argv[1], sys.argv[2]
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
def sh(cmd):
    log('$', cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        log(out[-1500:])
    return r.returncode == 0
sh('pip -q install -U kaggle')
KG = {
    'winter_road_yolo': 'jameswanjiku/winter-road-condition-detection-yolo-format',
    'skoltech_winter': 'watchman/skoltech-winter-roads-dataset',
    'rscd_10': 'zhiyuanpiao/rscd-10',
    'rscd_1m': 'cristvollerei/rscd-dataset-1million',
}
for name, ref in KG.items():
    sh(f'kaggle datasets files {ref} --page-size 5')
for name, ref in KG.items():
    dst = f'{DATA}/{name}'
    if os.path.isdir(dst):
        log('skip', name); continue
    zdir = f'{CACHE}/{name}'
    os.makedirs(zdir, exist_ok=True)
    zips = [f for f in os.listdir(zdir) if f.endswith('.zip')]
    t = time.time()
    if not zips:
        # download to local disk first (faster), then copy zip to Drive cache
        tmp = f'/content/_dl/{name}'
        os.makedirs(tmp, exist_ok=True)
        if not sh(f'kaggle datasets download -d {ref} -p {tmp}'):
            continue
        sh(f'cp {tmp}/*.zip {zdir}/')
        src = tmp
    else:
        src = zdir
    sh(f'mkdir -p {dst} && cd {dst} && unzip -q -o "{src}"/*.zip && rm -rf /content/_dl/{name}')
    log('done', name, f'{time.time()-t:.0f}s')
sh(f'du -sh {DATA}/*')
log('ALL DONE')
''')
with open(f'{DATA}/_kaggle_worker.py', 'w') as f:
    f.write(worker)
subprocess.Popen(f'nohup python {DATA}/_kaggle_worker.py {DATA} {CACHE} > {DATA}/_kaggle.log 2>&1 &',
                 shell=True, env=env)
print('started kaggle download; log /content/data/_kaggle.log')
