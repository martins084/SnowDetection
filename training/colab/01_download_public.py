"""Download the public (no-login) datasets into /content/data in the background.

Progress goes to /content/data/_download.log. Compressed copies are cached on Drive
(/content/drive/MyDrive/polareye/cache) so a new runtime can restore without re-downloading.
"""
import os
import subprocess
import textwrap

DATA = '/content/data'
CACHE = '/content/drive/MyDrive/polareye/cache'
os.makedirs(DATA, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

worker = textwrap.dedent(r'''
import os, subprocess, sys, time, traceback
os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
DATA, CACHE = sys.argv[1], sys.argv[2]
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
def sh(cmd):
    log('$', cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        log('FAILED', r.returncode, r.stderr[-800:])
    return r.returncode == 0
sh('pip -q install -U huggingface_hub hf_transfer')
from huggingface_hub import snapshot_download

HF = {
    'rdd2022': 'dronefreak/RDD2022',
    'pothole_seg': 'keremberke/pothole-segmentation',
    'obstacles_road': 'Dderedor/obstacles_on_the_road',
    'roadanomaly21': 'kumuji/roadanomaly21_roadobstacle21',
    'sidewalk_semantic': 'segments/sidewalk-semantic',
}
GH = {
    'snow_covered_roads': 'https://github.com/modraa-pixels/Snow-Covered-Roads-Dataset',
    'black_ice_hsi': 'https://github.com/cv-chaitali/Black-Ice-Classification-with-Hyperspectral-Imaging-and-Deep-Learning',
    'roadscene': 'https://github.com/jiayi-ma/RoadScene',
}
for name, url in GH.items():
    dst = f'{DATA}/{name}'
    if os.path.isdir(dst):
        log('skip', name); continue
    sh(f'git clone --depth 1 {url} {dst}')
for name, repo in HF.items():
    dst = f'{DATA}/{name}'
    tar = f'{CACHE}/{name}.tar'
    if os.path.isdir(dst):
        log('skip', name); continue
    if os.path.exists(tar):
        sh(f'mkdir -p {dst} && tar -xf {tar} -C {DATA}'); continue
    try:
        t = time.time()
        snapshot_download(repo_id=repo, repo_type='dataset', local_dir=dst, max_workers=32)
        log('done', name, f'{time.time()-t:.0f}s')
        sh(f'cd {DATA} && tar -cf {tar} {name}')
    except Exception:
        log('ERROR', name, traceback.format_exc()[-800:])
sh(f'du -sh {DATA}/*')
log('ALL DONE')
''')
with open(f'{DATA}/_download_worker.py', 'w') as f:
    f.write(worker)
p = subprocess.Popen(f'nohup python {DATA}/_download_worker.py {DATA} {CACHE} > {DATA}/_download.log 2>&1 &',
                     shell=True)
print('started background download; tail /content/data/_download.log')
