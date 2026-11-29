"""Resume round 2 on a fresh VM: restore hazard_seg from Drive (hazard_seg_r2.tgz), relink images, resume hazard fine-tune."""
import glob, os, subprocess
S, W = '/content/drive/MyDrive/polareye/sets', '/content/work'
HS, POOL, RAW = f'{W}/hazard_seg', f'{W}/pseudo_pool/images', f'{W}/hazard_raw'
os.makedirs(HS, exist_ok=True); os.chdir(W)
for t in ('hazard_raw', 'pseudo_pool'):
    if not os.path.isdir(t): os.system(f'tar -xf {S}/{t}.tar')
if not os.path.exists(f'{HS}/data_r2.yaml'): os.system(f'tar -xzf {S}/hazard_seg_r2.tgz -C {HS}')
n = miss = 0
for lab in glob.glob(f'{HS}/labels/*/*.txt'):
    sp, st = lab.split('/')[-2], os.path.basename(lab)[:-4]
    os.makedirs(f'{HS}/images/{sp}', exist_ok=True); dst = f'{HS}/images/{sp}/{st}.jpg'
    if os.path.exists(dst): continue
    if st.startswith('pseudo__'): src = f'{POOL}/{st[8:]}.jpg'
    elif st.startswith('r2__'): src = f'{POOL}/{st[4:].rsplit("__", 1)[0]}.jpg'
    else: src = f'{RAW}/images/{sp}/{st}.jpg'
    if os.path.exists(src): os.link(src, dst); n += 1
    else: miss += 1
print('relinked', n, 'missing', miss, flush=True)
os.system('pip -q install -U ultralytics onnx onnxscript onnxslim')
subprocess.Popen(f'nohup python {W}/_r2_hazard.py > {W}/_r2_hazard.log 2>&1 && touch {W}/.r2_done &', shell=True)
