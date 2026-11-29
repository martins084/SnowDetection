"""Restore SAM hazard labels + pseudo-labels from their Drive checkpoints and cap crack-only images.

Run by 29_orchestrate.py after the set tars are unpacked. Idempotent.
"""
import glob
import json
import os
import random
import shutil

W = '/content/work'
SETS = '/content/drive/MyDrive/polareye/sets'
SRC, DST, P, POOL = f'{W}/hazard_raw', f'{W}/hazard_seg', f'{W}/pseudo', f'{W}/pseudo_pool/images'

# SAM-converted hazard labels (images are hard links into hazard_raw)
if not os.path.isdir(f'{DST}/labels'):
    os.makedirs(DST, exist_ok=True)
    os.system(f'tar -xzf {SETS}/hazard_seg_labels.tgz -C {DST}')
for lab in glob.glob(f'{DST}/labels/*/*.txt'):
    sp, st = lab.split('/')[-2], os.path.basename(lab)[:-4]
    if st.startswith('pseudo__'):
        continue
    os.makedirs(f'{DST}/images/{sp}', exist_ok=True)
    dst = f'{DST}/images/{sp}/{st}.jpg'
    if not os.path.exists(dst) and os.path.exists(f'{SRC}/images/{sp}/{st}.jpg'):
        os.link(f'{SRC}/images/{sp}/{st}.jpg', dst)
print('hazard labels', len(glob.glob(f'{DST}/labels/*/*.txt')))

# pseudo-labels: progress.json holds every labelled item; images are copies of pool frames
os.makedirs(f'{P}/images', exist_ok=True)
if not os.path.exists(f'{P}/progress.json'):
    os.system(f'tar -xzf {SETS}/pseudo_progress.tgz -C {P}')
items = json.load(open(f'{P}/progress.json'))['items']
for it in items:
    d = f'{P}/{it["image"]}'
    if not os.path.exists(d):
        shutil.copy(f'{POOL}/{os.path.basename(d)}', d)
json.dump({'items': items}, open(f'{P}/all_items.json', 'w'))
print('pseudo items', len(items))

# data.yaml with a capped train list: crack-only images (mostly RDD) would otherwise dominate 40 epochs
random.seed(0)
train, crack_only = [], []
for lab in sorted(glob.glob(f'{DST}/labels/train/*.txt')):
    img = lab.replace('/labels/', '/images/')[:-4] + '.jpg'
    if not os.path.exists(img):
        continue
    cls = {int(l.split()[0]) for l in open(lab) if l.strip()}
    (crack_only if cls == {1} else train).append(img)
random.shuffle(crack_only)
train += crack_only[:6000]
open(f'{DST}/train_capped.txt', 'w').write('\n'.join(train) + '\n')
names = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
open(f'{DST}/data.yaml', 'w').write(f'path: {DST}\ntrain: train_capped.txt\nval: images/val\nnames: {json.dumps(dict(enumerate(names)))}\n')
print('train images', len(train), 'crack-only kept 6000 of', len(crack_only))
