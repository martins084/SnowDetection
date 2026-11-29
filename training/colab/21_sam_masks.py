"""Turn box-only hazard labels into instance masks with SAM 2 -> YOLO-seg dataset.

Input : /content/work/hazard_raw/{images,labels}/{train,val}   (rows: box "c x y w h" or polygon)
Output: /content/work/hazard_seg/{images,labels}/{train,val} + data.yaml   (all rows polygons)
Long boxes on thin cracks get a box-polygon instead of a SAM mask (SAM over-segments cracks).
Background job; log /content/work/_sam.log
"""
import os
import subprocess
import textwrap

worker = textwrap.dedent(r'''
import glob, json, os, time
import cv2, numpy as np, torch
from ultralytics import SAM
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
SRC, DST = '/content/work/hazard_raw', '/content/work/hazard_seg'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
sam = SAM('sam2.1_b.pt')
def mask_to_poly(m, w, h):
    m = (m > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 25: return None
    c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(c) < 3: return None
    return ' '.join(f'{x / w:.5f} {y / h:.5f}' for x, y in c)
def box_poly(x, y, bw, bh):
    x0, y0, x1, y1 = x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2
    return f'{x0:.5f} {y0:.5f} {x1:.5f} {y0:.5f} {x1:.5f} {y1:.5f} {x0:.5f} {y1:.5f}'
stats = {'sam': 0, 'boxpoly': 0, 'poly_kept': 0, 'dropped': 0}
CKPT = '/content/drive/MyDrive/polareye/sets/hazard_seg_labels.tgz'
def checkpoint():
    os.system(f'cd {DST} && tar -czf {CKPT}.part labels && mv {CKPT}.part {CKPT}')
if os.path.exists(CKPT) and not os.path.isdir(f'{DST}/labels'):
    os.makedirs(DST, exist_ok=True); os.system(f'tar -xzf {CKPT} -C {DST}')
    for lab in glob.glob(f'{DST}/labels/*/*.txt'):   # re-link images for restored labels
        sp, st = lab.split('/')[-2], os.path.basename(lab)[:-4]
        os.makedirs(f'{DST}/images/{sp}', exist_ok=True)
        if not os.path.exists(f'{DST}/images/{sp}/{st}.jpg') and os.path.exists(f'{SRC}/images/{sp}/{st}.jpg'):
            os.link(f'{SRC}/images/{sp}/{st}.jpg', f'{DST}/images/{sp}/{st}.jpg')
    log('restored checkpoint', len(glob.glob(f'{DST}/labels/*/*.txt')))
last_ck = time.time()
t0 = time.time()
labs = sorted(glob.glob(f'{SRC}/labels/*/*.txt'))
for i, lab in enumerate(labs):
    split = lab.split('/')[-2]; stem = os.path.basename(lab)[:-4]
    img_p = f'{SRC}/images/{split}/{stem}.jpg'
    out_lab = f'{DST}/labels/{split}/{stem}.txt'
    if os.path.exists(out_lab): continue
    im = cv2.imread(img_p)
    if im is None: continue
    h, w = im.shape[:2]
    rows, boxes, box_cls = [], [], []
    for line in open(lab):
        p = line.split(); c = int(p[0]); v = list(map(float, p[1:]))
        if len(v) > 4:
            rows.append(f'{c} ' + ' '.join(f'{a:.5f}' for a in v)); stats['poly_kept'] += 1
        elif HAZ[c] == 'crack' or min(v[2] * w, v[3] * h) < 12:
            rows.append(f'{c} ' + box_poly(*v)); stats['boxpoly'] += 1
        else:
            x, y, bw, bh = v
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]); box_cls.append(c)
    if boxes:
        with torch.inference_mode():
            r = sam(im, bboxes=boxes, verbose=False)[0]
        ms = r.masks.data.cpu().numpy() if r.masks is not None else []
        for c, m, b in zip(box_cls, ms, boxes):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            fill = m[int(b[1]):int(b[3]), int(b[0]):int(b[2])].mean() if m.any() else 0
            poly = mask_to_poly(m, w, h) if 0.15 < fill <= 1.0 else None
            if poly: rows.append(f'{c} {poly}'); stats['sam'] += 1
            else:
                bx = [(b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h]
                rows.append(f'{c} ' + box_poly(*bx)); stats['boxpoly'] += 1
    os.makedirs(os.path.dirname(out_lab), exist_ok=True); os.makedirs(f'{DST}/images/{split}', exist_ok=True)
    if not os.path.exists(f'{DST}/images/{split}/{stem}.jpg'):
        os.link(img_p, f'{DST}/images/{split}/{stem}.jpg')
    open(out_lab, 'w').write('\n'.join(rows) + '\n')
    if i % 500 == 0:
        log(f'{i}/{len(labs)}', stats, f'{(time.time() - t0) / max(i, 1):.2f}s/img')
    if time.time() - last_ck > 300:   # labels to Drive every 5 min: a lost runtime costs minutes, not hours
        checkpoint(); last_ck = time.time()
open(f'{DST}/data.yaml', 'w').write(f'path: {DST}\ntrain: images/train\nval: images/val\nnames: {json.dumps(dict(enumerate(HAZ)))}\n')
json.dump(stats, open(f'{DST}/sam_stats.json', 'w'))
checkpoint()
log('SAM DONE', stats)
''')
open('/content/work/_sam.py', 'w').write(worker)
subprocess.Popen('cd /content/work && nohup python _sam.py > _sam.log 2>&1 &', shell=True)
print('SAM conversion started; log /content/work/_sam.log')
