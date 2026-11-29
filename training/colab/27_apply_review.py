"""Apply the human review to the pseudo-labels and merge the result into the hazard training set.

Rules (from the 200-image review, training/review/review_round1.json):
- per-class precision from reviewed masks; classes below 60% precision are dropped from unreviewed frames
- unreviewed masks need conf >= the class threshold that gives >= 90% precision on reviewed masks
- duplicate masks (same class, mask IoU > 0.5) keep only the highest-confidence one ("classified twice")
- reviewed frames: accepted masks only; frames whose note says something was MISSED are excluded, because
  unlabelled snowbanks would be learned as background
Output: hazard_seg/{images,labels}/train/pseudo__*.{jpg,txt}; summary in hazard_seg/pseudo_merge.json
"""
import base64
import collections
import json
import os
import shutil
import zlib

import cv2
import numpy as np

REVIEW = json.loads(zlib.decompress(base64.b64decode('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')).decode())['review']
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
P, D = '/content/work/pseudo', '/content/work/hazard_seg'
MISS = ('miss', 'not shown', 'not seen', 'not marked')
if not os.path.exists(f'{P}/all_items.json') and os.path.exists(f'{P}/progress.json'):
    json.dump({'items': json.load(open(f'{P}/progress.json'))['items']}, open(f'{P}/all_items.json', 'w'))
items = json.load(open(f'{P}/all_items.json'))['items']


def mask_of(poly, w=256, h=256):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array([[x * w, y * h] for x, y in poly], np.int32)], 1)
    return m.astype(bool)


def dedupe(masks):
    keep = []
    for m in sorted(masks, key=lambda m: -m['conf']):
        mm = mask_of(m['polygon'])
        if any(k['cls'] == m['cls'] and (mm & k['_m']).sum() / max(1, (mm | k['_m']).sum()) > 0.5 for k in keep):
            continue
        m = dict(m)
        m['_m'] = mm
        keep.append(m)
    return keep


# per-class precision + confidence threshold from reviewed masks (flags count as not-accepted)
by_id = {m['id']: m for it in items for m in it['masks']}
rows = collections.defaultdict(list)
for img, rv in REVIEW.items():
    for mid, d in rv['masks'].items():
        if mid in by_id:
            rows[by_id[mid]['cls']].append((by_id[mid]['conf'], d == 'accept'))
thr, prec = {}, {}
for c, lst in rows.items():
    lst.sort()
    prec[c] = sum(a for _, a in lst) / len(lst)
    thr[c] = None
    for i in range(len(lst)):  # lowest threshold whose kept set is >= 90% precise
        kept = lst[i:]
        if sum(a for _, a in kept) / len(kept) >= 0.90:
            thr[c] = lst[i][0]
            break
    print(f'{c[:10]:10} n={len(lst)} p={prec[c]:.2f} t={thr[c]}')

stats = collections.Counter()
os.makedirs(f'{D}/images/train', exist_ok=True)
os.makedirs(f'{D}/labels/train', exist_ok=True)
for it in items:
    rv = REVIEW.get(it['id'])
    if rv is not None:
        if any(k in rv['note'].lower() for k in MISS):
            stats['skip_missed'] += 1
            continue
        masks = [m for m in it['masks'] if rv['masks'].get(m['id']) == 'accept']
    else:
        masks = [m for m in it['masks']
                 if prec.get(m['cls'], 0) >= 0.60 and thr.get(m['cls']) is not None and m['conf'] >= thr[m['cls']]]
    masks = dedupe(masks)
    if not masks:
        stats['no_masks'] += 1
        continue
    stem = f"pseudo__{it['id']}"
    shutil.copy(f"{P}/{it['image']}", f'{D}/images/train/{stem}.jpg')
    with open(f'{D}/labels/train/{stem}.txt', 'w') as f:
        for m in masks:
            f.write(f"{HAZ.index(m['cls'])} " + ' '.join(f'{x} {y}' for x, y in m['polygon']) + '\n')
            stats['i_' + m['cls']] += 1
    stats['images'] += 1
json.dump({'precision': prec, 'threshold': thr, 'stats': stats}, open(f'{D}/pseudo_merge.json', 'w'), indent=1)
for k, v in sorted(stats.items()):
    print(k[:16], v)
os.system(f'cd {D} && tar -czf /content/drive/MyDrive/polareye/sets/hazard_seg_labels.tgz labels data.yaml pseudo_merge.json')
print('merged + cached')
