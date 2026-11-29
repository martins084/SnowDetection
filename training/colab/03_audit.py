"""Audit every dataset under /content/data: layout, image counts, label formats, class
histograms. Prints a compact report and saves contact sheets to Drive (polareye/audit/)."""
import collections
import glob
import json
import os
import random

import cv2
import numpy as np

DATA = '/content/data'
OUT = '/content/drive/MyDrive/polareye/audit'
os.makedirs(OUT, exist_ok=True)
IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
report = {}


def tree(root, depth=3, width=6):
    lines = []
    for cur, dirs, files in os.walk(root):
        d = cur[len(root):].count(os.sep)
        if d >= depth:
            dirs[:] = []
            continue
        dirs.sort()
        n_img = sum(f.lower().endswith(IMG) for f in files)
        other = sorted({os.path.splitext(f)[1].lower() for f in files if not f.lower().endswith(IMG)})
        lines.append(f"{'  ' * d}{os.path.basename(cur) or cur}/ dirs={len(dirs)} img={n_img} other={other[:6]}")
        if len(dirs) > width:
            lines.append(f"{'  ' * (d + 1)}... {len(dirs)} dirs e.g. {dirs[:width]}")
            dirs[:] = dirs[:2]
    return lines[:40]


def yolo_hist(root):
    h = collections.Counter()
    n = poly = 0
    for p in glob.glob(f'{root}/**/*.txt', recursive=True):
        if 'README' in p or 'classes' in p:
            continue
        try:
            for line in open(p):
                parts = line.split()
                if len(parts) >= 5:
                    h[int(float(parts[0]))] += 1
                    poly += len(parts) > 5
            n += 1
        except Exception:
            pass
    return n, dict(sorted(h.items())), poly


def sheet(paths, name, k=24):
    paths = random.sample(paths, min(k, len(paths)))
    tiles = []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        tiles.append(cv2.resize(im, (256, 192)))
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(f'{OUT}/{name}.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


random.seed(0)
for name in sorted(os.listdir(DATA)):
    root = f'{DATA}/{name}'
    if not os.path.isdir(root) or name.startswith('_') or not os.path.exists(f'{root}/.complete'):
        continue
    imgs = [p for p in glob.glob(f'{root}/**/*', recursive=True) if p.lower().endswith(IMG)]
    r = {'images': len(imgs), 'tree': tree(root)}
    yamls = glob.glob(f'{root}/**/data.yaml', recursive=True) + glob.glob(f'{root}/**/*.yaml', recursive=True)
    if yamls:
        r['yaml'] = open(yamls[0]).read()[:600]
    n, h, poly = yolo_hist(root)
    if n:
        r['yolo_label_files'] = n
        r['yolo_class_hist'] = h
        r['yolo_polygon_rows'] = poly
    if imgs:
        sizes = collections.Counter()
        for p in random.sample(imgs, min(30, len(imgs))):
            im = cv2.imread(p)
            if im is not None:
                sizes[f'{im.shape[1]}x{im.shape[0]}'] += 1
        r['sample_sizes'] = dict(sizes.most_common(4))
        sheet(imgs, name)
    report[name] = r

json.dump(report, open(f'{OUT}/audit.json', 'w'), indent=1)
for name, r in report.items():
    print(f"\n##### {name}: {r['images']} images {r.get('sample_sizes', '')}")
    print('\n'.join(r['tree'][:14]))
    for k in ('yaml', 'yolo_label_files', 'yolo_class_hist', 'yolo_polygon_rows'):
        if k in r:
            print(f'{k}: {r[k]}')
