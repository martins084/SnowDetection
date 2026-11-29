"""Round 2: build the review bundle (no GPU needed).

- 42 round-1 frames with reviewer notes (existing pseudo masks shown; reviewer adds missed boxes)
- 60 held-out BENCHMARK frames: pool frames never labelled in round 1 (never trained on), mostly snowy + 15 random
- 60 new TRAIN frames from the unlabelled pool
Pre-masks: round-1 hazard model (best.pt) at conf 0.25 on CPU.
Writes Drive polareye/review/round2_bundle.zip (manifest.json + images) and round2_benchmark_ids.json.
"""
import glob, json, os, random, subprocess, zipfile
import cv2, numpy as np
D, W = '/content/drive/MyDrive/polareye', '/content/work'
NOTED = ["sko_skoltech_1239_right_001080", "sko_skoltech_1239_right_001304", "sko_skoltech_1239_right_001328", "sko_skoltech_1239_right_001432", "sko_skoltech_1239_right_001472", "sko_skoltech_1239_right_001704", "sko_skoltech_1239_right_001728", "sko_skoltech_1239_right_001768", "sko_skoltech_1239_right_001888", "sko_skoltech_1239_right_003520", "sko_skoltech_1239_right_007552", "sko_skoltech_1239_right_007840", "sko_skoltech_1239_right_009672", "sko_skoltech_1418_left_001368", "sko_skoltech_1418_left_003448", "sko_skoltech_1418_left_003496", "sko_skoltech_1418_left_005552", "sko_skoltech_1418_left_007280", "sko_skoltech_1418_left_008328", "sko_skoltech_1418_left_008792", "sko_skoltech_1418_left_008832", "sko_skoltech_1418_left_009048", "sko_skoltech_1418_left_012752", "sko_skoltech_1418_left_013328", "sko_skoltech_1418_left_013808", "sko_skoltech_1418_left_014248", "sko_skoltech_1418_left_014424", "sko_skoltech_1418_left_014432", "sko_skoltech_1418_left_014704", "sko_skoltech_1418_left_016672", "sko_skoltech_1418_left_020752", "sko_skoltech_1418_left_021472", "sko_skoltech_1418_left_021600", "sko_skoltech_1515_left_000160", "sko_skoltech_1515_left_000280", "sko_skoltech_1515_left_000520", "sko_skoltech_1515_left_001320", "sko_skoltech_1515_left_001528", "sko_skoltech_1515_left_002728", "sko_skoltech_1515_left_002744", "sko_skoltech_1515_left_004576", "sko_skoltech_1515_left_004800"]
os.makedirs(W, exist_ok=True)
if not os.path.isdir(f'{W}/pseudo_pool'):
    subprocess.run(f'cd {W} && tar -xf {D}/sets/pseudo_pool.tar', shell=True, check=True)
os.makedirs(f'{W}/pseudo', exist_ok=True)
if not os.path.exists(f'{W}/pseudo/progress.json'):
    subprocess.run(f'tar -xzf {D}/sets/pseudo_progress.tgz -C {W}/pseudo', shell=True, check=True)
items = {it['id']: it for it in json.load(open(f'{W}/pseudo/progress.json'))['items']}
pool = sorted(glob.glob(f'{W}/pseudo_pool/images/*.jpg'))
unl = [p for p in pool if os.path.basename(p)[:-4] not in items]
print('pool', len(pool), 'labelled', len(items), 'unlabelled', len(unl), flush=True)
random.seed(7); random.shuffle(unl)
def snowy(p):
    im = cv2.resize(cv2.imread(p), (320, 180)); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[60:]
    return float(((hsv[..., 2] > 165) & (hsv[..., 1] < 45)).mean())
scored = sorted(((snowy(p), p) for p in unl[:2500]), reverse=True)
snow = [p for s, p in scored if s > 0.06]
bench = snow[0::2][:45]; newtr = snow[1::2][:60]
used = set(bench) | set(newtr)
bench += [p for p in unl[2500:] if p not in used][:15]
print('snowy candidates', len(snow), 'bench', len(bench), 'new train', len(newtr), flush=True)
subprocess.run('pip -q install ultralytics', shell=True)
from ultralytics import YOLO
model = YOLO(f'{D}/models/hazard/run/weights/best.pt')
def predict(p, tag):
    r = model.predict(p, imgsz=800, conf=0.25, device='cpu', verbose=False)[0]
    out = []
    if r.masks is not None:
        for k, (poly, c, s) in enumerate(zip(r.masks.xyn, r.boxes.cls.tolist(), r.boxes.conf.tolist())):
            if len(poly) >= 3:
                out.append({'id': f'{tag}_{k}', 'cls': r.names[int(c)], 'conf': round(s, 3),
                            'polygon': [[round(float(x), 4), round(float(y), 4)] for x, y in poly[::max(1, len(poly) // 60)]]})
    return out
man = []
for sid in NOTED:
    it = items.get(sid)
    if it: man.append({'id': sid, 'split': 'train_fix', 'source': 'round1 noted', 'image': f'images/{sid}.jpg',
                       'path': f'{W}/pseudo_pool/images/{sid}.jpg', 'masks': it['masks']})
for split, lst in (('benchmark', bench), ('train_new', newtr)):
    for p in lst:
        sid = os.path.basename(p)[:-4]
        man.append({'id': sid, 'split': split, 'source': split, 'image': f'images/{sid}.jpg', 'path': p, 'masks': predict(p, sid)})
    print(split, 'predicted', flush=True)
os.makedirs(f'{D}/review', exist_ok=True)
json.dump(sorted(os.path.basename(p)[:-4] for p in bench), open(f'{D}/review/round2_benchmark_ids.json', 'w'))
with zipfile.ZipFile(f'{D}/review/round2_bundle.zip', 'w') as z:
    for it in man:
        im = cv2.imread(it.pop('path')); s = 1280 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        z.writestr(it['image'], cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    z.writestr('manifest.json', json.dumps({'round': 'round2', 'items': man}))
print('BUNDLE DONE', len(man), 'items', os.path.getsize(f'{D}/review/round2_bundle.zip') // 1e6, 'MB', flush=True)
