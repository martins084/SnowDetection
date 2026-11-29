"""Round 2 hazard model: fine-tune round-1 best.pt on data_r2.yaml, export, benchmark round 1 vs round 2."""
import json, os, shutil
import cv2, numpy as np
from ultralytics import YOLO
D, W = '/content/drive/MyDrive/polareye', '/content/work'
OUT, R1 = f'{D}/models/hazard_r2', f'{D}/models/hazard/run/weights/best.pt'
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
data = f'{W}/hazard_seg/data_r2.yaml'
os.makedirs(OUT, exist_ok=True)
last = f'{OUT}/run/weights/last.pt'
if os.path.exists(last):
    try:
        YOLO(last).train(resume=True)
    except Exception as e:  # a finished run refuses to resume
        print('resume:', e)
else:
    YOLO(R1).train(data=data, epochs=25, imgsz=800, batch=-1, project=OUT, name='run', exist_ok=True,
                   workers=os.cpu_count(), amp=True, cos_lr=True, close_mosaic=5, patience=10, lr0=0.003, warmup_epochs=1,
                   degrees=5.0, perspective=0.0007, scale=0.6, translate=0.15, shear=2.0, fliplr=0.5, mosaic=1.0,
                   mixup=0.1, copy_paste=0.3, hsv_h=0.02, hsv_s=0.6, hsv_v=0.5, overlap_mask=True, mask_ratio=2,
                   save_period=1)
best = YOLO(f'{OUT}/run/weights/best.pt')
mt = best.val(data=data, imgsz=800, split='val')
summary = {'box_map50_95': float(mt.box.map), 'mask_map50_95': float(mt.seg.map), 'mask_map50': float(mt.seg.map50),
           'per_class_mask_map': dict(zip(best.names.values(), map(float, mt.seg.maps)))}
json.dump(summary, open(f'{OUT}/metrics.json', 'w'), indent=1)
print(json.dumps(summary))
shutil.copy(best.export(format='onnx', imgsz=800, half=False, dynamic=False, simplify=True, opset=17), f'{OUT}/hazard.onnx')
json.dump({'names': best.names, 'imgsz': 800}, open(f'{OUT}/hazard.json', 'w'), indent=1)


def poly_mask(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array([[x * w, y * h] for x, y in poly], np.int32)], 1)
    return m


def bench(model):
    """instance recall/precision on the held-out benchmark: an object counts as found when >=30% of it is
    covered by same-class predictions; a prediction is correct when >=30% of it lies on same-class ground truth"""
    gt, st = json.load(open(f'{D}/review/benchmark_gt.json')), {}
    for k, objs in gt.items():
        im = cv2.imread(f'{W}/pseudo_pool/images/{k}.jpg'); h, w = im.shape[:2]
        r = model.predict(im, imgsz=800, conf=0.25, verbose=False)[0]
        preds = [] if r.masks is None else [(r.names[int(c)], cv2.resize(m.astype(np.uint8), (w, h), interpolation=0))
                                             for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist())]
        gts = [(o['cls'], poly_mask(o['polygon'], w, h)) for o in objs]
        for c in HAZ:
            P = [m for cc, m in preds if cc == c]; G = [m for cc, m in gts if cc == c]
            Pu, Gu = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
            for m in P: Pu |= m
            for m in G: Gu |= m
            Gd = cv2.dilate(Gu, np.ones((15, 15), np.uint8))
            s = st.setdefault(c, {'gt': 0, 'found': 0, 'pred': 0, 'correct': 0})
            s['gt'] += len(G); s['found'] += sum(1 for g in G if (g & Pu).sum() >= 0.3 * g.sum())
            s['pred'] += len(P); s['correct'] += sum(1 for p in P if (p & Gd).sum() >= 0.3 * max(1, p.sum()))
    return {c: s for c, s in st.items() if s['gt'] or s['pred']}


res = {'round1': bench(YOLO(R1)), 'round2': bench(best)}
json.dump(res, open(f'{D}/review/benchmark_results.json', 'w'), indent=1)
print('BENCH', json.dumps(res))
print('HAZARD R2 DONE')
