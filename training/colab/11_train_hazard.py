"""Hazard instance segmenter: YOLO11-seg on the merged PolarEye hazard set.

Expects /content/work/hazard/data.yaml (built by the taxonomy/merge step).
Checkpoints go straight to Drive so a dropped session resumes with HAZ_RESUME=1.
Config via env: HAZ_MODEL (yolo11l-seg.pt), HAZ_EPOCHS, HAZ_IMG, HAZ_BATCH.
"""
import json
import os
import shutil

os.system('pip -q install -U ultralytics onnx onnxslim')
from ultralytics import YOLO  # noqa: E402

DRIVE = '/content/drive/MyDrive/polareye/models/hazard'
os.makedirs(DRIVE, exist_ok=True)
data = '/content/work/hazard_seg/data.yaml'
model = os.environ.get('HAZ_MODEL', 'yolo11l-seg.pt')
epochs = int(os.environ.get('HAZ_EPOCHS', 80))
imgsz = int(os.environ.get('HAZ_IMG', 960))
batch = float(os.environ.get('HAZ_BATCH', -1)) if '.' in os.environ.get('HAZ_BATCH', '') else int(os.environ.get('HAZ_BATCH', -1))
last = f'{DRIVE}/run/weights/last.pt'

if os.environ.get('HAZ_RESUME') and os.path.exists(last):
    m = YOLO(last)
    m.train(resume=True)
else:
    m = YOLO(model)
    m.train(
        data=data, epochs=epochs, imgsz=imgsz, batch=batch, project=DRIVE, name='run', exist_ok=True,
        workers=os.cpu_count(), cache=False, amp=True, cos_lr=True, close_mosaic=10, patience=25,
        # viewpoint robustness: pedestrian / dashcam / bus-mounted cameras
        degrees=5.0, perspective=0.0007, scale=0.6, translate=0.15, shear=2.0,
        fliplr=0.5, mosaic=1.0, mixup=0.1, copy_paste=0.3,
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.5,
        overlap_mask=True, mask_ratio=2, save_period=1, plots=True,
    )

best = YOLO(f'{DRIVE}/run/weights/best.pt')
metrics = best.val(data=data, imgsz=imgsz, split='val', plots=True)
summary = {'box_map50_95': float(metrics.box.map), 'mask_map50_95': float(metrics.seg.map),
           'mask_map50': float(metrics.seg.map50),
           'per_class_mask_map': dict(zip(best.names.values(), map(float, metrics.seg.maps)))}
print(json.dumps(summary, indent=1))
json.dump(summary, open(f'{DRIVE}/metrics.json', 'w'), indent=1)
onnx = best.export(format='onnx', imgsz=imgsz, half=False, dynamic=False, simplify=True, opset=17)
shutil.copy(onnx, f'{DRIVE}/hazard.onnx')
json.dump({'names': best.names, 'imgsz': imgsz}, open(f'{DRIVE}/hazard.json', 'w'), indent=1)
print('exported', f'{DRIVE}/hazard.onnx')
