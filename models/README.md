# PolarEye trained vision models

`polareye/vision_models.py` loads whatever is present here. Each model is optional. When a model is missing,
`polareye/vision_engine.py` falls back to its zero-shot stage for that job (CLIPSeg, Grounding-DINO, CLIP).

| Folder | Files | Produced by (Colab) |
|---|---|---|
| `surface/` | `surface.onnx`, `surface.json` | `training/colab/10_train_surface.py` (ConvNeXt-V2, RSCD friction/material/unevenness) |
| `surface_seg/` | `surface_seg.onnx`, `surface_seg.json` | `training/colab/23_train_surface_seg.py` (SegFormer, other/dry/wet/slush/snow) |
| `hazard/` | `hazard.pt` (or `hazard.onnx`), `hazard.json` | `training/colab/11_train_hazard.py` (YOLO11-seg, 8 hazard classes) |

Copy the files from Google Drive `MyDrive/polareye/models/<name>/` into the matching folder here, then restart the
dashboard. `GET /api/vision/status` lists the loaded models under `trained_models`. The model fingerprint is part of the
analysis cache key, so new weights take effect without needing `force`.

Runtime dependencies: `onnxruntime-gpu` (or `onnxruntime`) for the two surface models, and `ultralytics` for the hazard model.
