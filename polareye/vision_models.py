"""Trained PolarEye Vision v2 models (optional; the engine falls back to zero-shot stages).

Expected layout (copied from Drive polareye/models/*):
  models/surface/surface.onnx + surface.json          RSCD friction/material/unevenness classifier
  models/surface_seg/surface_seg.onnx + surface_seg.json   dense other/dry/wet/slush/snow segmenter
  models/hazard/hazard.pt (or hazard.onnx) + hazard.json   YOLO11-seg hazards

Every model is independent: missing files or a missing runtime simply disable that model.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# POLAREYE_MODELS_DIR points at another model set (an empty folder = zero-shot only, the "before" pipeline)
MODELS_DIR = Path(os.environ.get("POLAREYE_MODELS_DIR") or Path(__file__).resolve().parent.parent / "models")
ENGINE_KEYS = ["dry", "wet", "slush", "snow", "glossy_ice_risk"]

# unified hazard classes -> (engine kind, display label, category)
HAZARD_KIND_MAP: dict[str, tuple[str, str, str]] = {
    "pothole": ("pothole_crack", "Pothole", "pavement_damage"),
    "crack": ("pothole_crack", "Crack", "pavement_damage"),
    "open_manhole": ("pothole_crack", "Open manhole", "pavement_damage"),
    "snowbank": ("snowbank", "Snowbank", "obstruction"),
    "fallen_tree": ("fallen_branch", "Fallen tree / branch", "obstruction"),
    "debris": ("fallen_branch", "Road debris", "obstruction"),
    "barrier": ("barrier", "Road barrier / cone", "obstruction"),
    "animal": ("animal", "Animal on road", "obstruction"),
}
TRAINED_HAZARD_KINDS = {v[0] for v in HAZARD_KIND_MAP.values()}


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


SEG_SHAPES = {"landscape": (512, 768), "portrait": (768, 512)}  # (h, w) fed to the surface segmenter


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


_ORT_PATCHED = False


def _ensure_ort_fast_cuda():
    """Preload pip CUDA/cuDNN DLLs and enforce HEURISTIC cuDNN search on ONNX Runtime CUDA sessions."""
    global _ORT_PATCHED
    try:
        import torch  # noqa: F401 - ensure PyTorch/CUDA DLL search order precedes onnxruntime
    except ImportError:
        pass
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not _ORT_PATCHED:
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        orig_cls = ort.InferenceSession

        class _FastCudaInferenceSession(orig_cls):  # type: ignore[valid-type,misc]
            def __init__(self, path_or_bytes, sess_options=None, providers=None, *args, **kwargs):
                if providers:
                    patched = []
                    for p in providers:
                        if p == "CUDAExecutionProvider":
                            patched.append(("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
                        else:
                            patched.append(p)
                    providers = patched
                super().__init__(path_or_bytes, sess_options=sess_options, providers=providers, *args, **kwargs)

        ort.InferenceSession = _FastCudaInferenceSession  # type: ignore[misc]
        _ORT_PATCHED = True
    return ort


def _ort_session(path: Path):
    ort = _ensure_ort_fast_cuda()
    if ort is None:
        return None
    avail = ort.get_available_providers()
    providers: list = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail:
        # HEURISTIC avoids an exhaustive cuDNN search for every new input shape
        providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
    return ort.InferenceSession(str(path), providers=providers)


class TrainedModels:
    def __init__(self, root: Path = MODELS_DIR) -> None:
        self.root = root
        self._lock = threading.Lock()
        self.surface = self.surface_meta = None
        self.surface_seg = self.surface_seg_meta = None
        self.hazard = self.hazard_meta = None
        self.hazard_sb = self.hazard_sb_meta = None
        self.specialist_classes: set[str] = set()
        self.errors: dict[str, str] = {}
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        for name, onnx_name in (("surface", "surface"), ("surface_seg", "surface_seg")):
            d = self.root / name
            if (d / f"{onnx_name}.onnx").is_file() and (d / f"{onnx_name}.json").is_file():
                try:
                    sess = _ort_session(d / f"{onnx_name}.onnx")
                    if sess is not None:
                        setattr(self, name, sess)
                        setattr(self, f"{name}_meta", json.loads((d / f"{onnx_name}.json").read_text()))
                except Exception as e:  # keep the engine alive on a bad export
                    self.errors[name] = repr(e)[:200]
        self.hazard, self.hazard_meta = self._load_yolo(self.root / "hazard", "hazard")
        # optional specialist (round 2): replaces the main model's detections for the classes it lists
        self.hazard_sb, self.hazard_sb_meta = self._load_yolo(self.root / "hazard_snowbank", "hazard_snowbank")
        self.specialist_classes = set((self.hazard_sb_meta or {}).get("use_classes", ["snowbank"])) if self.hazard_sb else set()
        self._warm_up()

    def _load_yolo(self, d: Path, key: str):
        weights = next((p for p in (d / "hazard.pt", d / "hazard.onnx") if p.is_file()), None)
        if weights is None:
            return None, None
        try:
            import os

            # never let ultralytics pip-install at runtime: its auto-update replaced CUDA torch with a CPU wheel
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
            _ensure_ort_fast_cuda()
            from ultralytics import YOLO

            meta_p = d / "hazard.json"
            meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {"imgsz": 960}
            return YOLO(str(weights), task="segment"), meta
        except Exception as e:
            self.errors[key] = repr(e)[:200]
            return None, None

    def _warm_up(self) -> None:
        """Run each model once per input shape at load, so the first real image isn't charged the CUDA set-up."""
        try:
            for idx, (h, w) in enumerate(SEG_SHAPES.values()):
                img = np.full((h, w, 3), 128, np.uint8)
                ground = np.zeros((h, w), bool)
                ground[h // 2:] = True
                self.surface_segment(img)
                self.surface_patches(img, ground)
                if idx == 0 and self.hazard is not None:
                    self.hazards(img[:, :, ::-1].copy())
        except Exception as e:  # warm-up is best effort
            self.errors.setdefault("warm_up", repr(e)[:200])

    @property
    def version(self) -> str:
        """Fingerprint of the loaded weights: part of the analysis cache key."""
        h = hashlib.sha1()
        for p in sorted(self.root.glob("*/*")) if self.root.is_dir() else []:
            if p.suffix in (".onnx", ".pt", ".json"):
                h.update(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}".encode())
        return h.hexdigest()[:10] if self.any_loaded else "zero-shot"

    @property
    def any_loaded(self) -> bool:
        return any(m is not None for m in (self.surface, self.surface_seg, self.hazard))

    def describe(self) -> dict[str, Any]:
        return {
            "surface_classifier": (self.surface_meta or {}).get("model") if self.surface else None,
            "surface_segmenter": "segformer surface_seg" if self.surface_seg else None,
            "hazard_segmenter": "yolo11-seg hazard" if self.hazard else None,
            "hazard_specialist": f"yolo11-seg round 2 ({", ".join(sorted(self.specialist_classes))})" if self.hazard_sb else None,
            "version": self.version,
            "errors": self.errors or None,
        }

    # ------------------------------------------------------------------ surface classifier
    def surface_patches(self, rgb: np.ndarray, ground: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]] | None:
        """Classify a grid of ground patches. Returns (ground-weighted engine probs, dense HxW maps)."""
        if self.surface is None or not ground.any():
            return None
        meta = self.surface_meta
        H, W = rgb.shape[:2]
        S = int(max(48, min(H, W) / 6))
        mean = np.array(meta["mean"], np.float32) * 255.0
        std = np.array(meta["std"], np.float32) * 255.0
        img = int(meta.get("img", 224))
        crops, boxes, weights = [], [], []
        for y in range(0, H - S + 1, S):  # non-overlapping grid: ~4x fewer ConvNeXt passes than half-stride
            for x in range(0, W - S + 1, S):
                frac = float(ground[y:y + S, x:x + S].mean())
                if frac < 0.6:
                    continue
                c = cv2.resize(rgb[y:y + S, x:x + S], (img, img), interpolation=cv2.INTER_AREA).astype(np.float32)
                crops.append(((c - mean) / std).transpose(2, 0, 1))
                boxes.append((x, y)); weights.append(frac)
        if not crops:
            return None
        logits = []
        B = 32  # fixed batch shape: a new shape makes the CUDA provider re-tune its kernels (seconds per image)
        for i in range(0, len(crops), B):
            chunk = crops[i:i + B]
            batch = np.zeros((B,) + chunk[0].shape, np.float32)
            batch[:len(chunk)] = np.stack(chunk)
            logits.append(self.surface.run(None, {"image": batch})[0][:len(chunk)])
        fr = _softmax(np.concatenate(logits) / float(meta.get("temperature", 1.0)))
        f2e = meta["friction_to_engine"]
        eng = np.zeros((len(fr), len(ENGINE_KEYS)), np.float32)
        for j, fname in enumerate(meta["friction"]):
            eng[:, ENGINE_KEYS.index(f2e[fname])] += fr[:, j]
        w = np.array(weights, np.float32)
        probs = {k: float((eng[:, i] * w).sum() / w.sum()) for i, k in enumerate(ENGINE_KEYS)}
        acc = np.zeros((len(ENGINE_KEYS), H, W), np.float32)
        cnt = np.zeros((H, W), np.float32)
        for (x, y), e in zip(boxes, eng):
            acc[:, y:y + S, x:x + S] += e[:, None, None]
            cnt[y:y + S, x:x + S] += 1
        dense = acc / np.maximum(cnt, 1)[None]
        dense *= ground[None]
        return probs, {k: dense[i] for i, k in enumerate(ENGINE_KEYS)}

    # ------------------------------------------------------------------ dense surface segmenter
    def surface_segment(self, rgb: np.ndarray) -> dict[str, np.ndarray] | None:
        if self.surface_seg is None:
            return None
        meta = self.surface_seg_meta
        H, W = rgb.shape[:2]
        # two fixed input shapes only: every new shape costs a multi-second CUDA kernel set-up
        th, tw = SEG_SHAPES["landscape" if W >= H else "portrait"]
        x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = ((x - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)).transpose(2, 0, 1)[None]
        logits = self.surface_seg.run(None, {"image": x.astype(np.float32)})[0][0]
        p = _softmax(logits, axis=0)
        return {n: cv2.resize(p[i], (W, H), interpolation=cv2.INTER_LINEAR) for i, n in enumerate(meta["names"])}

    # ------------------------------------------------------------------ hazard instance segmenter
    def _predict(self, model, meta, bgr: np.ndarray, conf: float, keep=None, drop=()) -> list[dict[str, Any]]:
        H, W = bgr.shape[:2]
        with self._lock:
            r = model.predict(bgr, imgsz=int(meta.get("imgsz", 960)), conf=conf, verbose=False,
                              device=0 if _cuda() else "cpu")[0]
        names = r.names
        out = []
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        for i, (b, c, k) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())):
            cname = names[int(k)]
            if cname not in HAZARD_KIND_MAP or cname in drop or (keep is not None and cname not in keep):
                continue
            kind, label, cat = HAZARD_KIND_MAP[cname]
            poly = None
            if polys[i] is not None and len(polys[i]) >= 3:
                poly = [[round(float(px) / W, 4), round(float(py) / H, 4)] for px, py in polys[i]]
            out.append({"cls": cname, "kind": kind, "label": label, "category": cat, "conf": float(c),
                        "xyxy": [float(v) for v in b], "polygon": poly})
        return out

    def hazards(self, bgr: np.ndarray, conf: float = 0.30) -> list[dict[str, Any]]:
        if self.hazard is None:
            return []
        out = self._predict(self.hazard, self.hazard_meta, bgr, conf, drop=self.specialist_classes)
        if self.hazard_sb is not None:
            out += self._predict(self.hazard_sb, self.hazard_sb_meta, bgr, conf, keep=self.specialist_classes)
        return out


_TRAINED: TrainedModels | None = None
_TRAINED_LOCK = threading.Lock()


def get_trained_models(reload: bool = False) -> TrainedModels:
    global _TRAINED
    with _TRAINED_LOCK:
        if _TRAINED is None or reload:
            _TRAINED = TrainedModels()
        return _TRAINED
