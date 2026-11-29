"""Real ground-aware multi-stage computer-vision engine for PolarEye Vision AI.

Runs locally on CUDA GPU or CPU using open-source PyTorch / Transformers weights:
  - Stage A: nvidia/segformer-b1-finetuned-cityscapes-1024-1024
      Semantic road / sidewalk / terrain / sky / building / vehicle segmentation.
      Constrains pavement hazards, snow coverage %, surface classification, and
      contour masks to walkable/drivable ground pixels so sky, facades, roofs,
      and vehicle bodies do not produce false pavement detections.
  - Stage B: PekingU/rtdetr_v2_r18vd
      Calibrated COCO detector for pedestrians, transit vehicles, road vehicles,
      and curb-encroaching parked cars.
  - Stage C: IDEA-Research/grounding-dino-tiny + CIDAS/clipseg-rd64-refined
      Ground-gated open-vocabulary winter hazard detection and Chaikin-smoothed
      segmentation contours (snowbanks, slush, puddles, glossy ice-risk patches,
      potholes/cracks, fallen branches, barriers/cones, blocked crosswalks).
  - Stage D: CLIP ViT-B/16 (via CLIPSeg.clip) batched crop-level negative verifier
      Scores hazard crops against explicit distractor classes (sky, building
      facade, street sign, grassy verge, vehicle body, tree canopy, intact smooth
      pavement) to filter out false positives cleanly.

RGB cameras cannot independently verify black ice; specular/reflective dark
pavement is reported honestly as "glossy_ice_risk" ("Glossy / Ice-risk").
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .vision_models import TRAINED_HAZARD_KINDS, get_trained_models

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "web" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

GROUND_SEG_ID = "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
RTDETR_ID = "PekingU/rtdetr_v2_r18vd"
DETECTOR_ID = "IDEA-Research/grounding-dino-tiny"
SEGMENTER_ID = "CIDAS/clipseg-rd64-refined"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Cityscapes 19-class indices
CS_ROAD = 0
CS_SIDEWALK = 1
CS_BUILDING = 2
CS_WALL = 3
CS_FENCE = 4
CS_POLE = 5
CS_TLIGHT = 6
CS_TSIGN = 7
CS_VEG = 8
CS_TERRAIN = 9
CS_SKY = 10
CS_PERSON = 11
CS_RIDER = 12
CS_CAR = 13
CS_TRUCK = 14
CS_BUS = 15
CS_TRAIN = 16
CS_MOTO = 17
CS_BIKE = 18

DINO_PROMPT = (
    "snowbank . snow drift . slush . water puddle . pothole . cracked asphalt . "
    "fallen tree branch . road barrier . traffic cone . crosswalk . icy glare ."
)

SEG_PROMPTS: list[tuple[str, str, str, float]] = [
    ("snowbank", "Snowbank accumulation", "piled snowbank or plowed snow mound beside a road or sidewalk", 0.46),
    ("snow", "Snow cover", "snow covered sidewalk or snow packed street surface", 0.45),
    ("slush", "Slush", "dirty grey brown melting winter slush and wet tire tracks on street asphalt", 0.44),
    ("glossy_ice_risk", "Glossy / Ice-risk", "shiny mirror-like wet water puddle or icy glare reflection on pavement", 0.45),
    ("pothole_crack", "Pothole / Crack", "pothole cavity or broken cracked damaged asphalt road pavement", 0.48),
    ("dry", "Dry pavement", "clean bare dry grey asphalt street or cleared concrete sidewalk", 0.48),
]

SURFACE_CLIP_PROMPTS: list[tuple[str, str]] = [
    ("dry", "a photo of clean dry bare asphalt street pavement or cleared stone sidewalk"),
    ("wet", "a photo of rain wet dark asphalt pavement with liquid water reflections above freezing"),
    ("slush", "a photo of dirty grey melting winter slush and wet snow tracks on street asphalt"),
    ("snow", "a photo of a winter sidewalk or street covered in white snow"),
    ("glossy_ice_risk", "a photo of mirror-like ice glaze or bright specular glare on cold dark pavement"),
]

LIGHTING_CLIP_PROMPTS: list[tuple[str, str]] = [
    ("daylight", "an outdoor daytime street photograph in bright natural daylight"),
    ("dusk", "an outdoor twilight dusk street photograph under overcast dim evening sky"),
    ("night", "an outdoor nighttime street photograph lit by streetlamps and vehicle headlights in darkness"),
]

CROP_POS_PROMPTS: list[tuple[str, str]] = [
    ("snowbank", "a deep white plowed snowbank or snow pile next to a sidewalk or road"),
    ("pothole_crack", "a deep broken asphalt pothole cavity with sharp crumbled edges in the road"),
    ("puddle_wet", "a wet water puddle or standing meltwater pool on asphalt pavement"),
    ("slush_patch", "dirty grey brown winter slush and churned melting snow on road pavement"),
    ("glossy_patch", "shiny mirror-like ice glaze or wet specular reflection on dark asphalt"),
    ("fallen_branch", "fallen tree branches and storm wood debris blocking a snowy street or path"),
    ("barrier", "an orange or white road construction barrier traffic cone or bollard"),
    ("infrastructure", "a street zebra crosswalk partially covered with winter snow or slush"),
]

CROP_NEG_PROMPTS: list[str] = [
    "open blue or overcast grey sky and clouds above buildings",
    "a brick concrete or painted building facade house wall and roof",
    "a street sign traffic pole signboard or storefront window",
    "dry brown or green grassy field green grass blades poking through snow roadside verge or hedge",
    "a parked or moving car van truck hood bumper wheel or body",
    "upright living green or snow-dusted tree canopy above the street",
    "clean smooth undamaged dry asphalt concrete or cobblestone pavement",
]

RTDETR_VER_NEG = [
    "a traffic sign bicycle icon poster or signboard",
    "a tree trunk snow-covered bush fire hydrant or fence post",
    "a snowbank wall pile or building window",
    "empty street pavement sidewalk or road asphalt",
]

SURFACE_LABELS = {
    "dry": "Dry",
    "wet": "Wet",
    "slush": "Slush",
    "snow": "Snow",
    "glossy_ice_risk": "Glossy / Ice-risk",
}

KIND_TO_POS_KEYS = {
    "snowbank": {"snowbank"},
    "pothole_crack": {"pothole_crack"},
    "puddle_wet": {"puddle_wet", "glossy_patch"},
    "slush_patch": {"slush_patch", "puddle_wet"},
    # glossy must look glossy/icy itself: a plain "wet puddle" score no longer passes it
    "glossy_patch": {"glossy_patch"},
    "fallen_branch": {"fallen_branch"},
    "barrier": {"barrier"},
    "blocked_crosswalk": {"infrastructure", "snowbank", "slush_patch"},
    "crosswalk": {"infrastructure"},
}

GROUND_SURFACE_KINDS = {"pothole_crack", "puddle_wet", "slush_patch", "glossy_patch", "crosswalk"}
OBSTRUCTION_KINDS = {"snowbank", "barrier", "fallen_branch", "blocked_crosswalk", "parked_vehicle"}


def _decode_image_b64(data_str: str) -> np.ndarray:
    if not data_str:
        raise ValueError("empty image payload")
    b64 = data_str.split(",", 1)[1] if "," in data_str and data_str.startswith("data:") else data_str
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("could not decode uploaded image")
    return bgr


def _clamp_box(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    a = max(0.0, min(1.0, min(x1, x2)))
    b = max(0.0, min(1.0, min(y1, y2)))
    c = max(0.0, min(1.0, max(x1, x2)))
    d = max(0.0, min(1.0, max(y1, y2)))
    return [round(a, 4), round(b, 4), round(max(0.005, c - a), 4), round(max(0.005, d - b), 4)]


def _box_inter_metrics(b1: list[float], b2: list[float]) -> tuple[float, float]:
    """Return (IoU, containment_ratio) where containment = inter / min(area1, area2)."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = max(1e-9, w1 * h1)
    a2 = max(1e-9, w2 * h2)
    union = a1 + a2 - inter
    return inter / max(1e-9, union), inter / min(a1, a2)


def _nms_detections(dets: list[dict], iou_th: float = 0.45, contain_th: float = 0.70) -> list[dict]:
    ordered = sorted(dets, key=lambda d: -d["confidence"])
    kept: list[dict] = []
    for cand in ordered:
        duplicate = False
        for k in kept:
            iou, contain = _box_inter_metrics(cand["bbox"], k["bbox"])
            same_group = (cand["kind"] == k["kind"]) or (cand["category"] == k["category"])
            if same_group and (iou >= iou_th or contain >= contain_th):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _chaikin_smooth_closed(pts: np.ndarray, iterations: int = 2, max_pts: int = 96) -> list[list[float]]:
    """Apply Chaikin corner-cutting smoothing to produce natural curved contour loops."""
    work = pts.astype(np.float32)
    for _ in range(iterations):
        n = len(work)
        if n < 3 or n * 2 > max_pts * 2:
            break
        nxt = np.roll(work, -1, axis=0)
        q = 0.75 * work + 0.25 * nxt
        r = 0.25 * work + 0.75 * nxt
        merged = np.empty((n * 2, 2), dtype=np.float32)
        merged[0::2] = q
        merged[1::2] = r
        work = merged
    if len(work) > max_pts:
        idx = np.linspace(0, len(work) - 1, max_pts, dtype=int)
        work = work[idx]
    return [[round(float(x), 4), round(float(y), 4)] for x, y in work]


def _smooth_mask_polygons(
    prob_map: np.ndarray,
    threshold: float,
    valid_mask: np.ndarray | None = None,
    max_polys: int = 3,
    min_area_frac: float = 0.012,
) -> tuple[list[list[list[float]]], float]:
    """Extract smooth multi-point contour polygons strictly inside valid_mask."""
    H, W = prob_map.shape
    work = cv2.GaussianBlur(prob_map.astype(np.float32), (7, 7), 1.3)
    if valid_mask is not None:
        work = work * valid_mask.astype(np.float32)
    binary = (work >= threshold).astype(np.uint8)
    if binary.any():
        k5 = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k5)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k5)

    denom = float(valid_mask.sum()) if (valid_mask is not None and valid_mask.any()) else float(H * W)
    area_frac = float(binary.sum()) / max(1.0, denom)
    if float(binary.mean()) < 0.005:
        return [], round(area_frac, 4)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_px_area = max(96.0, H * W * min_area_frac)
    scored: list[tuple[float, list[list[float]]]] = []
    for cnt in contours:
        a = cv2.contourArea(cnt)
        if a < min_px_area:
            continue
        peri = cv2.arcLength(cnt, True)
        eps = max(1.2, 0.0032 * peri)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 4:
            continue
        norm_pts = np.column_stack([
            approx[:, 0, 0].astype(np.float32) / float(W),
            approx[:, 0, 1].astype(np.float32) / float(H),
        ])
        smooth_pts = _chaikin_smooth_closed(norm_pts, iterations=2, max_pts=92)
        if len(smooth_pts) >= 6:
            scored.append((a, smooth_pts))
    scored.sort(key=lambda item: -item[0])
    return [pts for _, pts in scored[:max_polys]], round(area_frac, 4)


def _box_mask_polygon(
    bbox: list[float],
    prob_map: np.ndarray | None,
    valid_mask: np.ndarray | None,
    img_shape: tuple[int, int],
) -> list[list[float]] | None:
    """Compute a smooth instance contour inside bbox from CLIPSeg or semantic SegFormer mask."""
    H, W = img_shape[:2]
    x, y, w, h = bbox
    x1 = max(0, min(W - 4, int(x * W)))
    y1 = max(0, min(H - 4, int(y * H)))
    x2 = max(x1 + 4, min(W, int((x + w) * W)))
    y2 = max(y1 + 4, min(H, int((y + h) * H)))
    bh, bw = y2 - y1, x2 - x1
    if bw < 10 or bh < 10:
        return None

    binary = None
    if prob_map is not None:
        crop = prob_map[y1:y2, x1:x2].astype(np.float32)
        if valid_mask is not None:
            crop = crop * valid_mask[y1:y2, x1:x2].astype(np.float32)
        hi = float(np.percentile(crop, 82))
        if hi >= 0.24:
            thr = max(0.22, min(0.55, float(crop.mean() + 0.14 * crop.std())))
            binary = (cv2.GaussianBlur(crop, (5, 5), 1.0) >= thr).astype(np.uint8)
    elif valid_mask is not None:
        sub = valid_mask[y1:y2, x1:x2].astype(np.uint8)
        if 0.08 <= float(sub.mean()) <= 0.96:
            binary = sub

    if binary is None or binary.mean() < 0.06:
        return None

    k3 = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k3)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < max(24.0, bw * bh * 0.07):
        return None
    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, max(1.0, 0.004 * peri), True)
    if len(approx) < 4:
        return None
    norm_pts = np.column_stack([
        (x1 + approx[:, 0, 0].astype(np.float32)) / float(W),
        (y1 + approx[:, 0, 1].astype(np.float32)) / float(H),
    ])
    return _chaikin_smooth_closed(norm_pts, iterations=2, max_pts=68)


def _canonical_detection(raw_label: str) -> tuple[str, str, str] | None:
    t = raw_label.lower().strip()
    if t in ("asphalt", "snow", "water", "road", "street", "sidewalk", "tree", "parked", "cracked", "damaged", "ice", "wet", "pavement"):
        return None
    if any(k in t for k in ("fallen", "branch")):
        return "fallen_branch", "Fallen branch / debris", "obstruction"
    if any(k in t for k in ("pothole", "##hole", "crack")):
        return "pothole_crack", "Pothole / crack", "pavement_damage"
    if any(k in t for k in ("snowbank", "##bank", "snow drift", "drift", "snow pile")):
        return "snowbank", "Snowbank", "obstruction"
    if any(k in t for k in ("ice patch", "icy glare", "glossy", "glaze", "icy")):
        return "glossy_patch", "Glossy / ice-risk patch", "surface_hazard"
    if any(k in t for k in ("slush", "##ush")):
        return "slush_patch", "Slush accumulation", "surface_hazard"
    if "puddle" in t:
        return "puddle_wet", "Wet puddle", "surface_hazard"
    if "crosswalk" in t:
        return "crosswalk", "Crosswalk", "obstruction"
    if any(k in t for k in ("barrier", "traffic cone", "cone")):
        return "barrier", "Road barrier / cone", "obstruction"
    return None


def _cv_metrics(
    bgr: np.ndarray,
    gloss_map: np.ndarray | None,
    surface_ground_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute lighting, ground-only snow %, and ground-only RGB specular intensity."""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mean_luma = float(gray.mean())
    dark_frac = float((gray < 0.22).mean())

    g_bool = surface_ground_mask.astype(bool)
    if not g_bool.any():
        g_bool = np.zeros((H, W), dtype=bool)
        g_bool[int(H * 0.45):, :] = True

    v_norm = hsv[:, :, 2].astype(np.float32) / 255.0
    s_norm = hsv[:, :, 1].astype(np.float32) / 255.0
    snow_hsv_frac = float(((v_norm > 0.66) & (s_norm < 0.26))[g_bool].mean())

    g_u8 = (gray * 255).astype(np.uint8)
    tophat = cv2.morphologyEx(g_u8, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    spec_seg = float(np.percentile(gloss_map[g_bool], 88)) if gloss_map is not None else 0.0
    spec_th = float(np.percentile(tophat[g_bool], 90))
    spec_score = min(1.0, max(0.02, 0.62 * spec_seg + 0.38 * min(1.0, spec_th * 2.2)))

    return {
        "mean_luma": round(mean_luma, 3),
        "dark_frac": round(dark_frac, 3),
        "snow_hsv_frac": round(snow_hsv_frac, 3),
        "rgb_specular_score": round(float(spec_score), 3),
        "texture": round(float(max(0.03, min(0.32, lap[g_bool].mean() * 1.25))), 3),
    }


class VisionEngine:
    """Thread-safe local 4-stage GPU/CPU CV engine with LRU image analysis cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._loaded = False
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_ms: float = 0.0
        self._cache: OrderedDict[str, dict] = OrderedDict()

        self._sf_model = None
        self._rt_model = None
        self._gd_tok = None
        self._gd_proc = None
        self._gd_model = None
        self._cs_tok = None
        self._cs_ip = None
        self._clip_ip = None
        self._cs_model = None
        self._clip_surf_inputs: dict[str, torch.Tensor] = {}
        self._clip_light_inputs: dict[str, torch.Tensor] = {}
        self._seg_text_inputs: dict[str, torch.Tensor] = {}
        self._verifier_text_inputs: dict[str, torch.Tensor] = {}
        self._rtdetr_ver_inputs: dict[str, torch.Tensor] = {}
        self._trained = None  # vision_models.TrainedModels (optional fine-tuned stages)

    @property
    def model_version(self) -> str:
        return self._trained.version if self._trained is not None else "zero-shot"

    def _from_pretrained(self, fn, model_id: str, **kw):
        try:
            return fn(model_id, local_files_only=True, **kw)
        except OSError:
            return fn(model_id, **kw)

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()
            from transformers import (
                AutoTokenizer,
                CLIPImageProcessorPil,
                CLIPSegForImageSegmentation,
                GroundingDinoForObjectDetection,
                GroundingDinoImageProcessorPil,
                GroundingDinoProcessor,
                RTDetrV2ForObjectDetection,
                SegformerForSemanticSegmentation,
            )

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = dev

            # Stage A: Cityscapes Semantic Scene Segmentation
            self._sf_model = self._from_pretrained(
                SegformerForSemanticSegmentation.from_pretrained,
                GROUND_SEG_ID,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).to(dev).eval()

            # Stage B: RT-DETRv2 COCO Pedestrians & Vehicles
            self._rt_model = self._from_pretrained(
                RTDetrV2ForObjectDetection.from_pretrained,
                RTDETR_ID,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).to(dev).eval()

            # Stage C: Open-vocab GroundingDINO + CLIPSeg segmentation
            self._gd_tok = self._from_pretrained(AutoTokenizer.from_pretrained, DETECTOR_ID)
            gd_ip = GroundingDinoImageProcessorPil(size={"shortest_edge": 640, "longest_edge": 960})
            self._gd_proc = GroundingDinoProcessor(image_processor=gd_ip, tokenizer=self._gd_tok)
            self._gd_model = self._from_pretrained(
                GroundingDinoForObjectDetection.from_pretrained,
                DETECTOR_ID,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).to(dev).eval()

            self._cs_tok = self._from_pretrained(AutoTokenizer.from_pretrained, SEGMENTER_ID)
            self._cs_ip = CLIPImageProcessorPil(size={"height": 352, "width": 352}, do_center_crop=False)
            self._clip_ip = CLIPImageProcessorPil(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224})
            self._cs_model = self._from_pretrained(
                CLIPSegForImageSegmentation.from_pretrained,
                SEGMENTER_ID,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            ).to(dev).eval()

            self._seg_text_inputs = {
                k: v.to(dev)
                for k, v in self._cs_tok([p[2] for p in SEG_PROMPTS], padding=True, return_tensors="pt").items()
            }
            self._clip_surf_inputs = {
                k: v.to(dev)
                for k, v in self._cs_tok([p[1] for p in SURFACE_CLIP_PROMPTS], padding=True, return_tensors="pt").items()
            }
            self._clip_light_inputs = {
                k: v.to(dev)
                for k, v in self._cs_tok([p[1] for p in LIGHTING_CLIP_PROMPTS], padding=True, return_tensors="pt").items()
            }
            ver_texts = [p[1] for p in CROP_POS_PROMPTS] + list(CROP_NEG_PROMPTS)
            self._verifier_text_inputs = {
                k: v.to(dev)
                for k, v in self._cs_tok(ver_texts, padding=True, return_tensors="pt").items()
            }
            rt_ver_texts = [
                "a real pedestrian walking on a street or sidewalk",
                "a real passenger car van suv or truck on a street",
                "a city transit bus or tram streetcar",
            ] + RTDETR_VER_NEG
            self._rtdetr_ver_inputs = {
                k: v.to(dev)
                for k, v in self._cs_tok(rt_ver_texts, padding=True, return_tensors="pt").items()
            }

            # Fine-tuned PolarEye models (surface classifier / surface segmenter / hazard YOLO-seg), if present
            self._trained = get_trained_models()

            gc.collect()
            self._load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._loaded = True

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "device": self._device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0,
            "load_ms": self._load_ms,
            "models": {
                "ground_segmenter": GROUND_SEG_ID,
                "object_detector": RTDETR_ID,
                "detector": DETECTOR_ID,
                "segmenter": SEGMENTER_ID,
                "classifier": f"{SEGMENTER_ID}::clip",
            },
            "trained_models": self._trained.describe() if self._trained is not None else None,
            "rgb_black_ice_policy": "rgb_cannot_confirm_black_ice",
        }

    def _run_segformer(self, rgb_np: np.ndarray) -> np.ndarray:
        """Run SegFormer Cityscapes natively via OpenCV + PyTorch (no torchvision needed)."""
        H, W = rgb_np.shape[:2]
        tw, th = (768, 512) if W >= H else (512, 768)
        resized = cv2.resize(rgb_np, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
        pv = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        out = self._sf_model(pixel_values=pv)
        logits_up = torch.nn.functional.interpolate(
            out.logits.float(), size=(H, W), mode="bilinear", align_corners=False
        )
        return logits_up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    def _run_rtdetr(self, rgb_np: np.ndarray) -> list[tuple[int, float, list[float]]]:
        """Run RT-DETRv2 R18vd on [0..1] RGB 640x640 tensor per preprocessor_config.json."""
        resized = cv2.resize(rgb_np, (640, 640), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        pv = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        out = self._rt_model(pixel_values=pv)
        probs = torch.sigmoid(out.logits[0]).detach().float()
        scores, labels = probs.max(dim=-1)
        boxes = out.pred_boxes[0].detach().float().cpu().numpy()
        scores_np = scores.cpu().numpy()
        labels_np = labels.cpu().numpy()

        target_coco = {0, 2, 5, 6, 7}
        results: list[tuple[int, float, list[float]]] = []
        for idx in range(len(scores_np)):
            sc = float(scores_np[idx])
            cid = int(labels_np[idx])
            if sc < 0.45 or cid not in target_coco:
                continue
            cx, cy, w, h = [float(v) for v in boxes[idx]]
            bbox = _clamp_box(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)
            if bbox[2] * bbox[3] > 0.86 or bbox[2] * bbox[3] < 0.002:
                continue
            results.append((cid, sc, bbox))
        return results

    def _build_ground_masks(self, bgr: np.ndarray, seg_id: np.ndarray) -> dict[str, Any]:
        """Build sky, building, vehicle, and snow-safe walkable ground masks from SegFormer."""
        H, W = seg_id.shape
        # Real sky connects to the upper half of the frame; discard isolated snow pockets below
        raw_sky = (seg_id == CS_SKY).astype(np.uint8)
        sky_mask = np.zeros((H, W), dtype=bool)
        if raw_sky.any():
            n_sky, sky_lbl = cv2.connectedComponents(raw_sky)
            top_lim = int(H * 0.45)
            valid_sky_ids = set(np.unique(sky_lbl[:top_lim, :])) - {0}
            if valid_sky_ids:
                sky_mask = np.isin(sky_lbl, list(valid_sky_ids))
        building_mask = np.isin(seg_id, (CS_BUILDING, CS_WALL, CS_FENCE))
        struct_mask = np.isin(seg_id, (CS_BUILDING, CS_WALL, CS_FENCE, CS_POLE, CS_TLIGHT, CS_TSIGN))
        veg_mask = seg_id == CS_VEG
        veh_seg_mask = np.isin(seg_id, (CS_CAR, CS_TRUCK, CS_BUS, CS_TRAIN, CS_MOTO, CS_BIKE))
        sidewalk_mask = seg_id == CS_SIDEWALK
        road_mask = seg_id == CS_ROAD
        cityscapes_ground = np.isin(seg_id, (CS_ROAD, CS_SIDEWALK, CS_TERRAIN))

        sky_or_bldg = sky_mask | (seg_id == CS_BUILDING)
        horizon_y = np.full(W, int(H * 0.32), dtype=np.int32)
        upper_lim = int(H * 0.72)
        for x in range(W):
            col = sky_or_bldg[:upper_lim, x]
            ys = np.where(col)[0]
            if len(ys):
                horizon_y[x] = int(ys.max())
        horizon_y = cv2.GaussianBlur(horizon_y.astype(np.float32).reshape(1, -1), (31, 1), 0).ravel().astype(np.int32)
        yy = np.arange(H, dtype=np.int32)[:, None]
        below_horizon = yy >= np.maximum(int(H * 0.36), horizon_y[None, :] + int(H * 0.05))

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        v_norm = hsv[:, :, 2].astype(np.float32) / 255.0
        s_norm = hsv[:, :, 1].astype(np.float32) / 255.0
        white_snow = (v_norm > 0.65) & (s_norm < 0.25)

        strict_non_ground = sky_mask | building_mask | struct_mask | veh_seg_mask
        # Treat SegFormer-mislabeled foreground snow-as-sky islands as snow candidates if below horizon
        false_sky_snow = (seg_id == CS_SKY) & ~sky_mask
        snow_cand = ((white_snow | false_sky_snow) & below_horizon & ~strict_non_ground & ~veg_mask).astype(np.uint8)
        snow_rescued = np.zeros_like(snow_cand, dtype=bool)
        if cityscapes_ground.any() and snow_cand.any():
            _, lbl_img = cv2.connectedComponents(snow_cand | cityscapes_ground.astype(np.uint8))
            seed_lbls = set(np.unique(lbl_img[cityscapes_ground])) - {0}
            if seed_lbls:
                snow_rescued = np.isin(lbl_img, list(seed_lbls)) & (snow_cand.astype(bool))

        combined_ground = (cityscapes_ground | snow_rescued).astype(np.uint8)
        k7 = np.ones((7, 7), np.uint8)
        combined_ground = cv2.morphologyEx(combined_ground, cv2.MORPH_CLOSE, k7).astype(bool)
        ground_mask = combined_ground & ~strict_non_ground & ~veg_mask

        if float(ground_mask.mean()) < 0.08 and float((sky_mask | (seg_id == CS_BUILDING)).mean()) < 0.06:
            fallback_floor = np.zeros((H, W), dtype=bool)
            fallback_floor[int(H * 0.05):, :] = True
            ground_mask = fallback_floor & ~strict_non_ground & ~veg_mask

        return {
            "sky_mask": sky_mask,
            "building_mask": building_mask,
            "struct_mask": struct_mask,
            "veg_mask": veg_mask,
            "veh_seg_mask": veh_seg_mask,
            "sidewalk_mask": sidewalk_mask,
            "road_mask": road_mask,
            "ground_mask": ground_mask,
            "horizon_y": horizon_y,
        }

    def _run_neural_models(self, bgr: np.ndarray) -> dict[str, Any]:
        """Run 4-stage pipeline: SegFormer + RT-DETRv2 + GroundingDINO + CLIPSeg + CLIP verifier."""
        self.ensure_loaded()
        H, W = bgr.shape[:2]
        rgb_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        hsv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        rgb_pil = Image.fromarray(rgb_np)
        dev = self._device

        def sync():
            if dev == "cuda":
                torch.cuda.synchronize()

        with self._infer_lock, torch.inference_mode():
            # --- Stage A: Semantic scene segmentation (SegFormer) ---
            sync()
            t_sf0 = time.perf_counter()
            seg_id = self._run_segformer(rgb_np)
            sync()
            sf_ms = (time.perf_counter() - t_sf0) * 1000.0

            masks_info = self._build_ground_masks(bgr, seg_id)
            sky_mask = masks_info["sky_mask"]
            building_mask = masks_info["building_mask"]
            veg_mask = masks_info["veg_mask"]
            veh_seg_mask = masks_info["veh_seg_mask"]
            sidewalk_mask = masks_info["sidewalk_mask"]
            road_mask = masks_info["road_mask"]
            ground_mask = masks_info["ground_mask"]
            horizon_y = masks_info["horizon_y"]

            # --- Stage B: Calibrated person & vehicle detection (RT-DETRv2 + CLIP sanity gate) ---
            sync()
            t_rt0 = time.perf_counter()
            rtdetr_raw = self._run_rtdetr(rgb_np)
            sync()
            rt_ms = (time.perf_counter() - t_rt0) * 1000.0

            rt_kept: list[tuple[int, float, list[float]]] = []
            rt_need_ver: list[tuple[int, float, list[float]]] = []
            for cid, sc, bbox in rtdetr_raw:
                bx1, by1 = max(0, int(bbox[0] * W)), max(0, int(bbox[1] * H))
                bx2, by2 = min(W, int((bbox[0] + bbox[2]) * W)), min(H, int((bbox[1] + bbox[3]) * H))
                if bx2 <= bx1 + 4 or by2 <= by1 + 4:
                    continue
                sign_f = float((seg_id == CS_TSIGN)[by1:by2, bx1:bx2].mean())
                bldg_f = float(building_mask[by1:by2, bx1:bx2].mean())
                veh_seg_f = float(veh_seg_mask[by1:by2, bx1:bx2].mean())
                pers_seg_f = float(np.isin(seg_id, (CS_PERSON, CS_RIDER))[by1:by2, bx1:bx2].mean())
                if cid == 0 and (sign_f > 0.15 or (bbox[1] + bbox[3] < 0.25 and pers_seg_f < 0.08)):
                    continue
                if cid in (2, 7) and bldg_f > 0.45 and veh_seg_f < 0.05:
                    continue
                if sc < 0.78:
                    rt_need_ver.append((cid, sc, bbox))
                else:
                    rt_kept.append((cid, sc, bbox))

            if rt_need_ver:
                rt_crops = []
                for _, _, bbox in rt_need_ver:
                    cx1, cy1 = max(0, int(bbox[0] * W)), max(0, int(bbox[1] * H))
                    cx2, cy2 = min(W, max(cx1 + 8, int((bbox[0] + bbox[2]) * W))), min(H, max(cy1 + 8, int((bbox[1] + bbox[3]) * H)))
                    rt_crops.append(Image.fromarray(rgb_np[cy1:cy2, cx1:cx2]))
                pv_rt = self._clip_ip(images=rt_crops, return_tensors="pt")["pixel_values"].to(dev)
                rt_ver_out = self._cs_model.clip(
                    pixel_values=pv_rt,
                    input_ids=self._rtdetr_ver_inputs["input_ids"],
                    attention_mask=self._rtdetr_ver_inputs["attention_mask"],
                )
                rt_probs = torch.softmax(rt_ver_out.logits_per_image.detach().float(), dim=-1).cpu().numpy()
                for (cid, sc, bbox), rp in zip(rt_need_ver, rt_probs):
                    pos_i = 0 if cid == 0 else (2 if cid in (5, 6) else 1)
                    neg_sum = float(rp[3:].sum())
                    if float(rp[pos_i]) >= 0.22 and neg_sum < 0.65:
                        rt_kept.append((cid, sc, bbox))

            # Remove implausibly wide person boxes that wrap a pedestrian + surrounding bush/branch
            person_boxes = [(sc, bbox) for cid, sc, bbox in rt_kept if cid == 0]
            filtered_rt: list[tuple[int, float, list[float]]] = []
            for cid, sc, bbox in rt_kept:
                if cid == 0 and bbox[2] > bbox[3] * 1.15:
                    has_tighter_inner = any(
                        pb is not bbox and _box_inter_metrics(bbox, pb)[1] >= 0.70 and pb[2] < bbox[2] * 0.75
                        for _, pb in person_boxes
                    )
                    if has_tighter_inner:
                        continue
                filtered_rt.append((cid, sc, bbox))

            veh_box_mask = np.zeros((H, W), dtype=bool)
            stage_b_dets: list[dict] = []
            for idx, (cid, sc, bbox) in enumerate(filtered_rt):
                bx1 = max(0, int(bbox[0] * W))
                by1 = max(0, int(bbox[1] * H))
                bx2 = min(W, int((bbox[0] + bbox[2]) * W))
                by2 = min(H, int((bbox[1] + bbox[3]) * H))
                if cid == 0:
                    kind, lbl, cat = "pedestrian", "Pedestrian", "pedestrian"
                    inst_m = np.isin(seg_id, (CS_PERSON, CS_RIDER))
                elif cid in (5, 6):
                    kind, lbl, cat = "transit_vehicle", "Transit vehicle", "vehicle"
                    inst_m = veh_seg_mask
                    veh_box_mask[by1:by2, bx1:bx2] = True
                else:
                    bot_y1 = max(by1, by2 - max(6, int((by2 - by1) * 0.22)))
                    sw_ov = float(sidewalk_mask[bot_y1:by2, bx1:bx2].mean()) if by2 > bot_y1 and bx2 > bx1 else 0.0
                    rd_ov = float(road_mask[bot_y1:by2, bx1:bx2].mean()) if by2 > bot_y1 and bx2 > bx1 else 0.0
                    if bbox[2] * bbox[3] >= 0.012 and sw_ov >= 0.26 and rd_ov < 0.45:
                        kind, lbl, cat = "parked_vehicle", "Curb-parked vehicle", "obstruction"
                    else:
                        kind, lbl, cat = "traffic_vehicle", "Vehicle", "vehicle"
                    inst_m = veh_seg_mask
                    veh_box_mask[by1:by2, bx1:bx2] = True

                poly = _box_mask_polygon(bbox, None, inst_m, (H, W))
                stage_b_dets.append({
                    "id": f"rt-{idx}",
                    "kind": kind,
                    "label": lbl,
                    "raw_label": f"rtdetr:{cid}",
                    "category": cat,
                    "confidence": round(sc, 3),
                    "bbox": bbox,
                    "area_pct": round(bbox[2] * bbox[3] * 100.0, 1),
                    "mask_polygon": poly,
                    "verifier_source": "rtdetr_v2",
                })

            surface_ground_mask = ground_mask & ~veh_seg_mask & ~veh_box_mask & ~veg_mask

            # --- Stage C1: GroundingDINO open-vocab winter hazard detector ---
            sync()
            t_det0 = time.perf_counter()
            gd_in = self._gd_proc(images=rgb_pil, text=DINO_PROMPT, return_tensors="pt")
            gd_in = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in gd_in.items()}
            gd_out = self._gd_model(**gd_in)
            parsed = self._gd_proc.post_process_grounded_object_detection(
                gd_out,
                gd_in["input_ids"],
                threshold=0.18,
                text_threshold=0.18,
                target_sizes=[(H, W)],
            )[0]
            sync()
            det_ms = (time.perf_counter() - t_det0) * 1000.0

            # --- Stage C2: Open-vocabulary semantic masks (CLIPSeg) ---
            sync()
            t_seg0 = time.perf_counter()
            pv_seg = self._cs_ip(images=rgb_pil, return_tensors="pt")["pixel_values"].to(dev)
            n_seg = len(SEG_PROMPTS)
            seg_out = self._cs_model(
                pixel_values=pv_seg.repeat(n_seg, 1, 1, 1),
                input_ids=self._seg_text_inputs["input_ids"],
                attention_mask=self._seg_text_inputs["attention_mask"],
            )
            seg_probs_small = torch.sigmoid(seg_out.logits).detach().float()
            seg_probs = torch.nn.functional.interpolate(
                seg_probs_small.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
            ).squeeze(1).cpu().numpy()
            sync()
            seg_ms = (time.perf_counter() - t_seg0) * 1000.0

            seg_maps = {SEG_PROMPTS[i][0]: seg_probs[i] for i in range(len(SEG_PROMPTS))}

            # Connected-component + curb dilation snowbank rescue (captures tall overcast snowblower walls without touching brick facades)
            overcast_snow_px = (seg_maps["snowbank"] >= 0.26) & (hsv_full[:, :, 1] < 68) & (hsv_full[:, :, 2] > 95)
            bright_snow_px = (hsv_full[:, :, 2] > 158) & (hsv_full[:, :, 1] < 58) & (seg_maps["snowbank"] >= 0.16)
            yy_full = np.arange(H, dtype=np.int32)[:, None]
            upper_bldg_facade = (seg_id == CS_BUILDING) & (
                yy_full < np.maximum(int(H * 0.22), horizon_y[None, :] - int(H * 0.02))
            )
            snow_wall_cand = (
                (bright_snow_px | overcast_snow_px)
                & (yy_full >= int(H * 0.18))
                & ~sky_mask
                & ~veg_mask
                & ~veh_seg_mask
                & ~veh_box_mask
                & ~upper_bldg_facade
            )
            adj_snowbanks = np.zeros((H, W), dtype=bool)
            if ground_mask.any() and snow_wall_cand.any():
                k_seed = np.ones((9, 9), np.uint8)
                seed_gnd = cv2.dilate(ground_mask.astype(np.uint8), k_seed).astype(bool)
                _, sb_lbl = cv2.connectedComponents((snow_wall_cand | seed_gnd).astype(np.uint8))
                sb_ids = set(np.unique(sb_lbl[seed_gnd])) - {0}
                if sb_ids:
                    adj_snowbanks = np.isin(sb_lbl, list(sb_ids)) & snow_wall_cand
            k_curb = np.ones((max(9, int(H * 0.05) | 1), max(9, int(W * 0.04) | 1)), np.uint8)
            curb_ground_mask = (
                (cv2.dilate(ground_mask.astype(np.uint8), k_curb).astype(bool) & ~sky_mask & ~(seg_id == CS_BUILDING) & ~veh_seg_mask & ~veh_box_mask & ~veg_mask)
                | adj_snowbanks
            )
            bank_building_mask = building_mask & ~adj_snowbanks

            # --- Stage D1: Ground-only Scene Surface & Full-Frame Lighting (CLIP) ---
            sync()
            t_cls0 = time.perf_counter()
            ys_g, xs_g = np.where(surface_ground_mask)
            if len(xs_g) >= 64:
                gx0, gx1 = int(xs_g.min()), min(W, int(xs_g.max()) + 1)
                gy0, gy1 = int(ys_g.min()), min(H, int(ys_g.max()) + 1)
                g_rgb = rgb_np.copy()
                g_rgb[~surface_ground_mask] = (64, 68, 72)
                g_pil = Image.fromarray(g_rgb[gy0:gy1, gx0:gx1])
            else:
                g_pil = rgb_pil

            pv_surf = self._clip_ip(images=g_pil, return_tensors="pt")["pixel_values"].to(dev)
            surf_out = self._cs_model.clip(
                pixel_values=pv_surf,
                input_ids=self._clip_surf_inputs["input_ids"],
                attention_mask=self._clip_surf_inputs["attention_mask"],
            )
            surf_probs_raw = torch.softmax(surf_out.logits_per_image[0].detach().float(), dim=-1).cpu().numpy()

            pv_light = self._clip_ip(images=rgb_pil, return_tensors="pt")["pixel_values"].to(dev)
            light_out = self._cs_model.clip(
                pixel_values=pv_light,
                input_ids=self._clip_light_inputs["input_ids"],
                attention_mask=self._clip_light_inputs["attention_mask"],
            )
            light_probs_raw = torch.softmax(light_out.logits_per_image[0].detach().float(), dim=-1).cpu().numpy()

            # --- Stage F (optional): fine-tuned PolarEye models override zero-shot surface maps ---
            tr = self._trained
            trained_dets: list[dict] = []
            surface_source = "clip_zero_shot"
            if tr is not None and tr.any_loaded:
                t_tr0 = time.perf_counter()
                seg_p = tr.surface_segment(rgb_np)
                if seg_p is not None:
                    g32 = surface_ground_mask.astype(np.float32)
                    seg_maps["snow"] = 0.30 * seg_maps["snow"] + 0.70 * seg_p["snow"] * g32
                    seg_maps["slush"] = 0.30 * seg_maps["slush"] + 0.70 * seg_p["slush"] * g32
                    seg_maps["dry"] = 0.30 * seg_maps["dry"] + 0.70 * seg_p["dry"] * g32
                    # wet pavement is NOT ice: keep only the glossy part that is also wet per the trained map
                    seg_maps["glossy_ice_risk"] = seg_maps["glossy_ice_risk"] * np.clip(seg_p["wet"] * 1.6, 0.0, 1.0)
                    surface_source = "trained_segmenter"
                patch = tr.surface_patches(rgb_np, surface_ground_mask)
                if patch is not None:
                    cls_probs, dense = patch
                    keys = [k for k, _ in SURFACE_CLIP_PROMPTS]
                    clip_p = {k: float(surf_probs_raw[i]) for i, k in enumerate(keys)}
                    w_tr = 0.75
                    tr_top = max(keys, key=lambda k: cls_probs.get(k, 0.0))
                    if tr_top == "dry" and clip_p.get("slush", 0.0) + clip_p.get("snow", 0.0) + clip_p.get("glossy_ice_risk", 0.0) >= 0.60:
                        # safety bias: calling an icy/frosted surface "dry" is the costliest error, and RSCD has
                        # little frost-type ice, so when the models disagree on dry vs. slippery give CLIP equal say
                        w_tr = 0.50
                    surf_probs_raw = np.array([(1.0 - w_tr) * clip_p[k] + w_tr * cls_probs.get(k, 0.0) for k in keys], dtype=np.float32)
                    # ice-risk only where the RSCD classifier sees ice-like patches (stops the whole-path glossy blob)
                    seg_maps["glossy_ice_risk"] = seg_maps["glossy_ice_risk"] * np.clip(dense["glossy_ice_risk"] * 2.5 + 0.15, 0.0, 1.0)
                    surface_source = "trained_classifier" if surface_source == "clip_zero_shot" else "trained_segmenter+classifier"
                veh_any = veh_seg_mask | veh_box_mask
                for j, hz in enumerate(tr.hazards(bgr)):
                    x1, y1, x2, y2 = hz["xyxy"]
                    bbox = _clamp_box(x1 / W, y1 / H, x2 / W, y2 / H)
                    bx1, by1, bx2, by2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
                    if bx2 <= bx1 + 2 or by2 <= by1 + 2:
                        continue
                    if hz["polygon"]:
                        m = np.zeros((H, W), np.uint8)
                        cv2.fillPoly(m, [np.array([[p[0] * W, p[1] * H] for p in hz["polygon"]], np.int32)], 1)
                        m = m.astype(bool)
                    else:
                        m = np.zeros((H, W), bool); m[by1:by2, bx1:bx2] = True
                    area = max(1, int(m.sum()))
                    sky_f = float((m & sky_mask).sum()) / area
                    veh_f = float((m & veh_any).sum()) / area
                    if sky_f > 0.05 or (veh_f > 0.35 and hz["kind"] != "fallen_branch"):
                        continue  # hazards live on the ground, not on the sky or on car bodies
                    if hz["kind"] == "snowbank" and veh_f > 0.0:
                        m &= ~veh_any  # trim any overlap with parked cars instead of painting over them
                    if hz["kind"] == "snowbank":
                        # accepted trained snowbanks feed the snowbank map so they count toward snow coverage
                        seg_maps["snowbank"] = np.maximum(seg_maps["snowbank"], m.astype(np.float32) * 0.85)
                        curb_ground_mask = curb_ground_mask | m  # Cityscapes often calls snow walls "building"
                    poly = hz["polygon"]
                    if hz["kind"] == "snowbank" and veh_f > 0.0:
                        poly_list, _ = _smooth_mask_polygons(m.astype(np.float32), 0.5, valid_mask=None, max_polys=1, min_area_frac=0.002)
                        poly = poly_list[0] if poly_list else poly
                    trained_dets.append({
                        "id": f"hz-{j}",
                        "kind": hz["kind"],
                        "label": hz["label"],
                        "raw_label": f"hazard:{hz['cls']}",
                        "category": hz["category"],
                        "confidence": round(min(0.97, hz["conf"]), 3),
                        "bbox": bbox,
                        "area_pct": round(float(m.mean() * 100.0), 2),
                        "mask_polygon": poly,
                        "verifier_source": "polareye_hazard_seg",
                    })
                trained_ms = (time.perf_counter() - t_tr0) * 1000.0
            else:
                trained_ms = 0.0
            hazard_model_on = tr is not None and tr.hazard is not None

            snow_seg_preview = np.maximum(seg_maps["snow"], seg_maps["snowbank"])
            raw_snow_frac = float((snow_seg_preview[surface_ground_mask] >= 0.32).mean()) if surface_ground_mask.any() else 0.0
            curb_snowbank_frac = float((seg_maps["snowbank"][curb_ground_mask] >= 0.44).mean()) if curb_ground_mask.any() else 0.0

            candidates: list[dict] = []
            boxes_t = parsed["boxes"].detach().cpu().numpy()
            scores_t = parsed["scores"].detach().cpu().numpy()
            labels_t = parsed.get("text_labels") or parsed.get("labels") or []

            for idx, (box_xyxy, sc, raw_lbl) in enumerate(zip(boxes_t, scores_t, labels_t)):
                x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                bbox = _clamp_box(x1 / W, y1 / H, x2 / W, y2 / H)
                area_norm = bbox[2] * bbox[3]
                if area_norm > 0.84 or area_norm < 0.0025:
                    continue
                mapped = _canonical_detection(str(raw_lbl))
                if mapped is None:
                    continue
                kind, clean_lbl, cat = mapped
                if hazard_model_on and kind in TRAINED_HAZARD_KINDS:
                    continue  # the fine-tuned hazard segmenter owns these classes

                bx1, by1 = max(0, int(bbox[0] * W)), max(0, int(bbox[1] * H))
                bx2, by2 = min(W, int((bbox[0] + bbox[2]) * W)), min(H, int((bbox[1] + bbox[3]) * H))
                if bx2 <= bx1 + 4 or by2 <= by1 + 4:
                    continue

                sky_f = float(sky_mask[by1:by2, bx1:bx2].mean())
                bldg_f = float((bank_building_mask if kind == "snowbank" else building_mask)[by1:by2, bx1:bx2].mean())
                veh_f = float((veh_seg_mask | veh_box_mask)[by1:by2, bx1:bx2].mean())
                gnd_f = float(ground_mask[by1:by2, bx1:bx2].mean())
                veg_f = float(veg_mask[by1:by2, bx1:bx2].mean())
                bot_y1 = max(by1, by2 - max(4, (by2 - by1) // 3))
                bot_gnd_f = float(curb_ground_mask[bot_y1:by2, bx1:bx2].mean())
                cx_px = min(W - 1, max(0, (bx1 + bx2) // 2))
                cy_px = (by1 + by2) // 2

                if kind in GROUND_SURFACE_KINDS:
                    if sky_f > 0.015 or bldg_f > 0.10 or veh_f > 0.14 or veg_f > 0.25 or gnd_f < 0.55:
                        continue
                    # Reject false pothole boxes on thin glossy road glaze with no dark broken cavity contrast
                    if kind == "pothole_crack":
                        box_gray = gray_full[by1:by2, bx1:bx2]
                        p10 = float(np.percentile(box_gray, 10))
                        p80 = float(np.percentile(box_gray, 80))
                        if p10 >= 0.22 or (p80 - p10) < 0.22:
                            continue
                    g_purity = gnd_f
                elif kind == "fallen_branch":
                    if sky_f > 0.04 or bldg_f > 0.24 or veh_f > 0.22:
                        continue
                    if bot_gnd_f < 0.32 or cy_px < int(horizon_y[cx_px] * 0.90):
                        continue
                    g_purity = bot_gnd_f
                else:  # snowbank or barrier
                    if sky_f > 0.03 or bldg_f > 0.22 or veh_f > 0.22 or bot_gnd_f < 0.42:
                        continue
                    if kind == "snowbank":
                        # Reject whole-floor spanning boxes and low-snow wet asphalt lanes
                        if bbox[2] > 0.86 and bbox[1] >= 0.40 and bbox[3] > 0.42:
                            continue
                        hsv_b = hsv_full[by1:by2, bx1:bx2]
                        snow_wh = float(((hsv_b[:, :, 1] < 66) & (hsv_b[:, :, 2] > 135)).mean())
                        sb_seg = float(seg_maps["snowbank"][by1:by2, bx1:bx2].mean())
                        if snow_wh < 0.40 or sb_seg < 0.28:
                            continue
                    g_purity = bot_gnd_f

                candidates.append({
                    "id": f"gd-{idx}",
                    "kind": kind,
                    "label": clean_lbl,
                    "raw_label": str(raw_lbl),
                    "category": cat,
                    "raw_score": float(sc),
                    "bbox": bbox,
                    "area_pct": round(area_norm * 100.0, 1),
                    "ground_purity": round(g_purity, 3),
                    "source": "grounding_dino",
                })

            # Supplement with strong ground-gated CLIPSeg semantic components
            tophat_norm = cv2.morphologyEx((gray_full * 255).astype(np.uint8), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)).astype(np.float32) / 255.0
            for seg_key, kind, lbl, cat, min_peak, thr_act, vmask in (
                ("pothole_crack", "pothole_crack", "Pothole / crack", "pavement_damage", 0.56, 0.46, surface_ground_mask),
                ("snowbank", "snowbank", "Snowbank accumulation", "obstruction", 0.50, 0.42, curb_ground_mask),
                ("glossy_ice_risk", "glossy_patch", "Glossy / ice-risk patch", "surface_hazard", 0.57, 0.46, surface_ground_mask),
            ):
                if hazard_model_on and kind in TRAINED_HAZARD_KINDS:
                    continue
                work = cv2.GaussianBlur(seg_maps[seg_key].astype(np.float32), (7, 7), 1.2) * vmask.astype(np.float32)
                if float(work.max()) < min_peak:
                    continue
                binary = (work >= thr_act).astype(np.uint8)
                cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                best_c = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(best_c) < H * W * 0.015:
                    continue
                rx, ry, rw, rh = cv2.boundingRect(best_c)
                bbox = _clamp_box(rx / W, ry / H, (rx + rw) / W, (ry + rh) / H)
                # a "glossy patch" covering most of the frame is wet pavement, not a hazard patch
                max_area = 0.40 if kind == "glossy_patch" else 0.78
                if bbox[2] * bbox[3] > max_area:
                    continue
                if kind == "snowbank" and bbox[2] > 0.86 and bbox[1] >= 0.40 and bbox[3] > 0.42:
                    continue
                if kind == "pothole_crack":
                    box_gray = gray_full[ry:ry + rh, rx:rx + rw]
                    if float(np.percentile(box_gray, 10)) >= 0.22:
                        continue
                if kind == "glossy_patch":
                    th_p92 = float(np.percentile(tophat_norm[ry:ry + rh, rx:rx + rw], 92))
                    if th_p92 < 0.09:
                        continue
                if any(_box_inter_metrics(bbox, c["bbox"])[0] >= 0.40 and c["category"] == cat for c in candidates):
                    continue
                sky_f = float(sky_mask[ry:ry + rh, rx:rx + rw].mean())
                bldg_f = float((bank_building_mask if kind == "snowbank" else building_mask)[ry:ry + rh, rx:rx + rw].mean())
                gnd_f = float(vmask[ry:ry + rh, rx:rx + rw].mean())
                if sky_f > 0.02 or bldg_f > 0.14 or gnd_f < 0.48:
                    continue
                peak_sc = float(work[ry:ry + rh, rx:rx + rw].mean() * 0.65 + work[ry:ry + rh, rx:rx + rw].max() * 0.35)
                candidates.append({
                    "id": f"seg-{seg_key}",
                    "kind": kind,
                    "label": lbl,
                    "raw_label": f"clipseg:{seg_key}",
                    "category": cat,
                    "raw_score": min(0.86, peak_sc),
                    "bbox": bbox,
                    "area_pct": round(bbox[2] * bbox[3] * 100.0, 1),
                    "ground_purity": round(gnd_f, 3),
                    "source": "clipseg_component",
                })

            # --- Stage D2: Batched CLIP crop negative-class verification ---
            verified_gd: list[dict] = []
            if candidates:
                crop_pils: list[Image.Image] = []
                for c in candidates:
                    x, y, w, h = c["bbox"]
                    px_pad = w * 0.10
                    py_pad = h * 0.10
                    cx1 = max(0, int((x - px_pad) * W))
                    cy1 = max(0, int((y - py_pad) * H))
                    cx2 = min(W, max(cx1 + 8, int((x + w + px_pad) * W)))
                    cy2 = min(H, max(cy1 + 8, int((y + h + py_pad) * H)))
                    crop_pils.append(Image.fromarray(rgb_np[cy1:cy2, cx1:cx2]))

                pv_crops = self._clip_ip(images=crop_pils, return_tensors="pt")["pixel_values"].to(dev)
                ver_out = self._cs_model.clip(
                    pixel_values=pv_crops,
                    input_ids=self._verifier_text_inputs["input_ids"],
                    attention_mask=self._verifier_text_inputs["attention_mask"],
                )
                ver_probs = torch.softmax(ver_out.logits_per_image.detach().float(), dim=-1).cpu().numpy()
                n_pos = len(CROP_POS_PROMPTS)
                pos_idx_by_key = {k: i for i, (k, _) in enumerate(CROP_POS_PROMPTS)}

                pothole_boxes = [c["bbox"] for c in candidates if c["kind"] == "pothole_crack"]

                for c, vp in zip(candidates, ver_probs):
                    pos_vp = vp[:n_pos]
                    neg_vp = vp[n_pos:]
                    neg_sum = float(neg_vp.sum())
                    max_neg = float(neg_vp.max())
                    max_pos = float(pos_vp.max())

                    kind = c["kind"]
                    match_idxs = [pos_idx_by_key[k] for k in KIND_TO_POS_KEYS.get(kind, set()) if k in pos_idx_by_key]
                    pos_match = float(max(pos_vp[i] for i in match_idxs)) if match_idxs else max_pos

                    if neg_sum >= 0.45 or max_neg > max_pos or pos_match < 0.10:
                        continue
                    if kind == "pothole_crack":
                        p_pot = float(pos_vp[pos_idx_by_key["pothole_crack"]])
                        p_gl = float(pos_vp[pos_idx_by_key["glossy_patch"]])
                        if p_pot <= p_gl * 1.15:
                            continue
                    if kind == "fallen_branch" and pothole_boxes:
                        if any(_box_inter_metrics(c["bbox"], pb)[0] >= 0.20 for pb in pothole_boxes):
                            p_pot = float(pos_vp[pos_idx_by_key["pothole_crack"]])
                            p_br = float(pos_vp[pos_idx_by_key["fallen_branch"]])
                            if p_pot >= p_br * 0.85:
                                continue

                    # Emit crosswalk ONLY when genuinely buried under snow/slush
                    clean_lbl = c["label"]
                    cat = c["category"]
                    if kind == "crosswalk":
                        bx1, by1 = max(0, int(c["bbox"][0] * W)), max(0, int(c["bbox"][1] * H))
                        bx2, by2 = min(W, int((c["bbox"][0] + c["bbox"][2]) * W)), min(H, int((c["bbox"][1] + c["bbox"][3]) * H))
                        sn_cov = float((seg_maps["snow"][by1:by2, bx1:bx2] * surface_ground_mask[by1:by2, bx1:bx2]).mean()) if by2 > by1 and bx2 > bx1 else 0.0
                        sl_cov = float((seg_maps["slush"][by1:by2, bx1:bx2] * surface_ground_mask[by1:by2, bx1:bx2]).mean()) if by2 > by1 and bx2 > bx1 else 0.0
                        if (raw_snow_frac < 0.26 and curb_snowbank_frac < 0.28) or max(sn_cov, sl_cov) < 0.30:
                            continue
                        kind = "blocked_crosswalk"
                        clean_lbl = "Blocked crosswalk"
                        cat = "obstruction"

                    cal_conf = min(
                        0.96,
                        0.38 * c["raw_score"] + 0.42 * min(1.0, pos_match * 1.35) + 0.20 * min(1.0, c["ground_purity"] / 0.85),
                    )
                    if cal_conf < 0.34:
                        continue

                    seg_key_for_kind = {
                        "snowbank": "snowbank",
                        "slush_patch": "slush",
                        "puddle_wet": "glossy_ice_risk",
                        "glossy_patch": "glossy_ice_risk",
                        "pothole_crack": "pothole_crack",
                    }.get(kind)
                    pmap = seg_maps.get(seg_key_for_kind) if seg_key_for_kind else None
                    vmask = curb_ground_mask if kind == "snowbank" else surface_ground_mask
                    poly = _box_mask_polygon(c["bbox"], pmap, vmask if seg_key_for_kind else None, (H, W))

                    verified_gd.append({
                        "id": c["id"],
                        "kind": kind,
                        "label": clean_lbl,
                        "raw_label": c["raw_label"],
                        "category": cat,
                        "confidence": round(float(cal_conf), 3),
                        "bbox": c["bbox"],
                        "area_pct": c["area_pct"],
                        "mask_polygon": poly,
                        "verifier_score": round(float(pos_match), 3),
                        "verifier_neg_sum": round(neg_sum, 3),
                    })

            sync()
            cls_ms = (time.perf_counter() - t_cls0) * 1000.0

        # --- Stage E: Ground-locked OpenCV metrics & smooth contour polygons ---
        t_cv0 = time.perf_counter()
        cv_info = _cv_metrics(bgr, gloss_map=seg_maps.get("glossy_ice_risk"), surface_ground_mask=surface_ground_mask)

        surface_masks: list[dict] = []
        seg_coverage: dict[str, float] = {}
        for cls_key, lbl, _, thr in SEG_PROMPTS:
            vm = curb_ground_mask if cls_key == "snowbank" else surface_ground_mask
            polys, area_frac = _smooth_mask_polygons(seg_maps[cls_key], thr, valid_mask=vm, max_polys=3, min_area_frac=0.012)
            seg_coverage[cls_key] = round(area_frac * 100.0, 1)
            if cls_key == "glossy_ice_risk" and area_frac > 0.45:
                continue  # whole-path "glossy" = generic wet pavement; reported via surface_pred, not as a hazard mask
            if polys and cls_key != "dry":
                masked_act = seg_maps[cls_key] * vm.astype(np.float32)
                mean_act = float(masked_act[masked_act >= thr].mean()) if (masked_act >= thr).any() else float(masked_act.max())
                surface_masks.append({
                    "cls": cls_key,
                    "label": lbl,
                    "confidence": round(mean_act, 3),
                    "area_pct": round(area_frac * 100.0, 1),
                    "polygons": polys,
                })

        # slush is partly snow: the trained segmenter separates it, so count it at reduced weight
        snow_seg = np.maximum(np.maximum(seg_maps["snow"], seg_maps["snowbank"]), 0.6 * seg_maps["slush"])
        snow_seg_frac = float((snow_seg[surface_ground_mask] >= 0.30).mean()) if surface_ground_mask.any() else 0.0
        eff_snow_frac = max(snow_seg_frac, 0.72 * curb_snowbank_frac)
        snow_coverage_pct = round(min(100.0, (0.65 * eff_snow_frac + 0.35 * cv_info["snow_hsv_frac"]) * 100.0), 1)

        surf_keys = [k for k, _ in SURFACE_CLIP_PROMPTS]
        probs_map = {surf_keys[i]: float(surf_probs_raw[i]) for i in range(len(surf_keys))}
        if snow_coverage_pct >= 32.0:
            probs_map["snow"] += 0.28 * min(1.0, snow_coverage_pct / 75.0)
        if cv_info["rgb_specular_score"] >= 0.42 and snow_coverage_pct < 55.0:
            probs_map["glossy_ice_risk"] += 0.20 * cv_info["rgb_specular_score"]
        total_p = sum(probs_map.values()) or 1.0
        probs_map = {k: round(v / total_p, 4) for k, v in probs_map.items()}
        top_surf = max(probs_map, key=lambda k: probs_map[k])
        entropy = -sum(p * math.log(max(1e-7, p)) for p in probs_map.values()) / math.log(len(probs_map))

        light_keys = [k for k, _ in LIGHTING_CLIP_PROMPTS]
        l_map = {light_keys[i]: float(light_probs_raw[i]) for i in range(len(light_keys))}
        if cv_info["mean_luma"] < 0.25 or cv_info["dark_frac"] > 0.58:
            l_map["night"] += 0.55
        elif cv_info["mean_luma"] > 0.46 and cv_info["dark_frac"] < 0.25:
            l_map["daylight"] += 0.35
        l_tot = sum(l_map.values()) or 1.0
        l_map = {k: round(v / l_tot, 4) for k, v in l_map.items()}
        lighting = max(l_map, key=lambda k: l_map[k])

        detections = _nms_detections(stage_b_dets + trained_dets + verified_gd, iou_th=0.45, contain_th=0.70)
        ground_polys, _ = _smooth_mask_polygons(surface_ground_mask.astype(np.float32), 0.5, valid_mask=None, max_polys=2, min_area_frac=0.015)

        cv_ms = (time.perf_counter() - t_cv0) * 1000.0
        total_ms = sf_ms + rt_ms + det_ms + seg_ms + cls_ms + cv_ms + trained_ms

        return {
            "image": {"width": int(W), "height": int(H)},
            "models": {
                "ground_segmenter": GROUND_SEG_ID,
                "object_detector": RTDETR_ID,
                "detector": DETECTOR_ID,
                "segmenter": SEGMENTER_ID,
                "classifier": f"{SEGMENTER_ID}::clip",
                "device": dev,
                "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else None,
                "trained": tr.describe() if tr is not None else None,
                "surface_source": surface_source,
            },
            "ground_segmentation": {
                "road_pct": round(float(road_mask.mean() * 100.0), 1),
                "sidewalk_pct": round(float(sidewalk_mask.mean() * 100.0), 1),
                "ground_pct": round(float(surface_ground_mask.mean() * 100.0), 1),
                "sky_pct": round(float(sky_mask.mean() * 100.0), 1),
                "building_pct": round(float(bank_building_mask.mean() * 100.0), 1),
                "vegetation_pct": round(float(veg_mask.mean() * 100.0), 1),
                "vehicle_pct": round(float((veh_seg_mask | veh_box_mask).mean() * 100.0), 1),
                "ground_polygons": ground_polys,
            },
            "lighting": lighting,
            "lighting_probs": l_map,
            "surface_pred": {
                "top_class": top_surf,
                "top_label": SURFACE_LABELS.get(top_surf, top_surf),
                "confidence": probs_map[top_surf],
                "uncertainty": round(float(entropy), 3),
                "class_probs": probs_map,
                "snow_coverage_pct": snow_coverage_pct,
                "seg_coverage_pct": seg_coverage,
                "rgb_specular_score": cv_info["rgb_specular_score"],
                "texture": cv_info["texture"],
                "policy": "RGB vision surfaces specular/icy pavement as Glossy / Ice-risk; it never asserts Black ice from RGB alone.",
            },
            "surface_masks": surface_masks,
            "detections": detections,
            "_eval_masks": {
                "sky": sky_mask,
                "building": bank_building_mask,
                "ground": surface_ground_mask,
                "vehicle": (veh_seg_mask | veh_box_mask),
            },
            "timing_ms": {
                "segformer_ms": round(sf_ms, 1),
                "rtdetr_ms": round(rt_ms, 1),
                "detector_ms": round(det_ms, 1),
                "segmenter_ms": round(seg_ms, 1),
                "classifier_ms": round(cls_ms, 1),
                "opencv_ms": round(cv_ms, 1),
                "trained_ms": round(trained_ms, 1),
                "total_ms": round(total_ms, 1),
                "effective_fps": round(1000.0 / max(1.0, total_ms), 1),
            },
        }

    def analyze(
        self,
        sample_id: str | None = None,
        image_b64: str | None = None,
        force: bool = False,
        label_hint: str | None = None,
        return_eval_masks: bool = False,
    ) -> dict[str, Any]:
        sample_meta = None
        if sample_id:
            manifest = self.load_manifest()
            sample_meta = next((s for s in manifest.get("samples", []) if s["id"] == sample_id), None)
            if not sample_meta:
                raise ValueError(f"unknown sample_id: {sample_id}")
            img_path = SAMPLES_DIR / Path(sample_meta["filename"]).name
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise ValueError(f"could not read sample image: {img_path}")
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        elif image_b64:
            bgr = _decode_image_b64(image_b64)
            sha = hashlib.sha256(bgr.tobytes()).hexdigest()
        else:
            raise ValueError("either sample_id or image_b64 is required")

        self.ensure_loaded()
        key = f"{sha}:{self.model_version}"  # swapping trained weights invalidates cached analyses
        raw_cached = None if force else self._cache.get(key)
        was_cached = raw_cached is not None
        if raw_cached is None:
            raw_cached = self._run_neural_models(bgr)
            self._cache[key] = raw_cached
            self._cache.move_to_end(key)
            while len(self._cache) > 64:
                self._cache.popitem(last=False)

        out = {k: v for k, v in raw_cached.items() if k != "_eval_masks"}
        out["input"] = {
            "sample_id": sample_id,
            "sha256": sha[:16],
            "title": sample_meta["title"] if sample_meta else (label_hint or "Uploaded image"),
            "meta": sample_meta,
            "cached_raw": was_cached,
        }
        if return_eval_masks:
            out["_eval_masks"] = raw_cached.get("_eval_masks")
        return out

    @staticmethod
    def load_manifest() -> dict[str, Any]:
        if not MANIFEST_PATH.is_file():
            return {"schema_version": "4.0", "samples": []}
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


_ENGINE: VisionEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> VisionEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = VisionEngine()
        return _ENGINE
