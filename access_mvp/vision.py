from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from access_mvp.config import ROOM_FACE_CENTER_WEIGHT, ROOM_FACE_MIN_QUALITY, ROOM_FACE_MIN_SIZE, YOLO_DEVICE, YOLO_MODEL_NAME

_LOCAL_YOLO_CONFIG_DIR = Path(__file__).resolve().parent.parent / "data" / "ultralytics"
_LOCAL_YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_LOCAL_YOLO_CONFIG_DIR))

try:
    from ultralytics import YOLO  # type: ignore
except Exception:
    YOLO = None


_FACE_CASCADE = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"))
_EYE_CASCADE = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml"))
_HOG_PERSON = cv2.HOGDescriptor()
_HOG_PERSON.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
_YOLO_MODEL: Any = None
_YOLO_LOAD_ERROR = ""
_YOLO_ACTIVE_BACKEND = "hog"
_YOLO_ACTIVE_DEVICE = "cpu"


def parse_data_url(data_url: str) -> bytes:
    prefix, encoded = data_url.split(",", 1)
    if ";base64" not in prefix:
        raise ValueError("Only base64 data URLs are supported")
    return base64.b64decode(encoded)


def bytes_to_rgb(image_bytes: bytes) -> np.ndarray:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return np.asarray(image)


def data_url_to_rgb(data_url: str) -> np.ndarray:
    return bytes_to_rgb(parse_data_url(data_url))


def validate_fingerprint(fingerprint: list[int]) -> list[int]:
    if not isinstance(fingerprint, list) or not fingerprint:
        raise ValueError("Fingerprint must be a non-empty list of integers")
    normalized: list[int] = []
    for value in fingerprint:
        if not isinstance(value, int):
            raise ValueError("Fingerprint values must be integers")
        normalized.append(max(0, min(255, value)))
    return normalized


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _clahe_gray(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _prepare_face_gray(image: np.ndarray, size: int = 32) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = _clahe_gray(gray)
    gray = cv2.GaussianBlur(gray, (_ensure_odd(3), _ensure_odd(3)), 0)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def _lbp_map(gray: np.ndarray) -> np.ndarray:
    # Basic LBP with 8 neighbors
    rows, cols = gray.shape
    lbp = np.zeros((rows - 2, cols - 2), dtype=np.uint8)
    center = gray[1:-1, 1:-1]
    for bit, (dr, dc) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        neighbor = gray[1 + dr : rows - 1 + dr, 1 + dc : cols - 1 + dc]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    return lbp


def _fingerprint_vector_from_gray(gray: np.ndarray) -> list[int]:
    # Improved spatial LBP histograms + intensity averages
    # We use a 4x4 grid on a 32x32 image (default size will be changed to 32)
    rows, cols = gray.shape
    grid_r, grid_c = 4, 4
    h_r, h_c = rows // grid_r, cols // grid_c
    
    vector = []
    lbp = _lbp_map(gray)
    # LBP map is (rows-2, cols-2)
    
    for r in range(grid_r):
        for c in range(grid_c):
            # Intensity cell
            cell_gray = gray[r*h_r : (r+1)*h_r, c*h_c : (c+1)*h_c]
            vector.append(int(np.mean(cell_gray)))
            
            # LBP histogram cell (adjusting for LBP map offset)
            lr, lc = max(0, r*h_r - 1), max(0, c*h_c - 1)
            hr, hc = min(lbp.shape[0], (r+1)*h_r - 1), min(lbp.shape[1], (c+1)*h_c - 1)
            cell_lbp = lbp[lr:hr, lc:hc]
            
            if cell_lbp.size > 0:
                hist, _ = np.histogram(cell_lbp, bins=16, range=(0, 256)) # 16 bins to keep vector size reasonable
                vector.extend(hist.astype(int).tolist())
            else:
                vector.extend([0] * 16)
                
    return vector


def _normalize_crop(image: np.ndarray, size: int = 32) -> list[int]:
    gray = _prepare_face_gray(image, size=size)
    return _fingerprint_vector_from_gray(gray)


def extract_fingerprint_from_data_url(data_url: str, size: int = 32) -> list[int]:
    image = data_url_to_rgb(data_url)
    height, width = image.shape[:2]
    crop = min(width, height)
    left = (width - crop) // 2
    top = (height - crop) // 2
    return _normalize_crop(image[top : top + crop, left : left + crop], size=size)


def extract_fingerprint_from_image_bytes(image_bytes: bytes, size: int = 32) -> list[int]:
    image = bytes_to_rgb(image_bytes)
    return _normalize_crop(image, size=size)


def compare_fingerprints(reference: list[int], probe: list[int]) -> tuple[float, float]:
    reference_array = np.asarray(reference, dtype=np.float32)
    probe_array = np.asarray(probe, dtype=np.float32)
    
    if reference_array.shape != probe_array.shape:
        # Compatibility with old fingerprints (576 elements)
        if reference_array.size == 576 and probe_array.size != 576:
            # Cannot compare old ref with new probe easily, but let's fallback to mean diff if we must
            # or better: raise error to force re-enrollment
            return 100.0, 0.0
        return float(np.mean(np.abs(reference_array[:min(reference_array.size, probe_array.size)] - 
                                   probe_array[:min(reference_array.size, probe_array.size)]))), 0.0

    # New vector structure: 16 cells, each has 1 intensity + 16 hist bins = 17 * 16 = 272 elements
    if reference_array.size == 272:
        # Reshape to cells for better comparison
        ref_cells = reference_array.reshape(16, 17)
        probe_cells = probe_array.reshape(16, 17)
        
        cell_scores = []
        for i in range(16):
            # Intensity diff (0-255)
            i_diff = abs(ref_cells[i, 0] - probe_cells[i, 0])
            
            # Histogram Chi-Square distance (simplified)
            ref_h = ref_cells[i, 1:]
            probe_h = probe_cells[i, 1:]
            
            # Intersection/Manhattan for histogram
            h_diff = np.sum(np.abs(ref_h - probe_h)) / (np.sum(ref_h) + np.sum(probe_h) + 1e-6)
            
            # Combine: weight intensity and structure
            # Intensity is very sensitive to light, so we weight it less than structure
            cell_scores.append(0.3 * (i_diff / 4.0) + 0.7 * (h_diff * 50.0))
            
        score = float(np.mean(cell_scores))
    elif reference_array.size == 576:
        # Legacy comparison
        ref_img = reference_array.reshape(24, 24)
        probe_img = probe_array.reshape(24, 24)
        ref_intensity, ref_lbp = ref_img[:12], ref_img[12:]
        probe_intensity, probe_lbp = probe_img[:12], probe_img[12:]
        intensity_delta = float(np.mean(np.abs(ref_intensity - probe_intensity)))
        lbp_delta = float(np.mean(np.abs(ref_lbp - probe_lbp)))
        score = (0.65 * intensity_delta) + (0.35 * (lbp_delta / 2.0))
    else:
        score = float(np.mean(np.abs(reference_array - probe_array)))

    # Threshold for new scoring might need adjustment, typically 0-32 range for 'good'
    confidence = max(0.0, min(100.0, round((1.0 - min(score, 48.0) / 48.0) * 100.0, 1)))
    return score, confidence


def decode_qr_from_data_url(data_url: str) -> str:
    image = cv2.cvtColor(data_url_to_rgb(data_url), cv2.COLOR_RGB2BGR)
    detector = cv2.QRCodeDetector()
    decoded_text, _, _ = detector.detectAndDecode(image)
    return decoded_text.strip()


def face_quality(crop: np.ndarray, frame_shape: tuple[int, ...], box: list[int] | None = None) -> dict[str, float]:
    height, width = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 220.0)
    contrast = min(1.0, float(np.std(gray)) / 72.0)
    size_score = min(1.0, min(width, height) / max(float(ROOM_FACE_MIN_SIZE), 1.0))
    center_score = 1.0
    if box is not None:
        frame_h = max(float(frame_shape[0]), 1.0)
        frame_w = max(float(frame_shape[1]), 1.0)
        face_center_x = (float(box[0]) + float(box[2])) / 2.0
        face_center_y = (float(box[1]) + float(box[3])) / 2.0
        frame_center_x = frame_w / 2.0
        frame_center_y = frame_h / 2.0
        distance = np.hypot((face_center_x - frame_center_x) / frame_w, (face_center_y - frame_center_y) / frame_h)
        center_score = max(0.0, 1.0 - min(distance * 1.75, 1.0))
    quality = (0.45 * sharpness) + (0.25 * contrast) + (0.30 * size_score)
    quality = max(0.0, min(1.0, quality + (center_score - 0.5) * ROOM_FACE_CENTER_WEIGHT))
    return {
        "quality": round(quality, 3),
        "sharpness": round(sharpness, 3),
        "contrast": round(contrast, 3),
        "size_score": round(size_score, 3),
        "center_score": round(center_score, 3),
    }


_FACE_CASCADE = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
_FACE_CASCADE_ALT = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"))

def detect_face_candidates_from_rgb(
    image: np.ndarray,
    *,
    min_size: int | None = None,
    roi_boxes: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    min_size = max(20, int(min_size or ROOM_FACE_MIN_SIZE))
    # Search whole frame AND ROIs to be sure
    search_regions = [[0, 0, int(image.shape[1]), int(image.shape[0])]]
    if roi_boxes:
        # Avoid redundant full-frame if ROI is large, but usually better to have both
        search_regions.extend(roi_boxes)
        
    candidates: list[dict[str, Any]] = []
    
    for roi_box in search_regions:
        rx1, ry1, rx2, ry2 = [int(v) for v in roi_box]
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(image.shape[1], rx2), min(image.shape[0], ry2)
        region = image[ry1:ry2, rx1:rx2]
        if region.size == 0: continue
            
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        prepared_variants = [gray, _clahe_gray(gray)]
        
        region_candidates = []
        for prepared in prepared_variants:
            # Standard cascade finds large faces well
            detections = _FACE_CASCADE.detectMultiScale(prepared, scaleFactor=1.05, minNeighbors=4, minSize=(min_size, min_size))
            
            for x_np, y_np, w_np, h_np in detections:
                x, y, w, h = int(x_np), int(y_np), int(w_np), int(h_np)
                
                # Close-up logic: if face is large (>80px), trust it more.
                # If small, require ALT validation to filter out background ghosts.
                is_valid = True
                if w < 80:
                    face_crop = prepared[y:y+h, x:x+w]
                    alt_hits = _FACE_CASCADE_ALT.detectMultiScale(face_crop, scaleFactor=1.05, minNeighbors=1)
                    if len(alt_hits) == 0:
                        is_valid = False
                
                if not is_valid: continue

                pad = max(4, int(min(w, h) * 0.15))
                left, top = max(0, rx1 + x - pad), max(0, ry1 + y - pad)
                right, bottom = min(image.shape[1], rx1 + x + w + pad), min(image.shape[0], ry1 + y + h + pad)
                
                crop = image[top:bottom, left:right]
                if crop.size == 0: continue
                
                metrics = face_quality(crop, image.shape, [left, top, right, bottom])
                region_candidates.append({
                    "box": [int(left), int(top), int(right), int(bottom)],
                    "crop": crop,
                    "quality": float(metrics["quality"]),
                    "confidence": float(metrics["quality"]),
                    "quality_metrics": {k: float(v) for k, v in metrics.items()},
                    "roi_box": [int(v) for v in roi_box] if roi_boxes else None,
                })
        
        if region_candidates:
            candidates.extend(_dedupe_boxes(region_candidates, iou_threshold=0.35))
            
    # Final global deduplication
    ordered = sorted(candidates, key=lambda x: (x["quality"], (x["box"][2]-x["box"][0])*(x["box"][3]-x["box"][1])), reverse=True)
    return _dedupe_boxes(ordered, iou_threshold=0.45)


def extract_face_fingerprint_from_crop(crop: np.ndarray, size: int = 32) -> list[int]:
    return _normalize_crop(crop, size=size)


def extract_best_face_fingerprint_from_rgb(
    image: np.ndarray,
    *,
    size: int = 32,
    min_size: int | None = None,
    roi_boxes: list[list[int]] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    candidates = detect_face_candidates_from_rgb(image, min_size=min_size, roi_boxes=roi_boxes)
    if not candidates:
        raise ValueError("No face detected")
    best = max(candidates, key=lambda item: (float(item["quality"]), int(item["crop"].shape[0]) * int(item["crop"].shape[1])))
    return extract_face_fingerprint_from_crop(best["crop"], size=size), {
        "box": best["box"],
        "quality": best["quality"],
        "quality_metrics": best["quality_metrics"],
        "roi_box": best.get("roi_box"),
    }


def assess_reference_quality_from_rgb(image: np.ndarray) -> dict[str, Any]:
    candidates = detect_face_candidates_from_rgb(image, min_size=ROOM_FACE_MIN_SIZE)
    if not candidates:
        return {"ok": False, "reason": "face_not_detected", "quality": 0.0}
    best = max(candidates, key=lambda item: (float(item["quality"]), int(item["crop"].shape[0]) * int(item["crop"].shape[1])))
    quality = float(best["quality"])
    return {
        "ok": quality >= ROOM_FACE_MIN_QUALITY,
        "reason": "" if quality >= ROOM_FACE_MIN_QUALITY else "low_quality",
        "quality": round(quality, 3),
        "metrics": best["quality_metrics"],
    }


def assess_reference_quality_from_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    return assess_reference_quality_from_rgb(bytes_to_rgb(image_bytes))


def assess_reference_quality_from_data_url(data_url: str) -> dict[str, Any]:
    return assess_reference_quality_from_rgb(data_url_to_rgb(data_url))


def extract_face_candidates_from_data_url(data_url: str) -> list[dict[str, Any]]:
    return detect_face_candidates_from_rgb(data_url_to_rgb(data_url))


def detect_faces_from_data_url(data_url: str) -> list[np.ndarray]:
    image = data_url_to_rgb(data_url)
    return detect_faces_from_rgb(image)


def detect_faces_from_rgb(image: np.ndarray) -> list[np.ndarray]:
    return [item["crop"] for item in detect_face_candidates_from_rgb(image)]


def extract_face_fingerprints_from_data_url(data_url: str) -> list[list[int]]:
    return [extract_face_fingerprint_from_crop(face) for face in detect_faces_from_data_url(data_url)]


def _largest_face(faces: list[np.ndarray]) -> np.ndarray:
    if not faces:
        raise ValueError("No face detected")
    return max(faces, key=lambda face: int(face.shape[0]) * int(face.shape[1]))


def extract_primary_face_fingerprint_from_rgb(image: np.ndarray, size: int = 32) -> list[int]:
    fingerprint, _ = extract_best_face_fingerprint_from_rgb(image, size=size)
    return fingerprint


def extract_primary_face_fingerprint_from_data_url(data_url: str, size: int = 32) -> list[int]:
    return extract_primary_face_fingerprint_from_rgb(data_url_to_rgb(data_url), size=size)


def extract_primary_face_fingerprint_from_image_bytes(image_bytes: bytes, size: int = 32) -> list[int]:
    return extract_primary_face_fingerprint_from_rgb(bytes_to_rgb(image_bytes), size=size)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _dedupe_boxes(boxes: list[dict[str, Any]], iou_threshold: float = 0.55) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    ordered = sorted(boxes, key=lambda item: float(item.get("confidence", item.get("quality", 0.0))), reverse=True)
    for candidate in ordered:
        candidate_box = tuple(candidate["box"])
        if all(_iou(candidate_box, tuple(existing["box"])) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def _load_yolo_model() -> None:
    global _YOLO_MODEL, _YOLO_LOAD_ERROR, _YOLO_ACTIVE_BACKEND, _YOLO_ACTIVE_DEVICE
    if _YOLO_MODEL is not None or _YOLO_LOAD_ERROR:
        return
    if YOLO is None:
        _YOLO_LOAD_ERROR = "ultralytics is not installed"
        _YOLO_ACTIVE_BACKEND = "hog"
        _YOLO_ACTIVE_DEVICE = "cpu"
        return
    model_path = Path(YOLO_MODEL_NAME)
    if model_path.suffix.lower() in {".pt", ".onnx"} and not model_path.exists():
        _YOLO_LOAD_ERROR = f"YOLO weights not found locally: {YOLO_MODEL_NAME}"
        _YOLO_ACTIVE_BACKEND = "hog"
        _YOLO_ACTIVE_DEVICE = "cpu"
        return
    try:
        _YOLO_MODEL = YOLO(YOLO_MODEL_NAME)
        _YOLO_ACTIVE_BACKEND = "yolo"
        _YOLO_ACTIVE_DEVICE = _resolve_yolo_device()
    except Exception as exc:
        _YOLO_MODEL = None
        _YOLO_LOAD_ERROR = str(exc)
        _YOLO_ACTIVE_BACKEND = "hog"
        _YOLO_ACTIVE_DEVICE = "cpu"


def _resolve_yolo_device() -> str:
    if YOLO_DEVICE.lower() not in {"", "auto"}:
        return YOLO_DEVICE
    try:
        import torch  # type: ignore

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def yolo_status() -> dict[str, Any]:
    _load_yolo_model()
    return {
        "backend": _YOLO_ACTIVE_BACKEND,
        "device": _YOLO_ACTIVE_DEVICE,
        "model": YOLO_MODEL_NAME if _YOLO_ACTIVE_BACKEND == "yolo" else "opencv-hog",
        "ready": _YOLO_ACTIVE_BACKEND == "yolo",
        "load_error": _YOLO_LOAD_ERROR,
    }


def detect_people_from_rgb(image: np.ndarray) -> dict[str, Any]:
    _load_yolo_model()
    if _YOLO_MODEL is not None:
        try:
            result = _YOLO_MODEL.predict(image, verbose=False, device=_YOLO_ACTIVE_DEVICE, classes=[0])[0]
            boxes: list[dict[str, Any]] = []
            for box in result.boxes:
                cls = int(box.cls[0].item())
                if cls != 0:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0].item())
                boxes.append({"box": [x1, y1, x2, y2], "confidence": round(conf, 3)})
            return {"backend": "yolo", "device": _YOLO_ACTIVE_DEVICE, "model": YOLO_MODEL_NAME, "boxes": boxes}
        except Exception as exc:
            return _detect_people_with_hog(image, error=str(exc))
    return _detect_people_with_hog(image, error=_YOLO_LOAD_ERROR)


def _detect_people_with_hog(image: np.ndarray, error: str = "") -> dict[str, Any]:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    rects, weights = _HOG_PERSON.detectMultiScale(bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
    boxes = []
    for (x, y, w, h), weight in zip(rects, weights):
        boxes.append({"box": [int(x), int(y), int(x + w), int(y + h)], "confidence": round(float(weight), 3)})
    boxes = _dedupe_boxes(boxes)
    return {"backend": "hog", "device": "cpu", "model": "opencv-hog", "boxes": boxes, "fallback_reason": error}


def detect_people_from_data_url(data_url: str) -> dict[str, Any]:
    image = data_url_to_rgb(data_url)
    return detect_people_from_rgb(image)
