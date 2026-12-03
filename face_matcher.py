"""
Face Detection & Identity Matching Engine
- Uses OpenCV Zoo YuNet (face_detection_yunet_2023mar.onnx) for multi-scale / tiled face detection
- Uses OpenCV Zoo SFace (face_recognition_sface_2021dec.onnx) for 128-D face identity embeddings
- Falls back gracefully to upper-body HSV+edge appearance similarity if no face is visible
"""
import os
import threading
import urllib.request
import cv2
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
SFACE_NAME = "face_recognition_sface_2021dec.onnx"
YUNET_URL  = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL  = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

DEFAULT_FACE_THRESHOLD       = 0.36   # SFace recommended cosine threshold (~0.363)
DEFAULT_APPEARANCE_THRESHOLD = 0.58

_model_lock = threading.Lock()


def _ensure_model(filename: str, url: str) -> str:
    """Ensure ONNX model exists locally; download atomically if missing."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        return path
    with _model_lock:
        if os.path.exists(path) and os.path.getsize(path) > 10_000:
            return path
        tmp = path + ".tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def _face_iou(a: list[int], b: list[int]) -> float:
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    areaB = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (areaA + areaB - inter)


class FaceEngine:
    """Thread-safe YuNet + SFace wrapper."""

    def __init__(self):
        self._det = None
        self._rec = None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def _load(self) -> bool:
        if self._det is not None and self._rec is not None:
            return True
        with self._init_lock:
            if self._det is not None and self._rec is not None:
                return True
            try:
                yunet_path = _ensure_model(YUNET_NAME, YUNET_URL)
                sface_path = _ensure_model(SFACE_NAME, SFACE_URL)
                self._det = cv2.FaceDetectorYN.create(
                    yunet_path, "", (320, 320), 0.55, 0.3, 5000
                )
                self._rec = cv2.FaceRecognizerSF.create(sface_path, "")
                return True
            except Exception as e:
                print(f"[FaceEngine] Failed to load ONNX face models: {e}")
                self._det = None
                self._rec = None
                return False

    def _run_yunet(self, img: np.ndarray, score_thresh: float = 0.55,
                   max_dim: int = 1280) -> list[dict]:
        """Run YuNet on a single BGR image/tile, returning faces in img coords."""
        if not self._load():
            return []
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return []

        scale = 1.0
        inp = img
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            inp = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        ih, iw = inp.shape[:2]
        with self._infer_lock:
            self._det.setScoreThreshold(score_thresh)
            self._det.setInputSize((iw, ih))
            _, raw_faces = self._det.detect(inp)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        faces = []
        inv = 1.0 / scale
        for row in raw_faces:
            # row: [x, y, w, h, lmk0x..lmk4y (10), score]
            scaled_row = row.copy().astype(np.float32)
            scaled_row[:14] *= inv
            fx, fy, fw, fh = scaled_row[:4]
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w, int(round(fx + fw)))
            y2 = min(h, int(round(fy + fh)))
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue
            faces.append({
                "bbox":       [x1, y1, x2, y2],
                "confidence": float(scaled_row[14]),
                "raw_row":    scaled_row,
            })
        return faces

    def _embed_face(self, img: np.ndarray, raw_row: np.ndarray) -> np.ndarray | None:
        """Align and extract L2-normalized 128-D SFace embedding."""
        if not self._load():
            return None
        try:
            with self._infer_lock:
                aligned = self._rec.alignCrop(img, raw_row)
                feat    = self._rec.feature(aligned)
            vec = feat.flatten().astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec /= norm
            return vec
        except Exception:
            return None

    @staticmethod
    def padded_face_crop(img: np.ndarray, bbox: list[int], pad_ratio: float = 0.35) -> np.ndarray:
        """Return nicely framed head/portrait crop around a face bbox."""
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        px = int(bw * pad_ratio)
        py_top = int(bh * (pad_ratio + 0.15))
        py_bot = int(bh * (pad_ratio + 0.25))
        cx1 = max(0, x1 - px)
        cy1 = max(0, y1 - py_top)
        cx2 = min(w, x2 + px)
        cy2 = min(h, y2 + py_bot)
        return img[cy1:cy2, cx1:cx2].copy()

    def detect_faces(self, img: np.ndarray, tiled: bool = False,
                     score_thresh: float = 0.55,
                     with_embeddings: bool = True) -> list[dict]:
        """
        Detect all faces in img (with optional multi-tile scanning for 100+ crowds).
        Returns list of dicts: {bbox, confidence, embedding, crop}.
        """
        h, w = img.shape[:2]
        raw_detections = self._run_yunet(img, score_thresh=score_thresh, max_dim=1440)

        if tiled and max(h, w) >= 800:
            # 2x2 overlapping tiles
            raw_detections.extend(self._scan_grid(img, 2, 2, 0.18, score_thresh))
            # 3x3 if dense or high-res
            if len(raw_detections) > 10 or max(h, w) >= 1600:
                raw_detections.extend(self._scan_grid(img, 3, 3, 0.12, score_thresh))
            # 4x4 for massive 100+ crowds
            if len(raw_detections) > 45 and max(h, w) >= 1800:
                raw_detections.extend(self._scan_grid(img, 4, 4, 0.10, score_thresh))

        # Face NMS
        raw_detections.sort(key=lambda d: -d["confidence"])
        kept = []
        for d in raw_detections:
            if not any(_face_iou(d["bbox"], k["bbox"]) > 0.38 for k in kept):
                kept.append(d)

        results = []
        for f in kept:
            emb = self._embed_face(img, f["raw_row"]) if with_embeddings else None
            results.append({
                "bbox":       f["bbox"],
                "confidence": round(float(f["confidence"]), 3),
                "embedding":  emb,
                "crop":       self.padded_face_crop(img, f["bbox"]),
            })
        return results

    def _scan_grid(self, img: np.ndarray, rows: int, cols: int,
                   overlap: float, score_thresh: float) -> list[dict]:
        h, w = img.shape[:2]
        th = int(h / rows * (1 + overlap))
        tw = int(w / cols * (1 + overlap))
        found = []
        for r in range(rows):
            for c in range(cols):
                y1 = int(r * h / rows)
                x1 = int(c * w / cols)
                y2 = min(h, y1 + th)
                x2 = min(w, x1 + tw)
                tile = img[y1:y2, x1:x2]
                for det in self._run_yunet(tile, score_thresh=score_thresh, max_dim=1024):
                    bx1, by1, bx2, by2 = det["bbox"]
                    det["bbox"] = [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1]
                    rr = det["raw_row"]
                    rr[0] += x1
                    rr[1] += y1
                    for li in range(4, 14, 2):
                        rr[li]     += x1
                        rr[li + 1] += y1
                    found.append(det)
        return found

    def extract_reference_embedding(self, ref_img: np.ndarray) -> dict:
        """
        Extract primary face embedding from a reference selfie/photo.
        Retries with upscaling + lower threshold if initial pass finds nothing.
        """
        faces = self.detect_faces(ref_img, tiled=False, score_thresh=0.50, with_embeddings=True)
        if not faces:
            h, w = ref_img.shape[:2]
            if max(h, w) < 600:
                up = cv2.resize(ref_img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                faces = self.detect_faces(up, tiled=False, score_thresh=0.35, with_embeddings=True)
            else:
                faces = self.detect_faces(ref_img, tiled=True, score_thresh=0.35, with_embeddings=True)

        valid = [f for f in faces if f["embedding"] is not None]
        if not valid:
            return {"has_face": False, "embedding": None, "face_count": 0}

        # Pick largest face (most likely the target person in a selfie/portrait)
        primary = max(valid, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        return {
            "has_face":   True,
            "embedding":  primary["embedding"],
            "face_bbox":  primary["bbox"],
            "face_count": len(valid),
        }


face_engine = FaceEngine()


# ── Legacy / Fallback Appearance Similarity (when no face is detectable) ────

def _preprocess(img: np.ndarray, size=(128, 256)) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _color_hist(img: np.ndarray) -> np.ndarray:
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [36, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def _edge_hist(img: np.ndarray) -> np.ndarray:
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    hist, _ = np.histogram(edges.flatten(), bins=32, range=(0, 256))
    return hist.astype(float) / (hist.sum() + 1e-6)


def _upper_body_hist(img: np.ndarray) -> np.ndarray:
    h = img.shape[0]
    upper = img[:max(1, int(h * 0.6))]
    return _color_hist(_preprocess(upper, (128, 128)))


def appearance_similarity(ref: np.ndarray, crop: np.ndarray) -> float:
    """Visual appearance fallback score (0.0 - 1.0)."""
    ref_p  = _preprocess(ref)
    crop_p = _preprocess(crop)

    h1 = _color_hist(ref_p)
    h2 = _color_hist(crop_p)
    color_sim = float(cv2.compareHist(
        h1.reshape(-1, 1).astype(np.float32),
        h2.reshape(-1, 1).astype(np.float32),
        cv2.HISTCMP_CORREL,
    ))

    u1 = _upper_body_hist(ref)
    u2 = _upper_body_hist(crop)
    upper_sim = float(cv2.compareHist(
        u1.reshape(-1, 1).astype(np.float32),
        u2.reshape(-1, 1).astype(np.float32),
        cv2.HISTCMP_CORREL,
    ))

    e1 = _edge_hist(ref_p)
    e2 = _edge_hist(crop_p)
    edge_sim = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-6))

    score = 0.35 * color_sim + 0.45 * upper_sim + 0.20 * edge_sim
    return round(max(0.0, min(1.0, score)), 3)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Cosine similarity for L2-normalized embeddings."""
    return float(np.dot(emb_a, emb_b))


def similarity_score(ref: np.ndarray, crop: np.ndarray) -> float:
    """Direct 1-to-1 similarity using FaceEngine if faces detected, else appearance."""
    ref_info = face_engine.extract_reference_embedding(ref)
    if ref_info["has_face"]:
        faces = face_engine.detect_faces(crop, tiled=False, score_thresh=0.40, with_embeddings=True)
        valid = [f for f in faces if f["embedding"] is not None]
        if valid:
            best = max(cosine_similarity(ref_info["embedding"], f["embedding"]) for f in valid)
            return round(max(0.0, min(1.0, best)), 3)
    return appearance_similarity(ref, crop)


def find_matches(ref: np.ndarray | None, crops: list[dict],
                 threshold: float | None = None,
                 ref_embedding: np.ndarray | None = None) -> list[dict]:
    """
    Compare reference face/image against all detected person dicts.
    Each crop dict may already carry 'embedding' (from YuNet+SFace); if not,
    face detection is attempted on c['crop'] when ref has a face.
    Returns crops sorted by similarity descending with 'similarity', 'match', 'match_method'.
    """
    if not crops:
        return []

    if ref_embedding is None and ref is not None:
        ref_info = face_engine.extract_reference_embedding(ref)
        if ref_info["has_face"]:
            ref_embedding = ref_info["embedding"]

    use_face = ref_embedding is not None
    thresh = (
        threshold if threshold is not None
        else (DEFAULT_FACE_THRESHOLD if use_face else DEFAULT_APPEARANCE_THRESHOLD)
    )

    results = []
    for c in crops:
        if use_face:
            emb = c.get("embedding")
            if emb is None and c.get("crop") is not None:
                # Try extracting face from the person crop (with 2x upscale if small)
                p_crop = c["crop"]
                faces = face_engine.detect_faces(p_crop, tiled=False, score_thresh=0.40, with_embeddings=True)
                if not faces and max(p_crop.shape[:2]) < 260:
                    up = cv2.resize(p_crop, (p_crop.shape[1] * 2, p_crop.shape[0] * 2),
                                    interpolation=cv2.INTER_CUBIC)
                    faces = face_engine.detect_faces(up, tiled=False, score_thresh=0.35, with_embeddings=True)
                valid = [f for f in faces if f["embedding"] is not None]
                if valid:
                    emb = max(valid, key=lambda f: f["confidence"])["embedding"]

            if emb is not None:
                score = round(max(0.0, min(1.0, cosine_similarity(ref_embedding, emb))), 3)
                method = "face"
            else:
                # Person detected (e.g. back turned / too tiny) -> no face match
                score = 0.0
                method = "no_face"
        else:
            if ref is not None and c.get("crop") is not None:
                score = appearance_similarity(ref, c["crop"])
            else:
                score = 0.0
            method = "appearance"

        results.append({
            **c,
            "similarity":   score,
            "match":        score >= thresh,
            "match_method": method,
        })

    return sorted(results, key=lambda x: (-int(x["match"]), -x["similarity"]))
