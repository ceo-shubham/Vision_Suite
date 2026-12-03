"""
Person Detection Module
- YOLOv8 person-only detection (thread-safe)
- Adaptive multi-scale tiled detection for 100+ person crowds
- Internal-tile-edge filtering prevents torso/leg split double-counting
- Deduplication across video frames using IoU
"""
import threading
import cv2
import numpy as np
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # COCO class 0 = person


class PersonDetector:
    def __init__(self, model_path: str = "yolov8m.pt", conf: float = 0.28):
        self.model_path = model_path
        self.model      = YOLO(model_path)
        self.conf       = conf
        self._lock      = threading.Lock()

    def detect(self, frame: np.ndarray, mode: str = "crowd") -> list[dict]:
        """
        Detect all persons in a frame.
        mode='crowd': Full-image + adaptive 2x2 / 3x3 / 4x4 tiled scan for 100+ crowds.
        mode='fast':  Full-image + adaptive 2x2 tile if dense (>=10 people).
        Returns list of dicts: {bbox, confidence, crop, source}
        """
        h, w = frame.shape[:2]
        all_boxes = []

        # Pass 1: full image (higher res in crowd mode catches distant people directly)
        full_imgsz = 1024 if mode == "crowd" else 640
        pass1 = self._run(frame, imgsz=full_imgsz)
        all_boxes.extend(pass1)

        if mode == "crowd":
            # Pass 2: 2x2 grid (25% overlap so medium/small people fit inside a tile uncut)
            self._scan_tiles(frame, rows=2, cols=2, overlap=0.25, imgsz=640, out=all_boxes)

            # Pass 3: 3x3 grid when crowd is dense (>= 8 people detected)
            if len(pass1) >= 8 or len(all_boxes) >= 12:
                self._scan_tiles(frame, rows=3, cols=3, overlap=0.22, imgsz=640, out=all_boxes)

            # Pass 4: 4x4 grid for ultra-dense 100+ person crowds
            if len(all_boxes) >= 45 and max(h, w) >= 1200:
                self._scan_tiles(frame, rows=4, cols=4, overlap=0.20, imgsz=640, out=all_boxes)
        else:
            # Fast adaptive mode for event batches
            if len(pass1) >= 10 and max(h, w) >= 1100:
                self._scan_tiles(frame, rows=2, cols=2, overlap=0.25, imgsz=640, out=all_boxes)

        persons = self._nms(all_boxes, iou_thresh=0.45)

        results = []
        for p in persons:
            x1 = max(0, p["bbox"][0])
            y1 = max(0, p["bbox"][1])
            x2 = min(w, p["bbox"][2])
            y2 = min(h, p["bbox"][3])
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue
            results.append({
                "bbox":       [x1, y1, x2, y2],
                "confidence": round(float(p["confidence"]), 3),
                "crop":       frame[y1:y2, x1:x2].copy(),
                "source":     "body",
            })

        return results

    def _scan_tiles(self, frame: np.ndarray, rows: int, cols: int,
                    overlap: float, imgsz: int, out: list[dict]):
        """Run YOLO on overlapping tiles, discarding boxes clipped by internal tile edges."""
        fh, fw = frame.shape[:2]
        margin = 5
        for tile, ox, oy, tw, th in self._make_tiles(frame, rows=rows, cols=cols, overlap=overlap):
            for det in self._run(tile, imgsz=imgsz):
                bx1, by1, bx2, by2 = det["bbox"]
                touches_internal_edge = (
                    (ox > 0 and bx1 <= margin) or
                    (oy > 0 and by1 <= margin) or
                    (ox + tw < fw and bx2 >= tw - margin) or
                    (oy + th < fh and by2 >= th - margin)
                )
                if touches_internal_edge:
                    continue
                det["bbox"] = [bx1 + ox, by1 + oy, bx2 + ox, by2 + oy]
                out.append(det)

    def _run(self, img: np.ndarray, imgsz: int = 640) -> list[dict]:
        """Run YOLO on a single image/tile (thread-safe)."""
        with self._lock:
            res = self.model(
                img,
                conf=self.conf,
                classes=[PERSON_CLASS_ID],
                iou=0.40,
                imgsz=imgsz,
                max_det=300,
                agnostic_nms=True,
                verbose=False,
            )[0]
        out = []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append({
                "bbox":       [x1, y1, x2, y2],
                "confidence": float(box.conf[0]),
            })
        return out

    def _make_tiles(self, frame: np.ndarray, rows: int, cols: int,
                    overlap: float = 0.22) -> list[tuple]:
        """Split frame into overlapping tiles. Returns (tile, ox, oy, tw, th)."""
        h, w  = frame.shape[:2]
        th    = int(h / rows * (1 + overlap))
        tw    = int(w / cols * (1 + overlap))
        tiles = []
        for r in range(rows):
            for c in range(cols):
                y1 = int(r * (h - th) / max(1, rows - 1)) if rows > 1 else 0
                x1 = int(c * (w - tw) / max(1, cols - 1)) if cols > 1 else 0
                y1 = max(0, y1)
                x1 = max(0, x1)
                y2 = min(h, y1 + th)
                x2 = min(w, x1 + tw)
                tiles.append((frame[y1:y2, x1:x2], x1, y1, x2 - x1, y2 - y1))
        return tiles

    def _nms(self, detections: list[dict], iou_thresh: float = 0.45) -> list[dict]:
        """Non-maximum suppression + side-by-side group-box containment filtering."""
        if not detections:
            return []
        dets = sorted(detections, key=lambda x: -x["confidence"])
        kept = []
        for d in dets:
            # Standard IoU OR high overlap of smaller box inside a kept box (sub-part suppression)
            suppressed = False
            for k in kept:
                if iou(d["bbox"], k["bbox"]) > iou_thresh:
                    suppressed = True
                    break
                # If d is mostly inside k (e.g. a torso/leg fragment inside a full person)
                da = _area(d["bbox"])
                ka = _area(k["bbox"])
                if da < ka * 0.75 and _intersection(d["bbox"], k["bbox"]) / max(1, da) > 0.80:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(d)

        # Suppress giant multi-person box only if it encloses >=2 horizontally separated people
        filtered = []
        for i, box_a in enumerate(kept):
            area_a = _area(box_a["bbox"])
            contained = []
            for j, box_b in enumerate(kept):
                if i == j:
                    continue
                area_b = _area(box_b["bbox"])
                if area_b < area_a * 0.50 and _intersection(box_a["bbox"], box_b["bbox"]) / max(1, area_b) > 0.80:
                    contained.append(box_b["bbox"])
            if len(contained) >= 2:
                # Check if contained boxes are genuinely distinct side-by-side people (low IoU with each other)
                x_centers = sorted((b[0] + b[2]) / 2.0 for b in contained)
                spread = x_centers[-1] - x_centers[0]
                if spread > (box_a["bbox"][2] - box_a["bbox"][0]) * 0.25:
                    continue
            filtered.append(box_a)

        return filtered

    def annotate(self, frame: np.ndarray, persons: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        out = frame.copy()
        for i, p in enumerate(persons):
            x1, y1, x2, y2 = p["bbox"]
            color = (56, 130, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"#{i+1} {p['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = max(th + 8, y1)
            cv2.rectangle(out, (x1, ly - th - 8), (x1 + tw + 6, ly), color, -1)
            cv2.putText(out, label, (x1 + 3, ly - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def _area(b: list) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection(a: list, b: list) -> int:
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    return max(0, xB - xA) * max(0, yB - yA)


def iou(a: list, b: list) -> float:
    """Intersection over Union for two boxes."""
    inter = _intersection(a, b)
    if inter == 0:
        return 0.0
    return inter / (_area(a) + _area(b) - inter)


def deduplicate_crops(all_persons: list[dict], iou_thresh: float = 0.4) -> list[dict]:
    """
    Remove near-duplicate person crops across frames.
    Keeps the highest-confidence crop for each unique person region.
    """
    unique = []
    for p in sorted(all_persons, key=lambda x: -x["confidence"]):
        duplicate = any(iou(p["bbox"], u["bbox"]) > iou_thresh for u in unique)
        if not duplicate:
            unique.append(p)
    return unique
