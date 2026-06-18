"""
Person Detection Module
- YOLOv8 person-only detection
- Crops each detected person
- Deduplication across video frames using IoU
"""
import cv2
import numpy as np
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # COCO class 0 = person


class PersonDetector:
    def __init__(self, model_path: str = "yolov8m.pt", conf: float = 0.25):
        self.model = YOLO(model_path)
        self.conf  = conf

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect all persons using full image + tiled detection for crowds.
        Returns list of dicts: {bbox, confidence, crop}
        """
        h, w = frame.shape[:2]
        all_boxes = []

        # ── Pass 1: full image ─────────────────────────────────────────────
        all_boxes += self._run(frame, w, h)

        # ── Pass 2: tile the image (2x2 grid) for small/distant persons ───
        tiles = self._make_tiles(frame, rows=2, cols=2, overlap=0.15)
        for tile, ox, oy in tiles:
            for det in self._run(tile, tile.shape[1], tile.shape[0]):
                # Offset bbox back to full image coords
                x1, y1, x2, y2 = det["bbox"]
                det["bbox"] = [x1+ox, y1+oy, x2+ox, y2+oy]
                all_boxes.append(det)

        # ── Pass 3: tile 3x3 for very dense crowds ─────────────────────────
        if len(all_boxes) > 10:  # already crowded, go finer
            tiles3 = self._make_tiles(frame, rows=3, cols=3, overlap=0.1)
            for tile, ox, oy in tiles3:
                for det in self._run(tile, tile.shape[1], tile.shape[0]):
                    x1, y1, x2, y2 = det["bbox"]
                    det["bbox"] = [x1+ox, y1+oy, x2+ox, y2+oy]
                    all_boxes.append(det)

        # ── NMS across all detections ──────────────────────────────────────
        persons = self._nms(all_boxes, iou_thresh=0.4)

        # ── Crop from original frame ───────────────────────────────────────
        results = []
        for p in persons:
            x1, y1, x2, y2 = [max(0, p["bbox"][0]), max(0, p["bbox"][1]),
                               min(w, p["bbox"][2]), min(h, p["bbox"][3])]
            if (x2-x1) < 15 or (y2-y1) < 15:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            results.append({
                "bbox":       [x1, y1, x2, y2],
                "confidence": round(float(p["confidence"]), 3),
                "crop":       crop,
            })

        return results

    def _run(self, img: np.ndarray, w: int, h: int) -> list[dict]:
        """Run YOLO on a single image/tile."""
        res = self.model(
            img,
            conf=self.conf,
            classes=[PERSON_CLASS_ID],
            iou=0.35,          # lower NMS IoU = keep more overlapping people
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
                    overlap: float = 0.1) -> list[tuple]:
        """Split frame into overlapping tiles. Returns (tile, offset_x, offset_y)."""
        h, w  = frame.shape[:2]
        th    = int(h / rows * (1 + overlap))
        tw    = int(w / cols * (1 + overlap))
        tiles = []
        for r in range(rows):
            for c in range(cols):
                y1 = int(r * h / rows)
                x1 = int(c * w / cols)
                y2 = min(h, y1 + th)
                x2 = min(w, x1 + tw)
                tiles.append((frame[y1:y2, x1:x2], x1, y1))
        return tiles

    def _nms(self, detections: list[dict], iou_thresh: float = 0.4) -> list[dict]:
        """Non-maximum suppression across merged detections."""
        if not detections:
            return []
        dets = sorted(detections, key=lambda x: -x["confidence"])
        kept = []
        for d in dets:
            if not any(iou(d["bbox"], k["bbox"]) > iou_thresh for k in kept):
                kept.append(d)
        return kept

    def annotate(self, frame: np.ndarray, persons: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        out = frame.copy()
        for i, p in enumerate(persons):
            x1, y1, x2, y2 = p["bbox"]
            color = (56, 130, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            label = f"Person {i+1}  {p['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def iou(a: list, b: list) -> float:
    """Intersection over Union for two boxes."""
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (areaA + areaB - inter)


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
