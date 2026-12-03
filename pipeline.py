"""
Unified Vision Pipeline
- Fuses YOLOv8 person detection with YuNet + SFace face detection/embeddings
- Single Image: enhance -> fused detect -> (optional 1-click match) -> annotate -> crops
- Video: sample frames -> enhance -> fused detect -> deduplicate -> (optional match)
"""
import base64
import cv2
import numpy as np
from enhancer import enhance
from detector import PersonDetector, deduplicate_crops, iou
from face_matcher import face_engine, find_matches, DEFAULT_FACE_THRESHOLD

detector = PersonDetector()


def _b64(img: np.ndarray, quality: int = 88) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()


def _box_center(b: list[int]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _contains_point(box: list[int], px: float, py: float) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def _box_area(b: list[int]) -> int:
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def detect_fused(frame: np.ndarray, mode: str = "crowd") -> tuple[list[dict], list[dict]]:
    """
    Fuse YOLO person detections + YuNet face detections + SFace embeddings.
    Returns (persons_list, all_faces_list).
    Every visible head in a 100+ crowd is counted even if body is occluded.
    """
    h, w = frame.shape[:2]
    persons = detector.detect(frame, mode=mode)
    faces   = face_engine.detect_faces(
        frame,
        tiled=(mode == "crowd"),
        score_thresh=0.66 if mode == "crowd" else 0.68,
        with_embeddings=True,
    )

    # Map each face to the best (smallest) enclosing YOLO person box
    used_person_indices = set()
    unmatched_faces     = []

    for face in faces:
        fx, fy = _box_center(face["bbox"])
        candidates = []
        for idx, p in enumerate(persons):
            if idx in used_person_indices:
                continue
            pb = p["bbox"]
            # Face should be inside the person box (slightly generous top margin)
            expanded_pb = [pb[0] - 6, max(0, pb[1] - 12), pb[2] + 6, pb[3]]
            if _contains_point(expanded_pb, fx, fy):
                candidates.append((_box_area(pb), idx))

        if candidates:
            candidates.sort(key=lambda t: t[0])
            best_idx = candidates[0][1]
            used_person_indices.add(best_idx)
            persons[best_idx]["face_bbox"] = face["bbox"]
            persons[best_idx]["embedding"] = face["embedding"]
            persons[best_idx]["face_crop"] = face["crop"]
            persons[best_idx]["has_face"]  = face["embedding"] is not None
        else:
            # Check if this face overlaps heavily with any already-matched person's face
            already_covered = False
            for idx in used_person_indices:
                fb = persons[idx].get("face_bbox")
                if fb and iou(fb, face["bbox"]) > 0.35:
                    already_covered = True
                    break
            if not already_covered:
                unmatched_faces.append(face)

    # Add synthetic head-person entries for visible faces missed by body detector (e.g. back rows in 100+ crowds)
    for face in unmatched_faces:
        if face["confidence"] < 0.72:
            continue
        x1, y1, x2, y2 = face["bbox"]
        fw, fh = x2 - x1, y2 - y1
        # Expand slightly to represent head+shoulders box
        px1 = max(0, x1 - int(fw * 0.35))
        py1 = max(0, y1 - int(fh * 0.25))
        px2 = min(w, x2 + int(fw * 0.35))
        py2 = min(h, y2 + int(fh * 1.15))
        persons.append({
            "bbox":       [px1, py1, px2, py2],
            "face_bbox":  face["bbox"],
            "confidence": face["confidence"],
            "crop":       face["crop"],
            "face_crop":  face["crop"],
            "embedding":  face["embedding"],
            "has_face":   face["embedding"] is not None,
            "source":     "face",
        })

    for p in persons:
        p.setdefault("has_face", False)
        p.setdefault("face_bbox", None)

    return persons, faces


def _annotate_with_match(frame: np.ndarray, persons: list[dict],
                         ref_results: list[dict] | None = None,
                         show_banner: bool = True) -> np.ndarray:
    """Annotate frame with clean crowd-aware boxes and optional search match highlights."""
    out = frame.copy()
    h, w = out.shape[:2]
    dense = len(persons) > 25

    for i, p in enumerate(persons):
        x1, y1, x2, y2 = p["bbox"]

        if ref_results is not None:
            sim   = ref_results[i]["similarity"] if i < len(ref_results) else 0.0
            match = ref_results[i]["match"]      if i < len(ref_results) else False
            if match:
                color     = (34, 197, 94)  # bright green
                thickness = 3
                label     = f"MATCH {sim:.0%}"
            else:
                color     = (95, 95, 110)
                thickness = 1
                label     = None if dense else f"#{i+1}"
        else:
            color     = (246, 130, 59)  # crisp blue in BGR
            thickness = 2
            label     = f"#{i+1}" if dense else f"#{i+1} {p['confidence']:.0%}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        # Also highlight exact face box for matched people
        if ref_results is not None and match and p.get("face_bbox"):
            fx1, fy1, fx2, fy2 = p["face_bbox"]
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (16, 255, 136), 2)

        if label:
            font_scale = 0.42 if dense else 0.50
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ly = max(th + 8, y1)
            cv2.rectangle(out, (x1, ly - th - 6), (x1 + tw + 6, ly), color, -1)
            cv2.putText(out, label, (x1 + 3, ly - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    if show_banner and len(persons) > 0:
        if ref_results is not None:
            m_cnt = sum(1 for r in ref_results if r.get("match"))
            banner = f"HEADCOUNT: {len(persons)}  |  MATCHES: {m_cnt}"
            b_color = (22, 163, 74) if m_cnt > 0 else (30, 41, 59)
        else:
            banner = f"TOTAL HEADCOUNT: {len(persons)}"
            b_color = (30, 58, 138)
        scale = max(0.55, min(0.95, w / 1400.0))
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(out, (12, 12), (28 + tw, 28 + th), b_color, -1)
        cv2.rectangle(out, (12, 12), (28 + tw, 28 + th), (255, 255, 255), 1)
        cv2.putText(out, banner, (20, 20 + th),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def process_image(frame: np.ndarray, ref_image: np.ndarray | None = None,
                  threshold: float | None = None, mode: str = "crowd") -> dict:
    """Full pipeline on a single image. ref_image triggers person search mode."""
    enhanced, einfo = enhance(frame)
    persons, faces  = detect_fused(enhanced, mode=mode)

    search_mode  = ref_image is not None
    ref_results  = None
    match_count  = 0
    match_method = None

    if search_mode and persons:
        ref_results  = find_matches(ref_image, persons, threshold=threshold)
        match_count  = sum(1 for r in ref_results if r["match"])
        persons      = ref_results
        methods      = [r.get("match_method") for r in ref_results if r.get("match_method") in ("face", "appearance")]
        match_method = methods[0] if methods else "face"

    annotated = _annotate_with_match(enhanced, persons, ref_results if search_mode else None)

    crops = []
    for i, p in enumerate(persons):
        preview_crop = p.get("face_crop") if p.get("face_crop") is not None else p["crop"]
        entry = {
            "id":         i + 1,
            "confidence": float(p["confidence"]),
            "image":      _b64(preview_crop, quality=85),
            "bbox":       [int(v) for v in p["bbox"]],
            "has_face":   bool(p.get("has_face", False)),
            "source":     p.get("source", "body"),
        }
        if search_mode and ref_results:
            entry["similarity"]   = float(p.get("similarity", 0))
            entry["match"]        = bool(p.get("match", False))
            entry["match_method"] = p.get("match_method", "face")
        crops.append(entry)

    return {
        "annotated":    _b64(annotated),
        "original":     _b64(frame),
        "enhanced":     _b64(enhanced) if einfo["enhanced"] else None,
        "person_count": int(len(persons)),
        "face_count":   int(len(faces)),
        "crops":        crops,
        "blur_score":   float(einfo["blur_score"]),
        "was_blurry":   bool(einfo["was_blurry"]),
        "was_enhanced": bool(einfo["enhanced"]),
        "search_mode":  bool(search_mode),
        "match_count":  int(match_count),
        "match_method": match_method,
    }


def process_video(path: str, ref_image: np.ndarray | None = None,
                  sample_every: int = 15, progress_cb=None,
                  threshold: float | None = None) -> dict:
    cap              = cv2.VideoCapture(path)
    total            = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps              = cap.get(cv2.CAP_PROP_FPS) or 25
    all_persons      = []
    frame_idx        = 0
    processed        = 0
    annotated_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            enhanced, _ = enhance(frame, fast=True)
            persons, _  = detect_fused(enhanced, mode="fast")
            ann         = _annotate_with_match(enhanced, persons, show_banner=True)
            annotated_frames.append(ann)
            all_persons.extend(persons)

            processed += 1
            if progress_cb:
                progress_cb(int((frame_idx / max(total, 1)) * 100))

        frame_idx += 1

    cap.release()

    unique      = deduplicate_crops(all_persons)
    search_mode = ref_image is not None
    ref_results = None
    match_count = 0

    if search_mode and unique:
        ref_results = find_matches(ref_image, unique, threshold=threshold)
        match_count = sum(1 for r in ref_results if r["match"])
        unique      = ref_results

    preview = annotated_frames[len(annotated_frames) // 2] if annotated_frames else None

    crops = []
    for i, p in enumerate(unique):
        preview_crop = p.get("face_crop") if p.get("face_crop") is not None else p["crop"]
        entry = {
            "id":         i + 1,
            "confidence": float(p["confidence"]),
            "image":      _b64(preview_crop, quality=85),
            "bbox":       [int(v) for v in p["bbox"]],
            "has_face":   bool(p.get("has_face", False)),
        }
        if search_mode:
            entry["similarity"] = float(p.get("similarity", 0))
            entry["match"]      = bool(p.get("match", False))
        crops.append(entry)

    return {
        "annotated":      _b64(preview) if preview is not None else None,
        "person_count":   int(len(unique)),
        "crops":          crops,
        "frames_sampled": int(processed),
        "total_frames":   int(total),
        "duration_sec":   float(round(total / fps, 1)),
        "search_mode":    bool(search_mode),
        "match_count":    int(match_count),
    }
