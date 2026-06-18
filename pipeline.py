"""
Unified Pipeline
Image:  enhance → detect → (optional match) → annotate → return crops
Video:  sample frames → enhance → detect → deduplicate → (optional match)
"""
import cv2
import numpy as np
import base64
from enhancer import enhance
from detector import PersonDetector, deduplicate_crops
from face_matcher import find_matches

detector = PersonDetector()


def _b64(img: np.ndarray, quality: int = 88) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()


def _annotate_with_match(frame, persons, ref_results=None):
    """Annotate frame. If ref_results given, highlight matches in green."""
    out = frame.copy()
    for i, p in enumerate(persons):
        x1, y1, x2, y2 = p["bbox"]

        # Default: blue. If search mode: green=match, red=no match
        if ref_results is not None:
            sim   = ref_results[i]["similarity"] if i < len(ref_results) else 0
            match = ref_results[i]["match"]      if i < len(ref_results) else False
            color = (34, 197, 94) if match else (80, 80, 80)
            label = f"{'✓ MATCH' if match else 'Person'} {sim:.0%}"
        else:
            color = (56, 130, 255)
            label = f"Person {i+1}  {p['confidence']:.0%}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def process_image(frame: np.ndarray, ref_image: np.ndarray = None) -> dict:
    """Full pipeline on a single image. ref_image triggers person search mode."""
    enhanced, einfo = enhance(frame)
    persons         = detector.detect(enhanced)

    search_mode  = ref_image is not None
    ref_results  = None
    match_count  = 0

    if search_mode and persons:
        ref_results = find_matches(ref_image, persons)
        match_count = sum(1 for r in ref_results if r["match"])
        # Re-order persons to match ref_results order (sorted by similarity)
        persons = ref_results  # ref_results contains all person fields

    annotated = _annotate_with_match(enhanced, persons, ref_results if search_mode else None)

    crops = []
    for i, p in enumerate(persons):
        entry = {
            "id":         i + 1,
            "confidence": float(p["confidence"]),
            "image":      _b64(p["crop"]),
            "bbox":       [int(v) for v in p["bbox"]],
        }
        if search_mode and ref_results:
            entry["similarity"] = float(p.get("similarity", 0))
            entry["match"]      = bool(p.get("match", False))
        crops.append(entry)

    return {
        "annotated":    _b64(annotated),
        "original":     _b64(frame),
        "enhanced":     _b64(enhanced) if einfo["enhanced"] else None,
        "person_count": int(len(persons)),
        "crops":        crops,
        "blur_score":   float(einfo["blur_score"]),
        "was_blurry":   bool(einfo["was_blurry"]),
        "was_enhanced": bool(einfo["enhanced"]),
        "search_mode":  bool(search_mode),
        "match_count":  int(match_count),
    }


def process_video(path: str, ref_image: np.ndarray = None,
                  sample_every: int = 15, progress_cb=None) -> dict:
    cap             = cv2.VideoCapture(path)
    total           = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps             = cap.get(cv2.CAP_PROP_FPS) or 25
    all_persons     = []
    frame_idx       = 0
    processed       = 0
    annotated_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            enhanced, _ = enhance(frame)
            persons     = detector.detect(enhanced)
            ann         = _annotate_with_match(enhanced, persons)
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
        ref_results = find_matches(ref_image, unique)
        match_count = sum(1 for r in ref_results if r["match"])
        unique      = ref_results

    preview = annotated_frames[len(annotated_frames)//2] if annotated_frames else None

    crops = []
    for i, p in enumerate(unique):
        entry = {
            "id":         i + 1,
            "confidence": float(p["confidence"]),
            "image":      _b64(p["crop"]),
            "bbox":       [int(v) for v in p["bbox"]],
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
