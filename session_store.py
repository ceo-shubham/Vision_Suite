"""
Event Session Store & 1-Click Batch Photo Finder
- Indexes hundreds/thousands of event photos (individual files, folders, or ZIP archives)
- Extracts total headcount per photo + 128-D SFace embeddings for every face
- Enables <50ms 1-click search across the entire indexed event album
- Generates annotated previews and 1-click ZIP downloads of matched original photos
"""
import io
import os
import re
import time
import uuid
import shutil
import zipfile
import threading
import cv2
import numpy as np

from enhancer import enhance
from pipeline import detect_fused
from face_matcher import face_engine, DEFAULT_FACE_THRESHOLD

SESSIONS_DIR = os.path.join(os.path.dirname(__file__), "sessions")
os.makedirs(SESSIONS_DIR, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
MAX_SESSIONS = 15
SESSION_TTL_SEC = 4 * 3600


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "photo.jpg")
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return base[:100] or "photo.jpg"


class EventSession:
    def __init__(self, sid: str):
        self.sid        = sid
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.lock       = threading.RLock()

        self.root_dir  = os.path.join(SESSIONS_DIR, sid)
        self.orig_dir  = os.path.join(self.root_dir, "originals")
        self.thumb_dir = os.path.join(self.root_dir, "thumbs")
        self.face_dir  = os.path.join(self.root_dir, "faces")
        os.makedirs(self.orig_dir, exist_ok=True)
        os.makedirs(self.thumb_dir, exist_ok=True)
        os.makedirs(self.face_dir, exist_ok=True)

        self.photos: dict[str, dict] = {}       # photo_id -> metadata
        self.photo_order: list[str]  = []       # insertion order
        self.face_records: list[dict] = []      # parallel to _embeddings
        self._embeddings: list[np.ndarray] = []
        self._emb_matrix: np.ndarray | None = None

    def touch(self):
        self.updated_at = time.time()

    def total_headcount(self) -> int:
        return sum(p["headcount"] for p in self.photos.values())

    def summary(self) -> dict:
        with self.lock:
            return {
                "session_id":      self.sid,
                "total_photos":    len(self.photo_order),
                "total_headcount": self.total_headcount(),
                "total_faces":     len(self.face_records),
            }

    def add_photo(self, filename: str, raw_bytes: bytes,
                  detect_mode: str = "fast") -> dict | None:
        """Decode, index headcount & face embeddings, save original & thumbnail."""
        arr   = np.frombuffer(raw_bytes, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None

        h, w = frame.shape[:2]
        photo_id  = uuid.uuid4().hex[:12]
        safe_name = _safe_filename(filename)
        orig_path = os.path.join(self.orig_dir, f"{photo_id}_{safe_name}")
        with open(orig_path, "wb") as fp:
            fp.write(raw_bytes)

        # Thumbnail (max 480px)
        t_scale = min(1.0, 480.0 / max(h, w))
        thumb = cv2.resize(frame, (max(1, int(w * t_scale)), max(1, int(h * t_scale))),
                           interpolation=cv2.INTER_AREA) if t_scale < 1.0 else frame
        thumb_path = os.path.join(self.thumb_dir, f"{photo_id}.jpg")
        cv2.imwrite(thumb_path, thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])

        # Enhance only if blurry (fast mode)
        enhanced, einfo = enhance(frame, fast=True)

        if detect_mode == "faces_only":
            faces = face_engine.detect_faces(enhanced, tiled=(max(h, w) >= 1400),
                                            score_thresh=0.66, with_embeddings=True)
            persons = [{
                "bbox":       f["bbox"],
                "face_bbox":  f["bbox"],
                "confidence": f["confidence"],
                "crop":       f["crop"],
                "face_crop":  f["crop"],
                "embedding":  f["embedding"],
                "has_face":   f["embedding"] is not None,
                "source":     "face",
            } for f in faces]
        else:
            persons, faces = detect_fused(enhanced, mode=detect_mode)

        face_ids_in_photo = []
        person_boxes      = []

        with self.lock:
            self.touch()
            for p_idx, p in enumerate(persons):
                person_boxes.append({
                    "bbox":       [int(v) for v in p["bbox"]],
                    "confidence": float(p["confidence"]),
                    "source":     p.get("source", "body"),
                })
                emb = p.get("embedding")
                if emb is not None:
                    face_id = uuid.uuid4().hex[:10]
                    fcrop = p.get("face_crop") if p.get("face_crop") is not None else p["crop"]
                    fh, fw = fcrop.shape[:2]
                    f_scale = min(1.0, 128.0 / max(fh, fw, 1))
                    f_thumb = cv2.resize(fcrop, (max(1, int(fw * f_scale)), max(1, int(fh * f_scale))),
                                         interpolation=cv2.INTER_AREA) if f_scale < 1.0 else fcrop
                    cv2.imwrite(os.path.join(self.face_dir, f"{face_id}.jpg"),
                                f_thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

                    fb = p.get("face_bbox") or p["bbox"]
                    self.face_records.append({
                        "face_id":    face_id,
                        "photo_id":   photo_id,
                        "person_idx": p_idx,
                        "bbox":       [int(v) for v in p["bbox"]],
                        "face_bbox":  [int(v) for v in fb],
                        "confidence": float(p["confidence"]),
                    })
                    self._embeddings.append(emb.astype(np.float32))
                    face_ids_in_photo.append(face_id)

            self._emb_matrix = None  # invalidate cache

            meta = {
                "photo_id":     photo_id,
                "filename":     safe_name,
                "orig_path":    orig_path,
                "thumb_path":   thumb_path,
                "width":        int(w),
                "height":       int(h),
                "headcount":    int(len(persons)),
                "face_count":   int(len(face_ids_in_photo)),
                "blur_score":   float(einfo["blur_score"]),
                "was_enhanced": bool(einfo["enhanced"]),
                "face_ids":     face_ids_in_photo,
                "person_boxes": person_boxes,
            }
            self.photos[photo_id] = meta
            self.photo_order.append(photo_id)

        return {
            "photo_id":     photo_id,
            "filename":     safe_name,
            "headcount":    meta["headcount"],
            "face_count":   meta["face_count"],
            "blur_score":   meta["blur_score"],
            "was_enhanced": meta["was_enhanced"],
            "face_ids":     face_ids_in_photo,
        }

    def _get_matrix(self) -> np.ndarray | None:
        if not self._embeddings:
            return None
        if self._emb_matrix is None or self._emb_matrix.shape[0] != len(self._embeddings):
            self._emb_matrix = np.vstack(self._embeddings).astype(np.float32)
        return self._emb_matrix

    def search(self, ref_image: np.ndarray | None = None,
               face_id: str | None = None,
               threshold: float = DEFAULT_FACE_THRESHOLD) -> dict:
        """Search ALL indexed photos in <50ms via vectorized cosine similarity."""
        t0 = time.perf_counter()
        ref_emb = None

        with self.lock:
            self.touch()
            if face_id:
                for idx, rec in enumerate(self.face_records):
                    if rec["face_id"] == face_id:
                        ref_emb = self._embeddings[idx]
                        break
                if ref_emb is None:
                    return {"error": "Selected face not found in session"}
            elif ref_image is not None:
                info = face_engine.extract_reference_embedding(ref_image)
                if not info["has_face"]:
                    return {
                        "error": "No clear face detected in the reference photo. Please upload a clearer selfie or click a face from the event.",
                        "no_ref_face": True,
                    }
                ref_emb = info["embedding"]
            else:
                return {"error": "Provide a reference photo or select a face to search"}

            mat = self._get_matrix()
            if mat is None or len(self.face_records) == 0:
                return {
                    "matched_photos":      [],
                    "matched_photo_count": 0,
                    "total_photos":        len(self.photo_order),
                    "total_headcount":     self.total_headcount(),
                    "total_faces":         0,
                    "threshold":           float(threshold),
                    "search_time_ms":      round((time.perf_counter() - t0) * 1000, 2),
                }

            sims = mat @ ref_emb  # (N,) cosine similarities

            by_photo: dict[str, dict] = {}
            for idx, score_raw in enumerate(sims):
                score = float(score_raw)
                if score < threshold:
                    continue
                rec = self.face_records[idx]
                pid = rec["photo_id"]
                p_meta = self.photos.get(pid)
                if not p_meta:
                    continue
                if pid not in by_photo:
                    by_photo[pid] = {
                        "photo_id":        pid,
                        "filename":        p_meta["filename"],
                        "headcount":       p_meta["headcount"],
                        "face_count":      p_meta["face_count"],
                        "best_similarity": round(score, 3),
                        "match_count":     0,
                        "matched_faces":   [],
                    }
                entry = by_photo[pid]
                entry["match_count"] += 1
                if score > entry["best_similarity"]:
                    entry["best_similarity"] = round(score, 3)
                entry["matched_faces"].append({
                    "face_id":    rec["face_id"],
                    "bbox":       rec["bbox"],
                    "face_bbox":  rec["face_bbox"],
                    "similarity": round(score, 3),
                })

            matched_list = sorted(
                by_photo.values(),
                key=lambda x: (-x["best_similarity"], -x["match_count"])
            )

            return {
                "matched_photos":      matched_list,
                "matched_photo_count": len(matched_list),
                "total_photos":        len(self.photo_order),
                "total_headcount":     self.total_headcount(),
                "total_faces":         len(self.face_records),
                "threshold":           float(threshold),
                "search_time_ms":      round((time.perf_counter() - t0) * 1000, 2),
            }

    def list_photos(self) -> list[dict]:
        with self.lock:
            return [{
                "photo_id":     self.photos[pid]["photo_id"],
                "filename":     self.photos[pid]["filename"],
                "headcount":    self.photos[pid]["headcount"],
                "face_count":   self.photos[pid]["face_count"],
                "blur_score":   self.photos[pid]["blur_score"],
                "was_enhanced": self.photos[pid]["was_enhanced"],
                "face_ids":     self.photos[pid]["face_ids"],
            } for pid in self.photo_order]

    def list_sample_faces(self, limit: int = 120) -> list[dict]:
        """Return unique-ish / top-confidence indexed faces for quick 1-click selection."""
        with self.lock:
            if not self.face_records:
                return []
            # Deduplicate visually similar faces slightly so grid shows diverse people first
            picked = []
            picked_embs = []
            ordered = sorted(
                range(len(self.face_records)),
                key=lambda i: -self.face_records[i]["confidence"]
            )
            for idx in ordered:
                emb = self._embeddings[idx]
                if picked_embs:
                    sims = np.dot(np.vstack(picked_embs), emb)
                    if float(np.max(sims)) > 0.58:
                        continue
                rec = self.face_records[idx]
                picked.append({
                    "face_id":    rec["face_id"],
                    "photo_id":   rec["photo_id"],
                    "confidence": rec["confidence"],
                })
                picked_embs.append(emb)
                if len(picked) >= limit:
                    break
            return picked

    def render_photo_jpeg(self, photo_id: str, annotated: bool = False,
                          highlight_face_ids: set[str] | None = None,
                          show_all_boxes: bool = False,
                          max_dim: int = 1600) -> bytes | None:
        with self.lock:
            meta = self.photos.get(photo_id)
            if not meta or not os.path.exists(meta["orig_path"]):
                return None
            img = cv2.imread(meta["orig_path"], cv2.IMREAD_COLOR)
            if img is None:
                return None

            h, w = img.shape[:2]
            if annotated:
                if show_all_boxes:
                    for i, pb in enumerate(meta["person_boxes"]):
                        x1, y1, x2, y2 = pb["bbox"]
                        cv2.rectangle(img, (x1, y1), (x2, y2), (246, 130, 59), 2)

                if highlight_face_ids:
                    for rec in self.face_records:
                        if rec["photo_id"] == photo_id and rec["face_id"] in highlight_face_ids:
                            bx1, by1, bx2, by2 = rec["bbox"]
                            fx1, fy1, fx2, fy2 = rec["face_bbox"]
                            cv2.rectangle(img, (bx1, by1), (bx2, by2), (34, 197, 94), 3)
                            cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (16, 255, 136), 3)
                            label = "MATCH"
                            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                            ly = max(th + 10, fx1 * 0 + fy1)
                            cv2.rectangle(img, (fx1, ly - th - 10), (fx1 + tw + 10, ly), (22, 163, 74), -1)
                            cv2.putText(img, label, (fx1 + 5, ly - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return buf.tobytes() if ok else None

    def build_zip_bytes(self, photo_ids: list[str]) -> io.BytesIO:
        buf = io.BytesIO()
        used_names = set()
        with self.lock:
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for pid in photo_ids:
                    meta = self.photos.get(pid)
                    if not meta or not os.path.exists(meta["orig_path"]):
                        continue
                    fname = meta["filename"]
                    if fname in used_names:
                        stem, ext = os.path.splitext(fname)
                        fname = f"{stem}_{pid[:4]}{ext}"
                    used_names.add(fname)
                    zf.write(meta["orig_path"], arcname=fname)
        buf.seek(0)
        return buf

    def cleanup(self):
        shutil.rmtree(self.root_dir, ignore_errors=True)


class SessionManager:
    def __init__(self):
        self._sessions: dict[str, EventSession] = {}
        self._lock = threading.RLock()

    def create(self) -> EventSession:
        with self._lock:
            self._evict_locked()
            sid = uuid.uuid4().hex[:12]
            sess = EventSession(sid)
            self._sessions[sid] = sess
            return sess

    def get(self, sid: str) -> EventSession | None:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess:
                sess.touch()
            return sess

    def delete(self, sid: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(sid, None)
            if sess:
                sess.cleanup()
                return True
            return False

    def _evict_locked(self):
        now = time.time()
        expired = [k for k, v in self._sessions.items() if now - v.updated_at > SESSION_TTL_SEC]
        for k in expired:
            s = self._sessions.pop(k, None)
            if s:
                s.cleanup()
        while len(self._sessions) >= MAX_SESSIONS:
            oldest_k = min(self._sessions, key=lambda k: self._sessions[k].updated_at)
            s = self._sessions.pop(oldest_k, None)
            if s:
                s.cleanup()


session_manager = SessionManager()
