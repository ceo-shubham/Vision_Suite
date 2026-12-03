"""
VisionSuite by ZENSTRO (zenstro.in) — Flask Server
Smart Photo-Finder & Crowd Headcount AI
"""
import io
import os
import sys
import uuid
import zipfile
import threading
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_socketio import SocketIO

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import process_image, process_video
from session_store import session_manager, IMAGE_EXTS as SESSION_IMAGE_EXTS
from face_matcher import DEFAULT_FACE_THRESHOLD

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"]         = "visionsuite-zenstro-key"
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB (supports large ZIP event archives)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

IMAGE_EXTS = SESSION_IMAGE_EXTS
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Upload too large (max 1 GB per request)"}), 413


@app.errorhandler(500)
def server_err(e):
    return jsonify({"error": str(e)}), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/privacy")
def privacy():
    return render_template("privacy.html")


@app.route("/terms")
def terms():
    return render_template("terms.html")


@app.route("/robots.txt")
def robots_txt():
    base = request.url_root.rstrip("/")
    body = (
        "User-agent: *\n"
        "Allow: /\n"
        "Allow: /privacy\n"
        "Allow: /terms\n"
        "Disallow: /api/\n\n"
        "User-agent: Googlebot\n"
        "Allow: /\n\n"
        "User-agent: Bingbot\n"
        "Allow: /\n\n"
        "User-agent: OAI-SearchBot\n"
        "Allow: /\n\n"
        "User-agent: ChatGPT-User\n"
        "Allow: /\n\n"
        "User-agent: PerplexityBot\n"
        "Allow: /\n\n"
        "User-agent: Google-Extended\n"
        "Allow: /\n\n"
        f"Sitemap: {base}/sitemap.xml\n"
    )
    return Response(body, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    base = request.url_root.rstrip("/")
    pages = [
        (f"{base}/", "weekly", "1.0"),
        (f"{base}/privacy", "monthly", "0.4"),
        (f"{base}/terms", "monthly", "0.4"),
    ]
    urls = "".join(
        f"<url><loc>{loc}</loc><changefreq>{freq}</changefreq><priority>{prio}</priority></url>"
        for loc, freq, prio in pages
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{urls}"
        "</urlset>"
    )
    return Response(xml, mimetype="application/xml")


@app.route("/llms.txt")
def llms_txt():
    txt = (
        "# ZENSTRO PhotoFinder\n\n"
        "> Smart event photo finder and 100+ crowd headcount web application by ZENSTRO (https://zenstro.in).\n\n"
        "## Core Capabilities\n"
        "- Find every photo of a specific person across hundreds or thousands of event images in one click using 128-D facial embeddings.\n"
        "- Count total headcount in dense 100+ person crowd photographs via multi-scale tiled detection fused with face detection.\n"
        "- Accept individual images, entire folders, or ZIP archives and export all matched original photos as a ZIP archive.\n"
        "- Automatic blur detection and sharpening for low-clarity event shots.\n\n"
        "## Pages\n"
        "- Home & Tool: https://zenstro.in/\n"
        "- Privacy Policy: https://zenstro.in/privacy\n"
        "- Terms and Conditions: https://zenstro.in/terms\n\n"
        "## Contact\n"
        "- Website: https://zenstro.in\n"
        "- Email: ceo@zenstro.space\n"
        "- Phone: +91 83958 97002\n"
    )
    return Response(txt, mimetype="text/plain")


@app.route("/api/health")
def api_health():
    return jsonify({
        "status": "online",
        "product": "ZENSTRO PhotoFinder",
        "brand": "ZENSTRO",
        "site": "https://zenstro.in",
    })


def _parse_threshold(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        t = float(val)
        return max(0.15, min(0.85, t))
    except (TypeError, ValueError):
        return None


# ── Single Image / Video Processing ─────────────────────────────────────────

@app.route("/api/process", methods=["POST"])
def api_process():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f         = request.files["file"]
    ext       = os.path.splitext(f.filename or "")[1].lower()
    mode      = request.form.get("mode", "crowd")
    if mode not in ("crowd", "fast"):
        mode = "crowd"
    threshold = _parse_threshold(request.form.get("threshold"))

    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    ref_image = None
    if "ref" in request.files and request.files["ref"].filename:
        ref_buf   = np.frombuffer(request.files["ref"].read(), np.uint8)
        ref_image = cv2.imdecode(ref_buf, cv2.IMREAD_COLOR)

    try:
        if ext in IMAGE_EXTS:
            buf   = np.frombuffer(f.read(), np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({"error": "Could not decode image"}), 400
            result = process_image(frame, ref_image=ref_image, threshold=threshold, mode=mode)
            result["type"] = "image"
            return jsonify(result)
        else:
            tmp_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4()}{ext}")
            f.save(tmp_path)
            try:
                result = process_video(tmp_path, ref_image=ref_image, threshold=threshold)
                result["type"] = "video"
                return jsonify(result)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/process-video-async", methods=["POST"])
def api_process_video_async():
    """Start video processing in background, emit progress via socket."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f         = request.files["file"]
    ext       = os.path.splitext(f.filename or "")[1].lower()
    sid       = request.form.get("sid", "")
    threshold = _parse_threshold(request.form.get("threshold"))

    if ext not in VIDEO_EXTS:
        return jsonify({"error": "Not a video file"}), 400

    ref_image = None
    if "ref" in request.files and request.files["ref"].filename:
        ref_buf   = np.frombuffer(request.files["ref"].read(), np.uint8)
        ref_image = cv2.imdecode(ref_buf, cv2.IMREAD_COLOR)

    tmp_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4()}{ext}")
    f.save(tmp_path)

    def run():
        try:
            def progress(pct):
                socketio.emit("video_progress", {"pct": pct}, room=sid)
            result = process_video(tmp_path, ref_image=ref_image,
                                   progress_cb=progress, threshold=threshold)
            result["type"] = "video"
            socketio.emit("video_done", result, room=sid)
        except Exception as e:
            import traceback
            traceback.print_exc()
            socketio.emit("video_error", {"error": str(e)}, room=sid)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "processing"})


# ── Event Batch Session API (1,000+ Photos & 1-Click Person Finder) ──────────

@app.route("/api/session/create", methods=["POST"])
def api_session_create():
    sess = session_manager.create()
    return jsonify(sess.summary())


@app.route("/api/session/<sid>", methods=["GET"])
def api_session_info(sid):
    sess = session_manager.get(sid)
    if not sess:
        return jsonify({"error": "Session not found or expired"}), 404
    return jsonify({
        **sess.summary(),
        "photos": sess.list_photos(),
        "faces":  sess.list_sample_faces(limit=120),
    })


@app.route("/api/session/<sid>", methods=["DELETE"])
def api_session_delete(sid):
    session_manager.delete(sid)
    return jsonify({"deleted": True})


@app.route("/api/session/<sid>/add", methods=["POST"])
def api_session_add(sid):
    sess = session_manager.get(sid)
    if not sess:
        return jsonify({"error": "Session not found or expired"}), 404

    detect_mode = request.form.get("detect_mode", "fast")
    if detect_mode not in ("fast", "crowd", "faces_only"):
        detect_mode = "fast"

    files = request.files.getlist("files")
    if not files and "file" in request.files:
        files = [request.files["file"]]
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    added = []
    skipped = 0

    for f in files:
        fname = f.filename or "photo.jpg"
        ext = os.path.splitext(fname)[1].lower()
        if ext == ".zip":
            try:
                zbytes = io.BytesIO(f.read())
                with zipfile.ZipFile(zbytes, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        inner_name = info.filename
                        # Skip macOS metadata & hidden files
                        if "__MACOSX" in inner_name or os.path.basename(inner_name).startswith("."):
                            continue
                        inner_ext = os.path.splitext(inner_name)[1].lower()
                        if inner_ext not in IMAGE_EXTS:
                            continue
                        raw = zf.read(info)
                        res = sess.add_photo(os.path.basename(inner_name), raw, detect_mode=detect_mode)
                        if res:
                            added.append(res)
                        else:
                            skipped += 1
            except zipfile.BadZipFile:
                skipped += 1
        elif ext in IMAGE_EXTS:
            raw = f.read()
            res = sess.add_photo(fname, raw, detect_mode=detect_mode)
            if res:
                added.append(res)
            else:
                skipped += 1
        else:
            skipped += 1

    return jsonify({
        "added":   added,
        "skipped": skipped,
        "summary": sess.summary(),
        "faces":   sess.list_sample_faces(limit=120),
    })


@app.route("/api/session/<sid>/search", methods=["POST"])
def api_session_search(sid):
    sess = session_manager.get(sid)
    if not sess:
        return jsonify({"error": "Session not found or expired"}), 404

    threshold = _parse_threshold(
        request.form.get("threshold") or (request.get_json(silent=True) or {}).get("threshold")
    )
    if threshold is None:
        threshold = DEFAULT_FACE_THRESHOLD

    face_id = request.form.get("face_id") or (request.get_json(silent=True) or {}).get("face_id")

    ref_image = None
    if "ref" in request.files and request.files["ref"].filename:
        ref_buf   = np.frombuffer(request.files["ref"].read(), np.uint8)
        ref_image = cv2.imdecode(ref_buf, cv2.IMREAD_COLOR)

    res = sess.search(ref_image=ref_image, face_id=face_id, threshold=threshold)
    if res.get("error"):
        status = 400 if res.get("no_ref_face") else 400
        return jsonify(res), status
    return jsonify(res)


@app.route("/api/session/<sid>/thumb/<photo_id>")
def api_session_thumb(sid, photo_id):
    sess = session_manager.get(sid)
    if not sess:
        return "", 404
    meta = sess.photos.get(photo_id)
    if not meta or not os.path.exists(meta["thumb_path"]):
        return "", 404
    return send_file(meta["thumb_path"], mimetype="image/jpeg")


@app.route("/api/session/<sid>/face/<face_id>")
def api_session_face(sid, face_id):
    sess = session_manager.get(sid)
    if not sess:
        return "", 404
    path = os.path.join(sess.face_dir, f"{face_id}.jpg")
    if not os.path.exists(path):
        return "", 404
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/session/<sid>/photo/<photo_id>")
def api_session_photo(sid, photo_id):
    sess = session_manager.get(sid)
    if not sess:
        return "", 404
    meta = sess.photos.get(photo_id)
    if not meta:
        return "", 404

    if request.args.get("download") == "1":
        return send_file(
            meta["orig_path"],
            as_attachment=True,
            download_name=meta["filename"],
        )

    annotated = request.args.get("annotated", "0") == "1"
    show_all  = request.args.get("all", "0") == "1"
    faces_arg = request.args.get("faces", "")
    hl_faces  = set(f for f in faces_arg.split(",") if f) if faces_arg else None

    jpg = sess.render_photo_jpeg(
        photo_id,
        annotated=annotated,
        highlight_face_ids=hl_faces,
        show_all_boxes=show_all,
    )
    if jpg is None:
        return "", 404
    return Response(jpg, mimetype="image/jpeg")


@app.route("/api/session/<sid>/download-zip", methods=["POST"])
def api_session_download_zip(sid):
    sess = session_manager.get(sid)
    if not sess:
        return jsonify({"error": "Session not found or expired"}), 404

    data = request.get_json(silent=True) or {}
    photo_ids = data.get("photo_ids")
    if not photo_ids:
        photo_ids = list(sess.photo_order)

    zip_buf = sess.build_zip_bytes(photo_ids)
    return send_file(
        zip_buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name="ZENSTRO_Matched_Photos.zip",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="0.0.0.0", port=port, debug=False,
                 allow_unsafe_werkzeug=True)
