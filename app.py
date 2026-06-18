"""
VisionSuite — Flask Server
"""
import os, sys, uuid, threading
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import process_image, process_video

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"]       = "visionsuite-key"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large (max 500 MB)"}), 413

@app.errorhandler(500)
def server_err(e):
    return jsonify({"error": str(e)}), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/process", methods=["POST"])
def api_process():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f   = request.files["file"]
    ext = os.path.splitext(f.filename)[1].lower()

    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    # Optional reference image for person search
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
            result = process_image(frame, ref_image=ref_image)
            result["type"] = "image"
            return jsonify(result)
        else:
            tmp_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4()}{ext}")
            f.save(tmp_path)
            try:
                result = process_video(tmp_path, ref_image=ref_image)
                result["type"] = "video"
                return jsonify(result)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/process-video-async", methods=["POST"])
def api_process_video_async():
    """Start video processing in background, emit progress via socket."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f   = request.files["file"]
    ext = os.path.splitext(f.filename)[1].lower()
    sid = request.form.get("sid", "")

    if ext not in VIDEO_EXTS:
        return jsonify({"error": "Not a video file"}), 400

    # Optional reference image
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
            result = process_video(tmp_path, ref_image=ref_image, progress_cb=progress)
            result["type"] = "video"
            socketio.emit("video_done", result, room=sid)
        except Exception as e:
            import traceback; traceback.print_exc()
            socketio.emit("video_error", {"error": str(e)}, room=sid)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"status": "processing"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="0.0.0.0", port=port, debug=False,
                 allow_unsafe_werkzeug=True)
