from flask import Flask, request, jsonify, send_from_directory, current_app, abort
import os
from flask_cors import CORS
from werkzeug.utils import secure_filename
from pathlib import Path
import logging

# Try to import predictors (optional); if unavailable, endpoints will return informative errors.
try:
    from predictors.emotion_predictor import (
        predict_audio_emotion,
        predict_video_emotion,
        predict_text_emotion,
    )
except Exception:
    predict_audio_emotion = None
    predict_video_emotion = None
    predict_text_emotion = None

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Config via environment variables with sensible defaults
UPLOAD_BASE_DIR = os.environ.get("UPLOAD_BASE_DIR", BASE_DIR)
AUDIO_UPLOAD_DIR = os.path.join(os.environ.get("AUDIO_UPLOAD_DIR", UPLOAD_BASE_DIR), "audio_uploads")
IMAGE_UPLOAD_DIR = os.path.join(os.environ.get("IMAGE_UPLOAD_DIR", UPLOAD_BASE_DIR), "image_uploads")
VIDEO_UPLOAD_DIR = os.path.join(os.environ.get("VIDEO_UPLOAD_DIR", UPLOAD_BASE_DIR), "video_uploads")

os.makedirs(AUDIO_UPLOAD_DIR, exist_ok=True)
os.makedirs(IMAGE_UPLOAD_DIR, exist_ok=True)
os.makedirs(VIDEO_UPLOAD_DIR, exist_ok=True)

DIST_DIR = os.path.join(BASE_DIR, "dist")  # SPA build

app = Flask(__name__, static_folder=DIST_DIR, static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Security settings
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024))  # 50 MB default

ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

logger = logging.getLogger("file_upload_server")
logging.basicConfig(level=logging.INFO)

def _allowed_file(filename: str, allowed_exts: set) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in allowed_exts

def _unique_filepath(directory: str, filename: str) -> str:
    base = Path(filename).stem
    ext = Path(filename).suffix or ""
    candidate = secure_filename(f"{base}{ext}")
    filepath = os.path.join(directory, candidate)
    i = 1
    while os.path.exists(filepath):
        candidate = secure_filename(f"{base}_{i}{ext}")
        filepath = os.path.join(directory, candidate)
        i += 1
    return filepath, candidate

# ---------- UPLOAD API ----------
@app.route("/api/upload/audio", methods=["POST"])
def upload_audio():
    audio = request.files.get("file") or request.files.get("audio")
    if not audio:
        return jsonify({"error": "No audio file uploaded"}), 400
    filename = audio.filename or "audio.wav"
    if not _allowed_file(filename, ALLOWED_AUDIO_EXT):
        return jsonify({"error": f"Unsupported audio file type: {filename}"}), 400

    filepath, candidate = _unique_filepath(AUDIO_UPLOAD_DIR, filename)
    try:
        audio.save(filepath)
        logger.info(f"Saved audio to {filepath}")
        return jsonify({"audio_file_path": candidate}), 200
    except Exception as e:
        logger.exception("Failed to save audio")
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload/image", methods=["POST"])
def upload_image():
    image = request.files.get("file") or request.files.get("image")
    if not image:
        return jsonify({"error": "No image file uploaded"}), 400
    filename = image.filename or "image.jpg"
    if not _allowed_file(filename, ALLOWED_IMAGE_EXT):
        return jsonify({"error": f"Unsupported image file type: {filename}"}), 400

    filepath, candidate = _unique_filepath(IMAGE_UPLOAD_DIR, filename)
    try:
        image.save(filepath)
        logger.info(f"Saved image to {filepath}")
        return jsonify({"image_file_path": candidate}), 200
    except Exception as e:
        logger.exception("Failed to save image")
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload/video", methods=["POST"])
def upload_video():
    video = request.files.get("file") or request.files.get("video")
    if not video:
        return jsonify({"error": "No video file uploaded"}), 400
    filename = video.filename or "video.mp4"
    if not _allowed_file(filename, ALLOWED_VIDEO_EXT):
        return jsonify({"error": f"Unsupported video file type: {filename}"}), 400

    filepath, candidate = _unique_filepath(VIDEO_UPLOAD_DIR, filename)
    try:
        video.save(filepath)
        logger.info(f"Saved video to {filepath}")
        return jsonify({"video_file_path": candidate}), 200
    except Exception as e:
        logger.exception("Failed to save video")
        return jsonify({"error": str(e)}), 500


# ---------- SERVE UPLOADED FILES ----------
@app.route("/audio_uploads/<path:filename>", methods=["GET"])
def serve_audio(filename):
    return send_from_directory(AUDIO_UPLOAD_DIR, filename)

@app.route("/image_uploads/<path:filename>", methods=["GET"])
def serve_image(filename):
    return send_from_directory(IMAGE_UPLOAD_DIR, filename)

@app.route("/video_uploads/<path:filename>", methods=["GET"])
def serve_video(filename):
    return send_from_directory(VIDEO_UPLOAD_DIR, filename)

# small favicon route to prevent browser 404 spam
@app.route("/favicon.ico")
def favicon():
    f1 = os.path.join(DIST_DIR, "favicon.ico")
    f2 = os.path.join(BASE_DIR, "vite.svg")
    if os.path.exists(f1):
        return send_from_directory(DIST_DIR, "favicon.ico")
    if os.path.exists(f2):
        return send_from_directory(BASE_DIR, "vite.svg")
    return "", 204

# helper to accept filename from JSON or form
def _get_filename_from_request():
    json_data = request.get_json(silent=True)
    if isinstance(json_data, dict):
        return json_data.get("file_path") or json_data.get("filename")
    return request.form.get("file_path") or request.values.get("file_path")

# ---------- PREDICTION API ----------
@app.route("/api/emotion/audio", methods=["POST"])
def predict_audio():
    filename = _get_filename_from_request()
    if not filename:
        return jsonify({"error": "Missing 'file_path' field in JSON or form data."}), 400
    filepath = os.path.join(AUDIO_UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Audio file not found: {filename}"}), 400
    if not predict_audio_emotion:
        return jsonify({"error": "Audio predictor not available on server."}), 503
    try:
        emotion = predict_audio_emotion(filepath)
        return jsonify({"emotion": emotion}), 200
    except Exception as e:
        logger.exception("Error in predict_audio")
        return jsonify({"error": str(e)}), 500

@app.route("/api/emotion/webcam", methods=["POST"])
def predict_webcam():
    filename = _get_filename_from_request()
    if not filename:
        return jsonify({"error": "Missing 'file_path' field in JSON or form data."}), 400
    filepath = os.path.join(IMAGE_UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Image file not found: {filename}"}), 400
    if not predict_video_emotion:
        return jsonify({"error": "Image predictor not available on server."}), 503
    try:
        emotion = predict_video_emotion(filepath)
        return jsonify({"emotion": emotion}), 200
    except Exception as e:
        logger.exception("Error in predict_webcam")
        return jsonify({"error": str(e)}), 500

@app.route("/api/emotion/text", methods=["POST"])
def predict_text():
    json_data = request.get_json(silent=True)
    text = None
    if isinstance(json_data, dict):
        text = json_data.get("text")
    if not text:
        text = request.form.get("text") or request.values.get("text")
    if not text:
        return jsonify({"error": "No text provided"}), 400
    if not predict_text_emotion:
        return jsonify({"error": "Text predictor not available on server."}), 503
    try:
        emotion = predict_text_emotion(text)
        return jsonify({"emotion": emotion}), 200
    except Exception as e:
        logger.exception("Error in predict_text")
        return jsonify({"error": str(e)}), 500

# ---------- SPA: Serve frontend (dist) ----------
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    # If path begins with API or uploaded files, let those routes handle it (they exist above)
    if path.startswith("api/") or path.startswith("audio_uploads") or path.startswith("image_uploads") or path.startswith("video_uploads"):
        return jsonify({"error": "Not Found"}), 404

    # Serve static asset if exists in dist
    requested = os.path.join(DIST_DIR, path)
    if path != "" and os.path.exists(requested) and os.path.isfile(requested):
        return send_from_directory(DIST_DIR, path)

    # Serve SPA entry
    index_path = os.path.join(DIST_DIR, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(DIST_DIR, "index.html")
    # dist not present or missing — helpful message
    return (
        "<h1>Frontend not found</h1><p>Run <code>npm run build</code> and place the <code>dist/</code> directory next to this server file.</p>",
        500,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5056))
    # Don't use debug=True in production
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "1") == "1")
