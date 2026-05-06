"""
Flask web application for crop disease prediction.

Routes:
  GET  /              → upload page
  POST /predict       → returns JSON prediction result
  GET  /health        → liveness check
"""

import os, sys, io, base64, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image
from werkzeug.utils import secure_filename

from inference.predict import KerasPredictor
from config import MODELS_DIR, MODEL_STANDARD

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

ALLOWED_EXT = {"jpg", "jpeg", "png", "webp"}
MAX_CONTENT  = 10 * 1024 * 1024   # 10 MB

predictor: KerasPredictor | None = None


def get_predictor() -> KerasPredictor:
    global predictor
    if predictor is None:
        predictor = KerasPredictor(MODEL_STANDARD)
    return predictor


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _img_to_b64(pil_img: Image.Image, max_size=(300, 300)) -> str:
    pil_img.thumbnail(max_size)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": "Unsupported file type. Upload JPG or PNG."}), 400
    if request.content_length and request.content_length > MAX_CONTENT:
        return jsonify({"error": "File too large (max 10 MB)"}), 413

    try:
        pil_img = Image.open(file.stream).convert("RGB")
        thumbnail_b64 = _img_to_b64(pil_img.copy())

        pred = get_predictor().predict(pil_img)

        # Build top-5 list for UI
        top5 = [
            {"label": cls.split("___")[-1].replace("_", " "), "prob": round(p * 100, 2)}
            for cls, p in pred["top5"]
        ]

        return jsonify({
            "disease":       pred["disease"],
            "crop":          pred["crop"],
            "confidence":    pred["confidence"],
            "is_healthy":    pred["is_healthy"],
            "top5":          top5,
            "recommendation": pred["recommendation"],
            "inference_ms":  pred["inference_ms"],
            "thumbnail":     thumbnail_b64,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
