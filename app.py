"""
Road Damage & Railway Defect Detector
Flask backend — two separate upload routes
  /predict/road  → uses model/road_model.pt
  /predict/rail  → uses model/rail_model.pt
  Falls back to yolov8s.pt if a custom model is missing.
"""

import os
import uuid
import shutil
import base64
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ── Configuration ─────────────────────────────────────────────────
app.config["UPLOAD_FOLDER"]  = "static/uploads"
app.config["RESULTS_FOLDER"] = "static/results"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

ROAD_MODEL_PATH = "model/road_model.pt"
RAIL_MODEL_PATH = "model/rail_model.pt"
FALLBACK_MODEL  = "yolov8s.pt"
CONF_THRESHOLD  = 0.25

# ── Helpers ───────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model(domain: str):
    """Load the correct YOLOv8 model for the given domain ('road' or 'rail')."""
    from ultralytics import YOLO
    if domain == "road":
        if Path(ROAD_MODEL_PATH).exists():
            print(f"[INFO] Using road model: {ROAD_MODEL_PATH}")
            return YOLO(ROAD_MODEL_PATH), "Road"
    elif domain == "rail":
        if Path(RAIL_MODEL_PATH).exists():
            print(f"[INFO] Using rail model: {RAIL_MODEL_PATH}")
            return YOLO(RAIL_MODEL_PATH), "Rail"
    print(f"[INFO] Custom model not found for '{domain}'. Using fallback: {FALLBACK_MODEL}")
    return YOLO(FALLBACK_MODEL), "General"


def run_inference(file, domain: str) -> dict:
    """Save upload, run model, return JSON-ready result dict."""
    if not allowed_file(file.filename):
        return {"error": "File type not allowed. Use PNG, JPG, JPEG, WEBP, or BMP"}

    os.makedirs(app.config["UPLOAD_FOLDER"],  exist_ok=True)
    os.makedirs(app.config["RESULTS_FOLDER"], exist_ok=True)

    unique_name = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(upload_path)

    model, domain_label = get_model(domain)
    results = model(upload_path, conf=CONF_THRESHOLD)
    result  = results[0]

    result_path = os.path.join(app.config["RESULTS_FOLDER"], f"result_{unique_name}")
    result.save(filename=result_path)

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "label":      model.names[cls_id],
            "confidence": round(float(box.conf[0]) * 100, 1),
            "domain":     domain_label,
        })

    with open(result_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    return {
        "success":      True,
        "result_image": img_b64,
        "detections":   detections,
        "count":        len(detections),
        "domain":       domain_label,
    }


# ── Routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict/road", methods=["POST"])
def predict_road():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "No image provided"}), 400
    try:
        result = run_inference(request.files["image"], "road")
        return jsonify(result), (400 if "error" in result else 200)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/rail", methods=["POST"])
def predict_rail():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "No image provided"}), 400
    try:
        result = run_inference(request.files["image"], "rail")
        return jsonify(result), (400 if "error" in result else 200)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("static/uploads", exist_ok=True)
    os.makedirs("static/results", exist_ok=True)
    os.makedirs("model", exist_ok=True)
    app.run(debug=True, port=5000)

