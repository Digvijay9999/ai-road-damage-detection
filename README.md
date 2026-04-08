# 🛣️ InfraVision — Road & Rail Defect Detector

Detect potholes, cracks, and railway defects in images using **YOLOv8** and a clean
Flask web interface.

---

## 📁 Project Structure

```
road_rail_detector/
├── app.py                    ← Flask backend
├── train.py                  ← YOLOv8 training script
├── requirements.txt
├── model/
│   └── best.pt               ← (generated after training)
├── dataset/
│   ├── road_dataset/
│   │   ├── images/train/
│   │   ├── images/val/
│   │   ├── labels/train/
│   │   └── labels/val/
│   └── railway_dataset/
│       ├── images/train/
│       ├── images/val/
│       ├── labels/train/
│       └── labels/val/
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    ├── js/app.js
    ├── uploads/              ← (auto-created)
    └── results/              ← (auto-created)
```

---

## ▶️ Step-by-Step: Run Locally

### 1. Clone / download the project

```bash
cd road_rail_detector
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `ultralytics` will auto-download `yolov8s.pt` on first run if it isn't present.

---

### 4. (Optional) Train on your own dataset

#### Prepare dataset
Place your images and YOLO-format labels:

```
dataset/
  road_dataset/
    images/train/   ← road images for training
    images/val/     ← road images for validation
    labels/train/   ← .txt label files (YOLO format)
    labels/val/
  railway_dataset/
    images/train/
    images/val/
    labels/train/
    labels/val/
```

**YOLO label format** (one line per object):
```
<class_id> <x_center> <y_center> <width> <height>
```
All values are normalized (0–1). Example:
```
0 0.512 0.631 0.224 0.183
```

#### Edit class names in train.py

Open `train.py` and update:
```python
CLASS_NAMES = [
    "pothole",
    "crack",
    "rail_defect",
    "rail_crack",
    "road_damage",
]
```
Change these to match the classes in your dataset labels.

#### Run training

```bash
python train.py
```

Training takes a few minutes on GPU, longer on CPU. When done:
- Best model saved → `model/best.pt`
- Training metrics saved in `runs/train/road_rail_v1/`

> **Free datasets to try:**
> - Road: https://universe.roboflow.com/search?q=pothole
> - Railway: https://universe.roboflow.com/search?q=railway+defect

---

### 5. Run the Flask app

```bash
python app.py
```

Open your browser and go to:
```
http://localhost:5000
```

---

## 🔁 How It Works

1. **Without training** — app uses `yolov8s.pt` (COCO pretrained). It can detect
   80 general object classes. For road/rail defects, train first.

2. **With training** — app auto-loads `model/best.pt` for domain-specific detections.

3. Upload any road or railway image via drag-and-drop or file picker.

4. Click **Analyse Image** — the backend runs YOLOv8 inference and returns the
   annotated image with bounding boxes + confidence scores.

---

## ⚙️ Configuration

| Variable         | Location   | Default      | Description               |
|------------------|------------|--------------|---------------------------|
| `MODEL_PATH`     | app.py     | model/best.pt| Custom trained model path |
| `FALLBACK_MODEL` | app.py     | yolov8s.pt   | Pretrained fallback       |
| `EPOCHS`         | train.py   | 50           | Training epochs           |
| `BATCH_SIZE`     | train.py   | 16           | Training batch size       |
| `DEVICE`         | train.py   | cpu          | `cpu` or `0` (GPU)        |

---

## 🧪 Tips

- Use **GPU** (`DEVICE = "0"`) for much faster training.
- Lower `EPOCHS` to 20–30 for a quick test run.
- Confidence threshold (0.25) can be changed in `app.py` → `model(upload_path, conf=0.25)`.
- For best results, use at least 100 images per class.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| flask | Web server |
| ultralytics | YOLOv8 model |
| opencv-python-headless | Image processing |
| pillow | Image I/O |
| pyyaml | Dataset config |
| werkzeug | File upload handling |
