"""
train.py  –  Train TWO separate YOLOv8 models
─────────────────────────────────────────────
  Road model    → model/road_model.pt
  Railway model → model/rail_model.pt

✅ Supports Roboflow dataset structure:
    dataset/
      road_dataset/
        train/          ← images + labels together
        valid/          ← images + labels together
        test/
        data.yaml       ← class names auto-read from here

Usage:
    python train.py            # trains both
    python train.py --road     # road model only
    python train.py --rail     # rail model only
"""

import sys
import os
import shutil
import yaml
from pathlib import Path
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════════════
#  SETTINGS  –  change DEVICE to 0 if you have a GPU
# ══════════════════════════════════════════════════════════════════

BASE_MODEL  = "yolov8n.pt"   # auto-downloaded on first run (~22 MB)
EPOCHS      = 50
IMG_SIZE    = 640
BATCH_SIZE  = 8              # reduce to 4 if you get memory errors
DEVICE      = 0          # use 0 for NVIDIA GPU

# ── Paths ──────────────────────────────────────────────────────────
ROAD_DATASET   = Path("dataset/road_dataset")
RAIL_DATASET   = Path("dataset/railway_dataset")
ROAD_MODEL_OUT = "model/road_model.pt"
RAIL_MODEL_OUT = "model/rail_model.pt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def detect_structure(dataset_path: Path) -> str:
    """
    Auto-detect which folder layout the dataset uses.

    Returns:
      "roboflow"  →  train/ valid/ test/ at root  (Roboflow default)
      "images"    →  images/train  labels/train    (classic YOLO layout)
      "unknown"   →  cannot determine
    """
    if (dataset_path / "train").exists():
        return "roboflow"
    if (dataset_path / "images" / "train").exists():
        return "images"
    return "unknown"


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS)


def read_yaml(dataset_path: Path) -> dict:
    """Load the dataset's own data.yaml if present."""
    for name in ["data.yaml", "dataset.yaml"]:
        p = dataset_path / name
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
    return {}


def get_classes(dataset_path: Path, fallback: list) -> list:
    """Read class names from dataset yaml, or use fallback list."""
    cfg = read_yaml(dataset_path)
    names = cfg.get("names", [])
    if isinstance(names, dict):          # Roboflow sometimes uses {0: 'name'}
        names = [names[k] for k in sorted(names)]
    if names:
        print(f"  [AUTO] {len(names)} classes detected: {names}")
        return names
    print(f"  [FALLBACK] Using default class names: {fallback}")
    return fallback


def check_dataset(dataset_path: Path, label: str) -> str | None:
    """
    Validate dataset and return structure type, or None if invalid.
    """
    if not dataset_path.exists():
        print(f"\n  [SKIP] Folder not found: {dataset_path}")
        return None

    structure = detect_structure(dataset_path)

    if structure == "roboflow":
        train_dir = dataset_path / "train"
        val_dir   = dataset_path / "valid"
    elif structure == "images":
        train_dir = dataset_path / "images" / "train"
        val_dir   = dataset_path / "images" / "val"
    else:
        print(f"\n  [SKIP] {label}: unrecognised folder layout in {dataset_path}")
        print(f"         Expected either:")
        print(f"           {dataset_path}/train/   (Roboflow style)")
        print(f"           {dataset_path}/images/train/  (classic YOLO style)")
        return None

    n_train = count_images(train_dir)
    n_val   = count_images(val_dir)

    if n_train == 0:
        print(f"\n  [SKIP] {label}: no images found in {train_dir}")
        return None

    print(f"\n  [OK] {label} — layout: '{structure}'")
    print(f"       Train : {n_train} images  ({train_dir})")
    print(f"       Val   : {n_val} images  ({val_dir})")
    return structure


def build_yaml(dataset_path: Path, structure: str, classes: list, out_path: str) -> str:
    """
    Write a fresh data.yaml that points to the correct train/val folders.
    Returns the path to the written yaml.
    """
    abs_path = dataset_path.resolve()

    if structure == "roboflow":
        train_rel = "train/images"
        val_rel   = "valid/images"

        # Roboflow puts images inside train/images — check if that exists,
        # otherwise images are directly in train/
        if not (abs_path / "train" / "images").exists():
            train_rel = "train"
            val_rel   = "valid"

    else:  # "images" layout
        train_rel = "images/train"
        val_rel   = "images/val"

    config = {
        "path":  str(abs_path),
        "train": train_rel,
        "val":   val_rel,
        "nc":    len(classes),
        "names": classes,
    }

    os.makedirs(Path(out_path).parent, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"       YAML  : {out_path}")
    print(f"       train → {train_rel}")
    print(f"       val   → {val_rel}")
    print(f"       nc={len(classes)}  names={classes}")
    return out_path


def train_model(data_yaml: str, run_name: str, model_out: str) -> bool:
    """Run YOLOv8 training. Returns True on success."""
    print(f"\n  {'═'*54}")
    print(f"  Starting: {run_name}")
    print(f"  Epochs={EPOCHS}  Batch={BATCH_SIZE}  Device={DEVICE}")
    print(f"  {'═'*54}\n")

    # Auto-increment run name to avoid conflicts
    run_final = run_name
    counter = 1
    while (Path("runs/train") / run_final).exists():
        run_final = f"{run_name}_r{counter}"
        counter  += 1

    model = YOLO(BASE_MODEL)
    model.train(
        data       = data_yaml,
        epochs     = EPOCHS,
        imgsz      = IMG_SIZE,
        batch      = BATCH_SIZE,
        device     = DEVICE,
        project    = "runs/train",
        name       = run_final,
        pretrained = True,
        verbose    = True,
        exist_ok   = False,
    )

    best = Path("runs/train") / run_final / "weights" / "best.pt"
    if best.exists():
        os.makedirs("model", exist_ok=True)
        shutil.copy2(best, model_out)
        print(f"\n  ✅  Model saved → {model_out}")
        return True

    print(f"\n  [WARN] best.pt not found in runs/train/{run_final}/weights/")
    return False


# ══════════════════════════════════════════════════════════════════
#  TRAIN ROAD
# ══════════════════════════════════════════════════════════════════

ROAD_CLASSES_FALLBACK = ["Longitudinal", "Lateral", "Alligator", "Pothole"]

def train_road() -> bool:
    print("\n" + "─"*58)
    print("  ROAD DAMAGE MODEL")
    print("─"*58)

    structure = check_dataset(ROAD_DATASET, "Road")
    if not structure:
        return False

    classes  = get_classes(ROAD_DATASET, ROAD_CLASSES_FALLBACK)
    yaml_out = build_yaml(ROAD_DATASET, structure, classes, "dataset/road_data.yaml")
    return train_model(yaml_out, "road_v1", ROAD_MODEL_OUT)


# ══════════════════════════════════════════════════════════════════
#  TRAIN RAILWAY
# ══════════════════════════════════════════════════════════════════

RAIL_CLASSES_FALLBACK = ["rail_defect", "rail_crack", "joint_defect", "surface_defect"]

def train_rail() -> bool:
    print("\n" + "─"*58)
    print("  RAILWAY DEFECT MODEL")
    print("─"*58)

    structure = check_dataset(RAIL_DATASET, "Railway")
    if not structure:
        return False

    classes  = get_classes(RAIL_DATASET, RAIL_CLASSES_FALLBACK)
    yaml_out = build_yaml(RAIL_DATASET, structure, classes, "dataset/rail_data.yaml")
    return train_model(yaml_out, "rail_v1", RAIL_MODEL_OUT)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = sys.argv[1:]

    print("\n" + "█"*58)
    print("  InfraVision — YOLOv8 Training Script")
    print("█"*58)

    if "--road" in args:
        train_road()

    elif "--rail" in args:
        train_rail()

    else:
        road_ok = train_road()
        rail_ok = train_rail()

        print("\n" + "█"*58)
        print("  TRAINING SUMMARY")
        print("─"*58)
        print(f"  Road model  → {'✅  ' + ROAD_MODEL_OUT if road_ok else '❌  skipped / failed'}")
        print(f"  Rail model  → {'✅  ' + RAIL_MODEL_OUT if rail_ok else '❌  skipped / failed'}")
        print("█"*58 + "\n")


