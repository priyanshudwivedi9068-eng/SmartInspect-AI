"""Reproducible local CPU preliminary YOLO11n training script for SmartInspect AI.

NOTE: This trains a lightweight COCO-pretrained YOLO11n baseline on CPU so the
end-to-end detection pipeline, FastAPI backend, UI, evaluation, and OOD benchmark
can be verified locally with REAL trained weights.
For final high-resolution placement metrics (yolo11s @ 960px on all 2,552 train
images for 80 epochs), run notebooks/train_yolo_experiments.ipynb on a Colab/Kaggle T4 GPU.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("smartinspect.train_cpu")

ROOT = Path(__file__).resolve().parents[2]
YOLO_DIR = ROOT / "datasets" / "processed" / "smartinspect_yolo"
SUBSET_DIR = ROOT / "datasets" / "processed" / "smartinspect_yolo_cpu_subset"
MODELS_DIR = ROOT / "models" / "detection"
REPORTS_DIR = ROOT / "reports"


def build_stratified_subset(
    max_train: int = 600,
    max_val: int = 180,
    seed: int = 42,
) -> Path:
    """Create a reproducible stratified subset from the leak-free train/val splits."""
    manifest = pd.read_csv(YOLO_DIR / "split_manifest.csv")
    if SUBSET_DIR.exists():
        shutil.rmtree(SUBSET_DIR)
    for sp in ("train", "val"):
        (SUBSET_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (SUBSET_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for sp, cap in (("train", max_train), ("val", max_val)):
        sub = manifest[manifest["split"] == sp]
        # Stratify by (source, is_negative) so SSGD, MSD, and clean negatives stay balanced
        parts = []
        grouped = list(sub.groupby(["source", "is_negative"]))
        for _key, g in grouped:
            frac = min(1.0, cap / len(sub))
            take = max(1, int(round(len(g) * frac)))
            parts.append(g.sample(min(take, len(g)), random_state=seed))
        picked = pd.concat(parts).drop_duplicates(subset=["uid"])
        if len(picked) > cap:
            picked = picked.sample(cap, random_state=seed)
        for row in picked.itertuples(index=False):
            src_img = YOLO_DIR / "images" / sp / row.filename
            src_lbl = YOLO_DIR / "labels" / sp / (Path(row.filename).stem + ".txt")
            shutil.copy2(src_img, SUBSET_DIR / "images" / sp / row.filename)
            shutil.copy2(src_lbl, SUBSET_DIR / "labels" / sp / src_lbl.name)
        counts[sp] = len(picked)

    orig_yaml = yaml.safe_load((YOLO_DIR / "data.yaml").read_text(encoding="utf-8"))
    subset_yaml = {
        "path": str(SUBSET_DIR.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": str((YOLO_DIR / "images" / "test").resolve()).replace("\\", "/"),
        "nc": orig_yaml["nc"],
        "names": orig_yaml["names"],
    }
    yaml_path = SUBSET_DIR / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(subset_yaml, sort_keys=False), encoding="utf-8")
    logger.info("Built CPU baseline subset: %s (test points to FULL 547-image held-out test set)", counts)
    return yaml_path


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data_yaml = build_stratified_subset(max_train=600, max_val=180, seed=42)
    t0 = time.time()
    logger.info("Starting transfer learning from COCO-pretrained yolo11n.pt on CPU...")
    model = YOLO("yolo11n.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=10,
        imgsz=416,
        batch=16,
        device="cpu",
        workers=4,
        seed=42,
        patience=5,
        project=str(ROOT / "runs"),
        name="local_cpu_yolo11n_416",
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained checkpoint missing: {best_pt}")

    dst_best = MODELS_DIR / "best.pt"
    shutil.copy2(best_pt, dst_best)
    shutil.copy2(best_pt, MODELS_DIR / "local_cpu_yolo11n_416_best.pt")

    meta = {
        "run_name": "local_cpu_yolo11n_416",
        "pretrained_base": "yolo11n.pt (COCO transfer learning — NOT from scratch)",
        "device": "cpu (AMD Ryzen 7 5700U, 8C/16T)",
        "train_subset_images": 600,
        "val_subset_images": 180,
        "imgsz": 416,
        "epochs": 10,
        "batch": 16,
        "elapsed_minutes": elapsed_min,
        "weights_saved": str(dst_best.relative_to(ROOT)),
        "note": (
            "Preliminary local CPU baseline to verify end-to-end training, evaluation, and live UI inference. "
            "Run notebooks/train_yolo_experiments.ipynb on T4 GPU for full 2,552-image @ 960px results."
        ),
    }
    (REPORTS_DIR / "local_cpu_baseline_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Finished local CPU baseline in %.2f min! Copied weights to %s", elapsed_min, dst_best)


if __name__ == "__main__":
    main()
