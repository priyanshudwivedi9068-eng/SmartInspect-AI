"""FastAPI backend for SmartInspect AI (pure Computer Vision; no RAG).

Endpoints:
  - GET  /health
  - POST /upload
  - POST /inspect
  - GET  /inspection/{inspection_id}
  - GET  /outputs/{filename}
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.detection.assessment import build_inspection_assessment
from src.detection.detector import SmartInspectDetector
from src.preprocessing.image_quality import (
    decode_image_bytes_exif_safe,
    preprocess_for_inspection,
    validate_image_quality,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("smartinspect.api")

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.getenv("SMARTINSPECT_CONFIG", str(ROOT / "configs" / "config.yaml")))
CONFIG: dict[str, Any] = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}

UPLOADS_DIR = ROOT / CONFIG.get("paths", {}).get("uploads_dir", "data/uploads")
OUTPUTS_DIR = ROOT / CONFIG.get("paths", {}).get("outputs_dir", "data/outputs")
FRONTEND_DIR = ROOT / "frontend"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

QC = CONFIG.get("quality_checks", {})
DET = CONFIG.get("detection", {})
TRIAGE = CONFIG.get("triage", {})
TAX_NAMES = {int(k): str(v) for k, v in CONFIG.get("taxonomy", {}).get("names", {}).items()}

detector = SmartInspectDetector(
    weights_path=os.getenv("SMARTINSPECT_WEIGHTS", str(ROOT / DET.get("weights_path", "models/detection/best.pt"))),
    conf_threshold=float(os.getenv("SMARTINSPECT_CONF_THRESHOLD", DET.get("conf_threshold", 0.25))),
    iou_threshold=float(os.getenv("SMARTINSPECT_IOU_THRESHOLD", DET.get("iou_threshold", 0.45))),
    device=os.getenv("SMARTINSPECT_DEVICE", "cpu"),
    expected_classes=TAX_NAMES or None,
)

# Simple JSON-backed inspection history store (persisted across restarts)
INSPECTIONS_STORE: dict[str, dict[str, Any]] = {}

app = FastAPI(
    title="SmartInspect AI",
    description="Computer Vision-Based Smartphone Damage Detection API (no RAG).",
    version=CONFIG.get("project", {}).get("version", "1.0.0"),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_upload_extension(filename: str | None) -> str:
    allowed = set(QC.get("allowed_extensions", [".jpg", ".jpeg", ".png", ".webp"]))
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'unknown'}'. Allowed: {sorted(allowed)}",
        )
    return ext


def _record_path(inspection_id: str) -> Path:
    return OUTPUTS_DIR / f"{inspection_id}.json"


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "SmartInspect AI",
        "mode": "computer_vision_only",
        "model": detector.model_info,
    }


@app.get("/stats")
def dataset_stats() -> dict[str, Any]:
    """Return real verified dataset preparation & validation summaries."""
    prep_path = ROOT / "research" / "prepared_dataset_stats.json"
    val_path = ROOT / "research" / "validation_metrics.json"
    out: dict[str, Any] = {}
    if prep_path.exists():
        out["prepared_yolo"] = json.loads(prep_path.read_text(encoding="utf-8"))
    if val_path.exists():
        v = json.loads(val_path.read_text(encoding="utf-8"))
        out["validation_highlights"] = {
            "raw_images_audited": v["ssgd"]["total_images"] + v["msd"]["total_images"] + v["datacluster"]["total_images"],
            "ssgd_defect_boxes": v["ssgd"]["total_defect_boxes_excl_ok"],
            "ssgd_fold1_leakage_lb101_pct": v["ssgd"]["official_json_audit"]["lb101"]["fold1_prefix_leakage_pct"],
            "ssgd_fold1_leakage_lb201_pct": v["ssgd"]["official_json_audit"]["lb201"]["fold1_prefix_leakage_pct"],
            "msd_exact_md5_dups": v["duplicates_and_leakage"]["exact_md5_duplicate_groups"],
            "msd_phash_near_dups": v["duplicates_and_leakage"]["phash_pairs_by_dataset"].get("MSD==MSD", 0),
            "datacluster_exif_non_default": v["datacluster"]["exif_non_default_orientation"],
            "datacluster_corrupt_images": v["datacluster"]["issues"].get("corrupt_images", 0),
        }
    return out


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    ext = _validate_upload_extension(file.filename)
    raw = await file.read()
    size_mb = len(raw) / (1024 * 1024)

    try:
        bgr = decode_image_bytes_exif_safe(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc

    qr = validate_image_quality(
        bgr,
        file_size_mb=size_mb,
        min_width=int(QC.get("min_width", 224)),
        min_height=int(QC.get("min_height", 224)),
        max_file_size_mb=float(QC.get("max_file_size_mb", 20.0)),
        blur_laplacian_warn=float(QC.get("blur_laplacian_warn", 60.0)),
        dark_mean_luma_warn=float(QC.get("dark_mean_luma_warn", 30.0)),
        bright_mean_luma_warn=float(QC.get("bright_mean_luma_warn", 235.0)),
        glare_saturation_pct_warn=float(QC.get("glare_saturation_pct_warn", 25.0)),
    )
    if not qr.valid:
        raise HTTPException(status_code=422, detail={"message": "Image failed quality validation.", "quality": qr.to_dict()})

    upload_id = str(uuid.uuid4())
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = UPLOADS_DIR / f"{upload_id}{ext}"
    saved_path.write_bytes(raw)
    return {
        "upload_id": upload_id,
        "filename": file.filename,
        "stored_path": str(saved_path.relative_to(ROOT)),
        "quality": qr.to_dict(),
    }


@app.post("/inspect")
async def inspect_image(
    file: UploadFile = File(...),
    apply_clahe: bool = Query(default=True, description="Apply LAB-space CLAHE preprocessing before inference"),
    imgsz: int = Query(default=960, ge=320, le=1280, description="YOLO inference resolution"),
) -> JSONResponse:
    ext = _validate_upload_extension(file.filename)
    raw = await file.read()
    size_mb = len(raw) / (1024 * 1024)

    try:
        bgr = decode_image_bytes_exif_safe(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc

    qr = validate_image_quality(
        bgr,
        file_size_mb=size_mb,
        min_width=int(QC.get("min_width", 224)),
        min_height=int(QC.get("min_height", 224)),
        max_file_size_mb=float(QC.get("max_file_size_mb", 20.0)),
        blur_laplacian_warn=float(QC.get("blur_laplacian_warn", 60.0)),
        dark_mean_luma_warn=float(QC.get("dark_mean_luma_warn", 30.0)),
        bright_mean_luma_warn=float(QC.get("bright_mean_luma_warn", 235.0)),
        glare_saturation_pct_warn=float(QC.get("glare_saturation_pct_warn", 25.0)),
    )
    if not qr.valid:
        raise HTTPException(status_code=422, detail={"message": "Image failed quality validation.", "quality": qr.to_dict()})

    if not detector.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Trained YOLO weights not found at '{detector.weights_path}'. "
                "Complete Phase 4 GPU training using notebooks/train_yolo_experiments.ipynb "
                "and place best.pt there before running inference."
            ),
        )

    inspection_id = str(uuid.uuid4())
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = UPLOADS_DIR / f"{inspection_id}{ext}"
    raw_path.write_bytes(raw)

    processed = preprocess_for_inspection(bgr, apply_clahe=apply_clahe)
    detections, annotated = detector.predict(processed, imgsz=imgsz)
    assessment = build_inspection_assessment(
        detections,
        high_impact_classes=tuple(TRIAGE.get("high_impact_classes", ["crack", "edge_chip"])),
        cleanable_classes=tuple(TRIAGE.get("cleanable_classes", ["surface_smudge"])),
        minor_area_pct=float(TRIAGE.get("minor_area_pct", 1.0)),
        moderate_area_pct=float(TRIAGE.get("moderate_area_pct", 8.0)),
    )

    ann_filename = f"{inspection_id}_annotated.jpg"
    cv2.imwrite(str(OUTPUTS_DIR / ann_filename), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    record: dict[str, Any] = {
        "inspection_id": inspection_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "preprocessing": {"exif_transposed": True, "clahe_applied": apply_clahe, "imgsz": imgsz},
        "quality": qr.to_dict(),
        "detections": [d.to_dict() for d in detections],
        "assessment": assessment,
        "annotated_image_url": f"/outputs/{ann_filename}",
        "model": detector.model_info,
    }
    INSPECTIONS_STORE[inspection_id] = record
    _record_path(inspection_id).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return JSONResponse(status_code=200, content=record)


@app.get("/inspection/{inspection_id}")
def get_inspection(inspection_id: str) -> dict[str, Any]:
    if inspection_id in INSPECTIONS_STORE:
        return INSPECTIONS_STORE[inspection_id]
    p = _record_path(inspection_id)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        INSPECTIONS_STORE[inspection_id] = data
        return data
    raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")


@app.get("/outputs/{filename}")
def get_output_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(target)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
