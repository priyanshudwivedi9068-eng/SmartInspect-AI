"""Unit and API tests for SmartInspect AI core modules."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from src.detection.assessment import DetectionItem, build_inspection_assessment, describe_region
from src.preprocessing.image_quality import preprocess_for_inspection, validate_image_quality


def _make_png_bytes(width: int = 320, height: int = 320, color: tuple[int, int, int] = (128, 128, 128)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_quality_valid() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(50, 200, size=(300, 300, 3), dtype=np.uint8)
    qr = validate_image_quality(img, file_size_mb=0.5)
    assert qr.valid is True
    assert qr.width == 300 and qr.height == 300
    assert not qr.errors


def test_validate_image_quality_too_small() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    qr = validate_image_quality(img, file_size_mb=0.1, min_width=224, min_height=224)
    assert qr.valid is False
    assert any("below minimum" in e for e in qr.errors)


def test_preprocess_preserves_shape() -> None:
    img = np.full((256, 320, 3), 120, dtype=np.uint8)
    out = preprocess_for_inspection(img, apply_clahe=True)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_describe_region() -> None:
    assert describe_region([10, 10, 50, 50], 300, 300) == "top-left"
    assert describe_region([120, 120, 180, 180], 300, 300) == "center"
    assert describe_region([240, 240, 290, 290], 300, 300) == "bottom-right"


def test_assessment_cleanable_only_vs_crack() -> None:
    smudge = [DetectionItem(4, "surface_smudge", 0.85, [10, 10, 50, 50], 2.0, "top-left")]
    a1 = build_inspection_assessment(smudge)
    assert a1["cleanable_only"] is True
    assert a1["visual_triage_level"] == "clean_and_reinspect"

    crack = [DetectionItem(0, "crack", 0.90, [10, 10, 200, 200], 12.0, "center")]
    a2 = build_inspection_assessment(crack)
    assert a2["cleanable_only"] is False
    assert a2["visual_triage_level"] == "major_visual_damage_proxy"


def test_api_health_and_validation() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["mode"] == "computer_vision_only"

    # Bad file extension
    r_bad = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r_bad.status_code == 400

    # Too-small image fails quality validation
    r_small = client.post("/upload", files={"file": ("tiny.png", _make_png_bytes(64, 64), "image/png")})
    assert r_small.status_code == 422

    # Valid upload succeeds
    r_ok = client.post("/upload", files={"file": ("ok.png", _make_png_bytes(320, 320), "image/png")})
    assert r_ok.status_code == 200
    assert r_ok.json()["quality"]["valid"] is True

    # Unknown inspection ID returns 404
    r_miss = client.get("/inspection/does-not-exist")
    assert r_miss.status_code == 404

    # Real audited dataset stats endpoint returns verified metrics
    r_stats = client.get("/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["prepared_yolo"]["leaked_groups_across_splits"] == 0
