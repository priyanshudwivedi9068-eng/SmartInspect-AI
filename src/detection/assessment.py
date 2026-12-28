"""Structured visual damage assessment (rule-based visual extent proxy).

IMPORTANT: SmartInspect AI does NOT fabricate clinical/ground-truth severity labels.
Because Phase 1 confirmed no properly licensed, rubric-documented severity dataset
exists publicly, this module computes transparent, auditable *visual triage proxies*
strictly from actual YOLO bounding-box detections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DISCLAIMER = (
    "Visual inspection only: results reflect visible exterior surface cues detected from "
    "an RGB photograph. This system cannot verify internal hardware, digitizer touch response, "
    "OLED/LCD electronics, battery health, water damage, or motherboard functionality."
)


@dataclass
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    bbox_area_pct: float
    region: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def describe_region(bbox_xyxy: list[float], img_w: int, img_h: int) -> str:
    """Return a plain-language 3x3 grid location (e.g., 'top-left', 'center')."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = (x1 + x2) / (2.0 * max(1, img_w))
    cy = (y1 + y2) / (2.0 * max(1, img_h))

    horiz = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    vert = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    if vert == "middle" and horiz == "center":
        return "center"
    if vert == "middle":
        return f"middle-{horiz}"
    if horiz == "center":
        return f"{vert}-center"
    return f"{vert}-{horiz}"


def build_inspection_assessment(
    detections: list[DetectionItem],
    high_impact_classes: tuple[str, ...] = ("crack", "edge_chip"),
    cleanable_classes: tuple[str, ...] = ("surface_smudge",),
    minor_area_pct: float = 1.0,
    moderate_area_pct: float = 8.0,
) -> dict[str, Any]:
    """Compute a transparent, rule-based visual inspection triage summary."""
    if not detections:
        return {
            "total_detections": 0,
            "class_counts": {},
            "total_defect_area_pct": 0.0,
            "non_smudge_area_pct": 0.0,
            "visual_triage_level": "no_visible_defect_detected",
            "triage_basis": "No bounding boxes exceeded the configured confidence threshold.",
            "recommended_next_step": (
                "Proceed to manual visual confirmation under angled lighting and full functional hardware diagnostics."
            ),
            "cleanable_only": False,
            "disclaimer": DISCLAIMER,
        }

    class_counts: dict[str, int] = {}
    total_area_pct = 0.0
    non_smudge_area_pct = 0.0
    has_high_impact = False

    for d in detections:
        class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
        total_area_pct += d.bbox_area_pct
        if d.class_name not in cleanable_classes:
            non_smudge_area_pct += d.bbox_area_pct
        if d.class_name in high_impact_classes:
            has_high_impact = True

    cleanable_only = all(d.class_name in cleanable_classes for d in detections)

    if cleanable_only:
        level = "clean_and_reinspect"
        basis = (
            f"Only potentially cleanable surface cue(s) detected ({sum(class_counts.values())} detection(s), "
            f"{total_area_pct:.2f}% cumulative box area)."
        )
        next_step = "Clean screen surface with a microfiber cloth and capture a follow-up inspection image."
    elif has_high_impact and (non_smudge_area_pct >= moderate_area_pct or class_counts.get("crack", 0) >= 3):
        level = "major_visual_damage_proxy"
        basis = (
            f"Structural glass defect(s) detected with {non_smudge_area_pct:.2f}% non-smudge box area "
            f"or >=3 crack detections."
        )
        next_step = "Flag for manual technician inspection; verify display integrity and touch digitizer separately."
    elif has_high_impact or non_smudge_area_pct >= minor_area_pct:
        level = "moderate_visual_damage_proxy"
        basis = (
            f"Visible structural or multi-area surface defect(s) detected "
            f"({non_smudge_area_pct:.2f}% non-smudge cumulative box area)."
        )
        next_step = "Review highlighted regions manually before cosmetic grading."
    else:
        level = "minor_visual_defect_proxy"
        basis = (
            f"Small localized non-structural surface defect(s) detected "
            f"({non_smudge_area_pct:.2f}% non-smudge cumulative box area < {minor_area_pct:.1f}%)."
        )
        next_step = "Verify highlighted areas under angled lighting during cosmetic grading."

    return {
        "total_detections": len(detections),
        "class_counts": class_counts,
        "total_defect_area_pct": round(total_area_pct, 3),
        "non_smudge_area_pct": round(non_smudge_area_pct, 3),
        "visual_triage_level": level,
        "triage_basis": basis,
        "recommended_next_step": next_step,
        "cleanable_only": cleanable_only,
        "disclaimer": DISCLAIMER,
    }
