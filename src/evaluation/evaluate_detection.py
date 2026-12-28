"""Evaluation & cross-domain OOD benchmark runner for trained SmartInspect AI models.

Computes real Ultralytics validation metrics on the held-out in-domain test split
(Precision, Recall, F1, mAP@50, mAP@50-95, per-class breakdown, confusion matrix)
AND measures image-level crack/defect recall on the strictly held-out DataCluster
real-world handheld OOD benchmark. Never fabricates metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from src.preprocessing.image_quality import load_image_exif_safe

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("smartinspect.eval")


def evaluate_in_domain(weights: Path, data_yaml: Path, imgsz: int, split: str, out_dir: Path) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        plots=True,
        project=str(out_dir),
        name=f"val_{split}_{weights.stem}_{imgsz}",
        exist_ok=True,
    )
    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    per_class = {}
    names = metrics.names
    for idx, cls_id in enumerate(box.ap_class_index.tolist()):
        p_c = float(box.p[idx])
        r_c = float(box.r[idx])
        f1_c = 2 * p_c * r_c / max(p_c + r_c, 1e-12)
        per_class[names[cls_id]] = {
            "precision": round(p_c, 4),
            "recall": round(r_c, 4),
            "f1": round(f1_c, 4),
            "mAP50": round(float(box.ap50[idx]), 4),
            "mAP50-95": round(float(box.ap[idx]), 4),
        }

    return {
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50-95": round(float(box.map), 4),
        },
        "per_class": per_class,
    }


def evaluate_datacluster_ood(
    weights: Path,
    ood_dir: Path,
    imgsz: int,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Evaluate image-level recall/false-positive rate on real-world handheld DataCluster images."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    manifest_path = ood_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"OOD manifest not found: {manifest_path}")
    items = json.loads(manifest_path.read_text(encoding="utf-8"))

    tp_any = fp_any = fn_any = tn_any = 0
    tp_crack = fn_crack = 0
    defect_classes = {"crack", "scratch", "white_spot", "edge_chip"}

    for item in items:
        img_path = Path(item["image_path"])
        gt_labels = set(item["gt_classes"])
        is_gt_damaged = bool(gt_labels & {"cracked_screen", "damaged"})
        is_gt_cracked = "cracked_screen" in gt_labels

        bgr = load_image_exif_safe(img_path)
        res = model.predict(source=bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
        names = res.names
        pred_names = (
            {str(names[int(c)]) for c in res.boxes.cls.cpu().numpy().tolist()}
            if res.boxes is not None and len(res.boxes) > 0
            else set()
        )
        pred_damaged = bool(pred_names & defect_classes)
        pred_crack = "crack" in pred_names

        if is_gt_damaged and pred_damaged:
            tp_any += 1
        elif is_gt_damaged and not pred_damaged:
            fn_any += 1
        elif not is_gt_damaged and pred_damaged:
            fp_any += 1
        else:
            tn_any += 1

        if is_gt_cracked:
            if pred_crack:
                tp_crack += 1
            else:
                fn_crack += 1

    return {
        "benchmark": "DataCluster Free Sample (real-world handheld OOD, image-level)",
        "total_images": len(items),
        "conf_threshold": conf,
        "imgsz": imgsz,
        "any_defect_counts": {"TP": tp_any, "FP": fp_any, "FN": fn_any, "TN": tn_any},
        "any_defect_recall": round(tp_any / max(1, tp_any + fn_any), 4),
        "crack_only_recall": round(tp_crack / max(1, tp_crack + fn_crack), 4),
        "good_images_specificity": round(tn_any / max(1, tn_any + fp_any), 4),
        "note": (
            "DataCluster annotations are whole-phone boxes, so box-IoU mAP against SSGD/MSD "
            "localized defect boxes is invalid; image-level recall measures cross-domain transfer honestly."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SmartInspect AI YOLO model.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/smartinspect_yolo/data.yaml"))
    parser.add_argument("--ood-dir", type=Path, default=Path("datasets/processed/ood_datacluster"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "in_domain": evaluate_in_domain(args.weights, args.data, args.imgsz, args.split, args.out_dir),
    }
    if (args.ood_dir / "manifest.json").exists():
        report["ood_datacluster"] = evaluate_datacluster_ood(args.weights, args.ood_dir, args.imgsz, args.conf)

    out_path = args.out_dir / f"eval_{args.weights.stem}_{args.imgsz}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", out_path)


if __name__ == "__main__":
    main()
