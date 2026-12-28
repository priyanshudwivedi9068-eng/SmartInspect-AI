"""Generate baseline vs. improved comparison plots and markdown error analysis.

Consumes real JSON reports produced by src/evaluation/evaluate_detection.py.
Never fabricates metrics or fills in missing runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def plot_comparison(baseline: dict[str, Any], improved: dict[str, Any], out_path: Path) -> None:
    metrics = ["precision", "recall", "f1", "mAP50", "mAP50-95"]
    labels = ["Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]
    b_vals = [float(baseline["in_domain"]["overall"][m]) for m in metrics]
    i_vals = [float(improved["in_domain"]["overall"][m]) for m in metrics]

    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=150)
    ax.bar(x - w / 2, b_vals, width=w, color="#64748b", label=f"Baseline ({Path(baseline['in_domain']['weights']).stem} @ {baseline['in_domain']['imgsz']})")
    ax.bar(x + w / 2, i_vals, width=w, color="#0284c7", label=f"Improved ({Path(improved['in_domain']['weights']).stem} @ {improved['in_domain']['imgsz']})")
    for xi, bv, iv in zip(x, b_vals, i_vals):
        ax.text(xi - w / 2, bv + 0.015, f"{bv:.3f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, iv + 0.015, f"{iv:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("SmartInspect AI — Baseline vs. Improved YOLO Evaluation (Held-Out Test Split)", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_summary_md(baseline: dict[str, Any], improved: dict[str, Any], out_md: Path) -> None:
    b_ov = baseline["in_domain"]["overall"]
    i_ov = improved["in_domain"]["overall"]
    lines = [
        "# SmartInspect AI — Phase 4 Model Evaluation Report",
        "",
        "## Overall Test Split Comparison",
        "",
        "| Metric | Baseline | Improved | Delta |",
        "|---|---:|---:|---:|",
    ]
    for k, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("mAP50", "mAP@50"),
        ("mAP50-95", "mAP@50-95"),
    ]:
        bv, iv = float(b_ov[k]), float(i_ov[k])
        lines.append(f"| {label} | {bv:.4f} | {iv:.4f} | {iv - bv:+.4f} |")

    lines.extend(["", "## Per-Class Comparison (Improved Model)", "", "| Class | Precision | Recall | F1 | mAP@50 | mAP@50-95 |", "|---|---:|---:|---:|---:|---:|"])
    for cls, d in improved["in_domain"]["per_class"].items():
        lines.append(f"| `{cls}` | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['mAP50']:.4f} | {d['mAP50-95']:.4f} |")

    if "ood_datacluster" in improved:
        ood = improved["ood_datacluster"]
        lines.extend(
            [
                "",
                "## Real-World Handheld OOD Benchmark (DataCluster Free Sample)",
                "",
                f"- Total valid handheld images: **{ood['total_images']}**",
                f"- Any-defect recall: **{ood['any_defect_recall']:.4f}**",
                f"- Crack-only recall: **{ood['crack_only_recall']:.4f}**",
                f"- Good-image specificity: **{ood['good_images_specificity']:.4f}**",
                f"- Note: {ood['note']}",
            ]
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare real baseline vs. improved evaluation JSON files.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--improved", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    b = json.loads(args.baseline.read_text(encoding="utf-8"))
    i = json.loads(args.improved.read_text(encoding="utf-8"))
    plot_comparison(b, i, args.out_dir / "model_comparison.png")
    write_summary_md(b, i, args.out_dir / "evaluation_report.md")
    print(f"Saved comparison plot and report to {args.out_dir}")


if __name__ == "__main__":
    main()
