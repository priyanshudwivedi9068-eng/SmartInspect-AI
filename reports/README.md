# SmartInspect AI — Evaluation Reports

> **Status:** Pending Phase 4 GPU training run (no fabricated metrics stored here).

After running [train_yolo_experiments.ipynb](../notebooks/train_yolo_experiments.ipynb) on Google Colab or Kaggle (T4 GPU) and placing `best.pt` (and baseline `baseline_best.pt`) under `models/detection/`, run:

```bash
# 1. Evaluate Baseline (imgsz=640)
python -m src.evaluation.evaluate_detection \
  --weights models/detection/baseline_best.pt --imgsz 640

# 2. Evaluate Improved (imgsz=960)
python -m src.evaluation.evaluate_detection \
  --weights models/detection/best.pt --imgsz 960

# 3. Generate Comparison Chart & Markdown Report
python -m src.evaluation.compare_runs \
  --baseline reports/eval_baseline_best_640.json \
  --improved reports/eval_best_960.json
```

This generates:
- `reports/eval_baseline_best_640.json`
- `reports/eval_best_960.json`
- `reports/model_comparison.png`
- `reports/evaluation_report.md`
- Confusion matrices & PR curves under `reports/val_test_*`
