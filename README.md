# SmartInspect AI

[![CI](https://github.com/priyanshudwivedi9068-eng/SmartInspect-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/priyanshudwivedi9068-eng/SmartInspect-AI/actions/workflows/ci.yml)

**Computer Vision-Based Smartphone Damage Detection & Inspection System**

> Focused, reproducible ML Engineering portfolio project for smartphone refurbishment, resale grading, and electronics visual quality assurance. Built on real, audited public datasets with honest leakage controls, cross-domain evaluation, and modular FastAPI deployment. *(Scope note: intentionally pure Computer Vision — no RAG/LLM chatbot.)*

---

## Project Highlights

- **Verified Dataset Research (Phase 1):** Audited **15 candidate datasets** across Kaggle, GitHub, Roboflow Universe, Figshare, Hugging Face, and IEEE/MDPI papers. Rejected misleading/high-risk datasets (e.g., undisclosed AI-generated renders inside a 15.54 GB Kaggle compilation, Unknown-license severity folders, and tiny free samples misquoted as thousands of images).
- **Forensic Dataset Validation (Phase 2):** Audited **4,024 actual images** and caught **critical upstream bugs**:
  1. **SSGD official COCO JSON bug:** `lb101.json` and `lb201.json` use incompatible `category_id` orders *and* scrambled English names vs. raw Chinese Pinyin XML tags — visually verified via crop contact sheet (`research/ssgd_class_verification.png`). We discard the official JSONs and parse raw XML tags only.
  2. **Incompatible bounding-box semantics:** `SSGD` (median **0.72%** image area) and `MSD` (**0.42%**) annotate *localized defects*, whereas `DataCluster` (**47.11%**) annotates *whole phones*. DataCluster is held out strictly as a real-world handheld out-of-distribution (OOD) benchmark instead of corrupting training supervision.
  3. **Split leakage caught:** SSGD's official fold-1 leaks **56.9%** (`lb101`) and **54.5%** (`lb201`) of batch/device ID prefixes between train and val; MSD contains 1 exact MD5 duplicate and 216 `pHash ≤ 6` near-duplicate pairs.
  4. **DataCluster EXIF & corruption traps:** Caught 1 truncated JPEG (`(217).jpg`), 1 empty XML (`(34).xml`), and 264/299 non-default EXIF orientations (`93` XML size mismatches resolved to `0` with `ImageOps.exif_transpose()`).
  5. **Small-object density:** 31.2% of SSGD boxes and 41.0% of MSD boxes cover `<0.1%` of image area, motivating a `640` baseline vs. `960` high-res YOLO experiment.
- **Honest Scope & No Fabricated Labels/Metrics:** No fake severity ground truth, no invented mAP scores, and explicit disclaimers that RGB photos cannot prove internal hardware/digitizer/OLED functionality.

---

## Selected Datasets & Licensing Disclosures

| Dataset | Role | Verified Size | License | Notes |
|---|---|---|---|---|
| **[SSGD](https://github.com/VincentHancoder/SSGD)** *(ICASSP 2023)* | Primary (localized screen-glass defects) | 2,504 images / 3,914 defect boxes + 757 `ok` | Apache-2.0 code; **Academic use only** (dataset) | Not for commercial deployment without author permission. Raw XML Pinyin tags used. |
| **[MSD](https://github.com/jianzhang96/MSD)** *(ICASSP 2022)* | Supplementary (`scratch` + `surface_smudge` + `good`) | 1,200 masked + 20 `good` | **GPL-3.0** (GitHub) / **AGPL-3.0** (Kaggle listing) | Strong copyleft; reviewed for educational portfolio use. |
| **[DataCluster Cracked Screen Sample](https://www.kaggle.com/datasets/dataclusterlabs/cracked-screen-dataset)** | Held-out OOD handheld benchmark | 300 images (298 valid non-empty) | **CC0: Public Domain** (sample only) | Full 7,000+ set is commercial; only 300-image CC0 sample used. |

*Raw and processed images (~3.7 GB) are excluded from Git via `.gitignore`.*

---

## Unified 5-Class Taxonomy (Localized Defect Detection)

| Class ID | Name | Source Mapping | Purpose |
|---:|---|---|---|
| `0` | `crack` | SSGD `liewen` | Structural glass fracture |
| `1` | `scratch` | SSGD `huahen` + MSD `scratch` | Surface scratch (macro + full-frame) |
| `2` | `white_spot` | SSGD `baidian` | Bright spot / inclusion |
| `3` | `edge_chip` | SSGD `bengque` | Chipped / broken glass edge |
| `4` | `surface_smudge` | MSD `oil` + `stain` + SSGD `wuzi` | Potentially cleanable smudge (hard negative vs. scratch) |
| *(bg)* | *(empty label)* | SSGD `ok` + MSD `good` | Clean negative screens to reduce false positives |

*Unsupported initial classes (`back-glass damage`, `body dent`) were intentionally excluded because no verified, properly licensed public bbox dataset exists.*

---

## Repository Structure

```text
SmartInspect-AI/
├── configs/
│   └── config.yaml
├── research/
│   ├── dataset_research.md
│   ├── dataset_comparison.csv
│   ├── dataset_sources.md
│   ├── dataset_selection_report.md
│   ├── dataset_eda.ipynb
│   ├── dataset_validation_report.md
│   ├── validation_metrics.json
│   ├── class_distribution.png
│   ├── image_samples.png
│   ├── annotation_analysis.png
│   └── ssgd_class_verification.png
├── src/
│   ├── preprocessing/
│   │   ├── inspect_archives.py
│   │   ├── validate_datasets.py
│   │   ├── build_eda_notebook.py
│   │   ├── image_quality.py
│   │   └── prepare_yolo_dataset.py
│   ├── detection/
│   │   ├── detector.py
│   │   └── assessment.py
│   └── evaluation/
│       └── evaluate_detection.py
├── notebooks/
│   └── train_yolo_experiments.ipynb   # Ready for Colab/Kaggle T4 GPU
├── api/
│   └── main.py                        # FastAPI backend
├── frontend/
│   └── index.html                     # Clean inspection UI
├── tests/
│   └── test_core.py
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare Unified Leak-Free YOLO Dataset
Place extracted datasets under `datasets/raw/` (or download using links in `research/dataset_sources.md`), then run:
```bash
python -m src.preprocessing.prepare_yolo_dataset
```

### 3. Train YOLO (Phase 4 — GPU Recommended)
Open `notebooks/train_yolo_experiments.ipynb` on Google Colab or Kaggle (T4 GPU) to run:
- **Baseline:** `yolo11n.pt` (COCO pretrained transfer learning), `imgsz=640`
- **Improved:** `yolo11s.pt`, `imgsz=960` (targets tiny `<0.1%` defect boxes)

Place the exported `best.pt` into `models/detection/best.pt`, then evaluate both in-domain test mAP and real-world handheld DataCluster OOD recall:
```bash
python -m src.evaluation.evaluate_detection --weights models/detection/best.pt --imgsz 960
```

### 4. Run Backend + UI
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000 — endpoints: `GET /health`, `POST /upload`, `POST /inspect`, `GET /inspection/{inspection_id}`.

### 5. Run Tests
```bash
pytest -q
```

### 6. Docker
```bash
docker build -t smartinspect-ai .
docker run -p 8000:8000 -v $(pwd)/models/detection:/app/models/detection smartinspect-ai
```

---

## Evaluation Status — Preliminary Local CPU Baseline (Real Executed Results)

> **Base model:** COCO-pretrained `yolo11n.pt` (transfer learning — **NOT** trained from scratch).  
> **Hardware / Budget:** AMD Ryzen 7 5700U CPU (`24.47 min`), **600 stratified train / 180 val images**, `imgsz=416`, `epochs=10`, `batch=16`.  
> **Evaluated on:** Full **547-image held-out in-domain test split** (`1,000` instances, `0` leaked groups) + **298-image held-out real-world handheld DataCluster OOD benchmark**.

### In-Domain Held-Out Test Split (`reports/eval_best_416.json`)

| Class | Precision | Recall | F1-score | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| `surface_smudge` | 0.690 | 0.886 | 0.775 | **0.878** | 0.475 |
| `scratch` | 0.565 | 0.748 | 0.644 | **0.742** | 0.528 |
| `white_spot` | 0.353 | 0.293 | 0.320 | 0.246 | 0.064 |
| `crack` | 0.472 | 0.037 | 0.068 | 0.181 | 0.069 |
| `edge_chip` | 0.350 | 0.275 | 0.308 | 0.167 | 0.091 |
| **OVERALL (`all`)** | **0.486** | **0.448** | **0.466** | **0.443** | **0.245** |

*CPU inference speed: **19.9 ms/image**.*

### Cross-Domain Real-World Handheld OOD Benchmark (`DataCluster`, 298 images)

| Metric | Value | Interpretation |
|---|---:|---|
| Any-defect recall (`conf=0.25`) | **13.75%** (`TP=40, FN=251`) | Quantitatively confirms the industrial-to-consumer domain gap predicted in Phase 1 |
| Crack-only recall | **0.00%** | Thin fractures at `416px` + lab-only training do not transfer to handheld photos |
| Good-image specificity | **100.0%** (`TN=7, FP=0`) | Zero false positives on intact handheld samples |

### Key Error Analysis & Next Experiment
- **Why `surface_smudge` (0.878) and `scratch` (0.742) are already strong while `crack` (0.181) and `white_spot` (0.246) lag:** **31.2%** of SSGD defect boxes are `<0.1%` of image area. Downsampling `1500×1000` macro images to **`416px`** crushes thin cracks and tiny spots to just a few pixels.
- **Full GPU run ready:** Upload `smartinspect_yolo.zip` and run [`notebooks/train_yolo_experiments.ipynb`](notebooks/train_yolo_experiments.ipynb) (`yolo11s@960`, all `2,552` train images, `80` epochs) per [`notebooks/COLAB_GUIDE.md`](notebooks/COLAB_GUIDE.md) to measure the real gain from higher resolution + full data.

### Baseline Visuals
- ![CPU Baseline Metrics](reports/cpu_baseline_metrics.png)
- ![Live Sample Detection](reports/sample_live_detection.jpg)
- [Training Curves (SVG)](reports/cpu_baseline/results.svg) | [Test Confusion Matrix (SVG)](reports/cpu_baseline/test_confusion_matrix_normalized.svg) | [Test PR Curve (SVG)](reports/cpu_baseline/test_BoxPR_curve.svg)
