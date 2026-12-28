# SmartInspect AI — Phase 2 Dataset Validation Report

> **Phase:** Phase 2 — Programmatic & Visual Dataset Validation  
> **Date:** 2026-12-28  
> **Scope Note:** **RAG is excluded from project scope.** SmartInspect AI is now a focused Computer Vision smartphone damage detection & inspection system.  
> **Reproducible Code:** [validate_datasets.py](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/src/preprocessing/validate_datasets.py) | [dataset_eda.ipynb](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/dataset_eda.ipynb) | [validation_metrics.json](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/validation_metrics.json)  
> **Visual Evidence:** [class_distribution.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/class_distribution.png) | [image_samples.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/image_samples.png) | [annotation_analysis.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/annotation_analysis.png) | [ssgd_class_verification.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/ssgd_class_verification.png)

---

## 1. Executive Summary

All three approved datasets (**4,024 total images**, ~3.68 GB raw archives) were downloaded with **exact byte-for-byte server size matches**, extracted without altering raw data, and audited programmatically and visually.

| Dataset | Role | Raw Images | Valid Decoded | Corrupt | Annotation Units | Resolutions | Issues Found |
|---|---|---:|---:|---:|---|---|---|
| **SSGD** (`lb101` + `lb201`) | Industrial screen-glass close-ups | 2,504 | 2,504 | 0 | **3,914** defect boxes + **757** `ok` | Uniform `1500×1000` (RGB) | **CRITICAL:** Official COCO JSONs have misaligned IDs & scrambled names; **54.5–56.9%** batch-prefix leakage in fold-1; **1,223** tiny boxes (`<0.1%` area) |
| **MSD** (`oil`, `scratch`, `stain`, `good`) | Full-frame phone screens (lab) | 1,220 | 1,220 | 0 | **1,200** masks → **3,104** bboxes (`≥16px`) + **20** `good` | Uniform `1920×1080` (RGB) | **1** exact MD5 duplicate; **216** `pHash≤6` near-dup pairs (incl. cross-folder `oil`↔`stain`); **multi-value mask palette** (`0/1/2/3`); **26** noise specks (`<16px`) |
| **DataCluster** *(Free Sample, CC0)* | Real-world handheld phones | 300 | **299** | **1** | **301** whole-phone boxes | **37** unique portrait/landscape (`2448×3264`, etc.) | **1** truncated JPEG (`(217).jpg`); **1** empty XML (`(34).xml`); **264/299** non-default EXIF orientation; **box semantics incompatible** with localized defects |

---

## 2. Critical Upstream Bugs & Findings Caught (Why Phase 2 Was Essential)

### Finding 1 — SSGD Official COCO JSONs Corrupt Class Labels (`lb101.json` vs `lb201.json`)
Comparing the raw Pascal VOC XML Chinese Pinyin tags against the authors' official `annotations_lb101/lb101.json` and `annotations_lb201/lb201.json` revealed **two severe upstream bugs**:
1. **Incompatible `category_id` numbering across workstations:** `lb101.json` sets `1=crack, 2=spot, 3=broken, 4=scratch...`, whereas `lb201.json` sets `1=light-leakage, 2=crack, 3=spot, 4=broken...`.
2. **Scrambled English class names vs. actual defect appearance:** Visual inspection of [ssgd_class_verification.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/ssgd_class_verification.png) confirms the **raw Chinese Pinyin XML tags are physically accurate**, whereas the official JSON English mapping scrambled almost every class:

| Raw XML Pinyin | Visually Verified Meaning | `lb101` XML | Official `lb101.json` Label | `lb201` XML | Official `lb201.json` Label | Total True Count |
|---|---|---:|---|---:|---|---:|
| **`liewen`** (裂纹) | **crack** | 988 | `crack` ✅ | 787 | `crack` ✅ | **1,775** |
| **`baidian`** (白点) | **white_spot** | 99 | `scratch` ❌ | 756 | `broken` ❌ | **855** |
| **`huahen`** (划痕) | **scratch** | 304 | `broken` ❌ | 467 | `spot` ❌ | **771** |
| **`ok`** | **clean / negative** | 478 | *(excluded)* | 279 | *(excluded)* | **757** |
| **`bengque`** (崩缺) | **edge_chip / broken** | 175 | `spot` ❌ | 163 | `scratch` ❌ | **338** |
| **`pomo`** (破膜) | **broken_membrane** | 18 | `blot` ❌ | 60 | `light-leakage` ❌ | **78** |
| **`louguang`** (漏光) | **light_leakage** | 63 | `light-leakage` ✅ | 11 | `broken-membrane` ❌ | **74** |
| **`wuzi`** (污渍) | **blot / stain** | 10 | `broken-membrane` ❌ | 13 | `blot` ✅ | **23** |

> **Action Taken / Rule:** **Discard `annotations_lb101/*.json` and `annotations_lb201/*.json` completely.** Parse ONLY the raw Pascal VOC `.xml` Pinyin tags and double-check known noisy outliers (e.g., [ssgd_class_verification.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/ssgd_class_verification.png) row 2, col 4 caught a `"HUAWEI"` logo erroneously boxed as `baidian`!).

---

### Finding 2 — Incompatible Bounding-Box Semantics (`DataCluster` vs `SSGD`/`MSD`)
Look at [annotation_analysis.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/annotation_analysis.png) and [image_samples.png](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/image_samples.png):
- **SSGD (`n=3,914`)** — median bbox area = **`0.72%`** of image (localized defect patches on close-up glass crops).
- **MSD (`n=3,104`)** — median bbox area = **`0.42%`** of image (localized mask-derived defect patches on full phone frames).
- **DataCluster (`n=301`)** — median bbox area = **`47.11%`** of image (**86 boxes >60%**, mean **`1.01`** box/image — **whole-phone bounding boxes**, NOT localized cracks!).

> **Engineering Decision:** **DO NOT naively merge DataCluster boxes into the localized SSGD/MSD YOLO detector.** Mixing `47%` whole-phone boxes with `0.7%` localized defect boxes breaks localization supervision and IoU regression. Instead:
> - Use **SSGD** (+ **MSD** after mask palette audit) for **localized multi-class defect detection**.
> - Keep **DataCluster (298 valid non-empty labeled images)** as a **strictly separate real-world handheld image-level evaluation benchmark** (*"Did the detector fire crack/damage on a real handheld cracked phone?"*) — AND/OR train an optional **companion phone-condition classifier** (`cracked_screen` vs `good`).

---

### Finding 3 — Group & Perceptual-Hash Leakage Risks
| Check | Result | Risk & Mitigation |
|---|---|---|
| Cross-dataset `pHash ≤ 6` | **`0` pairs** | Clean separation between SSGD, MSD, and DataCluster. |
| **SSGD official fold-1 prefix leakage** | **`lb101`: 78/137 (56.9%)**; **`lb201`: 102/187 (54.5%)** | Same `DDMMYY-xxxx` batch/device prefixes appear in both train and val! **Mitigation:** Build custom `GroupShuffleSplit` grouped by `2-part ID prefix + pHash cluster`. |
| **SSGD cross-station overlap** | **13 shared prefixes**, **1 `pHash=0` pair** (`lb101` ↔ `lb201`) | Keep connected pairs in the same split group! |
| **MSD exact MD5 duplicate** | **`1` pair** (`Scr_0075.jpg` == `Scr_0159.jpg`) | Deduplicate before splitting! |
| **MSD `pHash ≤ 6` near-duplicate pairs** | **`216` pairs** (including `hamming=0` *across* `oil` and `stain` folders, e.g. `Oil_0031` ↔ `Sta_0148`!) | Probably sequential/same-phone captures under identical dark-screen backgrounds. Group connected `pHash` clusters during train/val/test splitting (and visually inspect `ground_truth_1`/`2` palette values before Phase 3 conversion!). |

---

### Finding 4 — Corrupt File, Empty XML, & EXIF Orientation Trap (DataCluster)
- **Truncated / corrupt JPEG:** `Datacluster Cracked Screen (217).jpg` (*"image file is truncated (13 bytes not processed)"*) — exclude from splits.
- **Empty XML:** `Datacluster Cracked Screen (34).xml` (`0` `<object>` tags) — exclude unless manually inspected.
- **EXIF orientation bug:** **264 / 299** DataCluster photos have non-default EXIF orientation tags (`!= 1`). **93** XML `<size>` tags mismatch raw JPEG `(w, h)`, whereas **`0` mismatch after `PIL.ImageOps.exif_transpose()`**! Any loader skipping `exif_transpose()` silently corrupts boxes on **31%** of DataCluster!

---

### Finding 5 — Small-Object Challenge (Critical for Phase 4 Hyperparameters)
- **SSGD:** **1,223 / 3,914 (31.2%)** of defect boxes cover **< 0.1% of image area**.
- **MSD:** **1,274 / 3,104 (41.0%)** of derived boxes cover **< 0.1% of image area**.
- **Implication:** Standard YOLO `imgsz=640` crushes tiny defects (`<15×15 px` at 1500×1000 becomes `<6×6 px`). Our Phase 4 experiments should explicitly compare a **`640` baseline** against a **higher-resolution `960` or `1280` configuration**!

---

### Finding 6 — MSD Palette Mask Values Need 1-Step Audit Before Phase 3 Conversion
MSD masks are mode `'P'` (indexed palette PNGs) with unique pixel values:
- `oil` (`ground_truth_2`): `[0, 1, 2]`
- `scratch` (`ground_truth_1`): `[0, 2, 3]`
- `stain` (`ground_truth_1`): `[0, 2]`

This confirms **multi-label pixel encoding** inside MSD masks (likely `1=oil`, `2=stain/background?` or `0=bg, 1=oil, 2=stain, 3=scratch` — must verify palette mapping programmatically right at the start of Phase 3 before converting masks to YOLO boxes so zero class labels are swapped!).

---

## 3. Recommended Phase 3 Unified Taxonomy (Evidence-Based)

Based on **verified** raw annotations (dropping unsupported `back-glass damage` and `body dent` as required):

| Unified YOLO Class | ID | Source Mapping | Verified Defect Boxes | Notes |
|---|---:|---|---:|---|
| **`crack`** | `0` | SSGD `liewen` | **1,775** | Primary structural glass fracture |
| **`scratch`** | `1` | SSGD `huahen` (771) + MSD `scratch` (verify mask ID!) | **~2,166** *(771 SSGD + up to 1,395 MSD comps)* | Strong combined count across macro + full-frame views |
| **`white_spot`** | `2` | SSGD `baidian` | **855** | Spot/inclusion defects (audit logo outliers) |
| **`edge_chip`** | `3` | SSGD `bengque` | **338** | Chipped / broken glass edge |
| **`surface_smudge`** | `4` | MSD `oil` + `stain` (+ optional SSGD `wuzi` 23) | **~1,709+** | Cleanable smudge vs. permanent damage! |
| *(Optional / Evaluate Merging)* | — | SSGD `pomo` (`78`), `louguang` (`74`) | `78`, `74` | Rare classes — test keeping vs. dropping in Phase 4 ablation |
| **Negative Background** | *(empty `.txt`)* | SSGD `ok` (757) + MSD `good` (20) | **777 images** | Reduces false positives on clean screens |

### Clean, Leak-Free Split Protocol for Phase 3
1. **SSGD + MSD Combined Pool (Localized Detection):**
   - Deduplicate `Scr_0075` / `Scr_0159`.
   - Verify MSD mask palette IDs (`0/1/2/3`) and exclude `<16px` specks (`26` noise specks).
   - Split **70% train / 15% val / 15% test** using **source-stratified `GroupShuffleSplit`** grouped by `(SSGD 2-part ID prefix)` and `(MSD pHash<=6 connected components)`.
   - Keep `pHash<=6` cross-station SSGD pairs in the same split group.
2. **DataCluster (298 Valid Handheld Images — Strictly Held Out):**
   - Exclude corrupt `(217).jpg` and empty `(34).xml`.
   - Apply `exif_transpose()` cleanly.
   - Report **separate real-world handheld image-level recall** (did our detector detect at least one crack/defect on real handheld cracked phones?) so we honestly quantify the **industrial-to-consumer domain gap**!
3. **Also track a SSGD-only vs. SSGD+MSD ablation** in Phase 4 to quantify whether adding full-frame MSD improves generalization or creates domain confusion.
