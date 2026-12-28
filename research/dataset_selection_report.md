# SmartInspect AI — Phase 1 Dataset Selection Report

> **Recommendation Status:** Awaiting User Approval (Do NOT download datasets or start coding until approved)  
> **Prepared:** 2026-12-28  
> **Supporting Files:** [dataset_comparison.csv](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/dataset_comparison.csv) | [dataset_research.md](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/dataset_research.md) | [dataset_sources.md](file:///c:/Users/Priyanshu/Downloads/phonerepairsystem/research/dataset_sources.md)

---

## A. Candidate Pool Summary

We evaluated **15 genuinely relevant dataset candidates** (well above the minimum of 8) spanning Kaggle, GitHub, Roboflow Universe, Figshare, Hugging Face, and academic literature (IEEE ICASSP, MDPI *Sensors*, MDPI *Applied Sciences*). Of these:
- **10 are smartphone-specific** (8 publicly downloadable/exportable; 2 non-public academic benchmarks documented for completeness).
- **3 are related glass/exterior damage supplementary datasets** (`CarDD`, `AGDD`, `Glass Defects IFSP`) — clearly separated from smartphone datasets.
- **2 notable rejections** are documented transparently (`malikmuqeet` 10k dataset due to undisclosed AI-generated images + provenance risk; `mchairilmustakim` severity dataset due to Unknown license + undocumented rubric).
- **6 irrelevant/non-image hits** (e.g., `zeeshanmirza` CSV, `sayeed786` app repo, PCB datasets, concrete cracks, AI-generated HF set) were screened out and logged in `dataset_sources.md`.

---

## B. Ranked Comparison Table

*(Full 18-field breakdown available in `dataset_comparison.csv`.)*

| Rank | Dataset | Domain | Images (Verified) | Classes | BBox | Mask | Severity | License | Commercial? | Score / 100 | Tier |
|---:|---|---|---:|---:|:---:|:---:|:---:|---|:---:|---:|---|
| **1** | **SSGD** (`VincentHancoder/SSGD`) | Smartphone (Lab) | 2,504 (3,914 inst) | 7 | Yes | No | No | Academic-only (code Apache-2.0) | No | **82** | **Top 1 — Best Primary** |
| **2** | **MSD** (`jianzhang96/MSD` / Kaggle) | Smartphone (Lab) | 1,200 + 20 good | 3 (+good) | Derivable | Yes | No | GPL-3.0 / AGPL-3.0* | Restricted | **80** | **Top 2 — Supplementary #1** |
| **3** | **DataCluster Cracked Screen (Free Sample)** | Smartphone (Handheld) | 300 | 1 | Yes | No | No | CC0: Public Domain | Yes | **77** | **Top 3 — Supplementary #2** |
| 4 | CarDD *(Automotive)* | Non-Smartphone | 4,000 (>9k inst) | 6 | Yes | Yes | No | CC BY-NC 4.0 | No | 71 | Optional Pretrain Only |
| 5 | AGDD *(Aircraft Glass)* | Non-Smartphone | 1,752 pairs | 4 | Yes (OBB+HBB) | No | No | CC BY-NC-SA 4.0 | No | 70 | Optional Pretrain Only |
| 6 | Mobile Damage Diagnosis (Roboflow) | Smartphone (Community) | ~1,901† | 3 | Yes | No | No | CC BY 4.0† | Uncertain | 69 | Phase 2 Audit Candidate |
| 7 | York St John Screen Damage (Figshare) | Smartphone (Used) | TBD (325.8 MB zip) | 2 | No | No | No | CC BY 4.0 | Yes | 69 | Binary Classifier / Negatives |
| 8 | GSDD *(Back Glass — MDPI 2020)* | Smartphone (Lab) | 30,000+ | — | Unk | Unk | No | Proprietary | No | 67 | **Not Public** |
| 9 | Screen Damage `buzm4` (Roboflow) | Smartphone (Community) | TBD† | 5 | Yes | No | No | CC BY 4.0† | Uncertain | 65 | Phase 2 Audit Candidate |
| 10 | Glass Defects IFSP (Kaggle) | Non-Smartphone | 503 | 1 | Yes | No | No | MIT | Yes | 63 | Weak Supplementary |
| 11 | Axon Labs Sample (Kaggle) | Smartphone (Handheld) | 71 | 2 | No | No | No | CC BY-NC 4.0 | No | 57 | Too Small |
| 12 | DataCluster Mobile Phone Sample | Smartphone (General) | 100 | 1 | Yes | No | No | CC BY-NC-ND 4.0 | No | 55 | General Detection Only |
| 13 | Smartphone Screen Damage Severity | Smartphone (Community) | 300 | 3 | No | No | Yes (undoc.) | **Unknown** | No | 54 | Disqualified (License) |
| 14 | Mobile-Phone Screen Defects (`malikmuqeet`) | Mixed Real + AI | ~10,000† (15.5 GB) | TBD | Yes† | No | No | CC BY 4.0† (risk) | High Risk | 50 | **DO NOT USE** |
| 15 | SCBD *(Bezel — MDPI 2026)* | Smartphone (Synth) | 4,936 | — | Unk | Unk | No | No Public License | No | 47 | **Not Public** |

*\*GitHub `LICENSE` is GPL-3.0; Kaggle mirror lists AGPL-3.0. †Not directly verifiable via automated HTTP (`403` or inside 15.5 GB zip); verify before use.*

---

## C. Top 3 Recommended Datasets

1. **SSGD — Smartphone Screen Glass Dataset** (**82 / 100**)
2. **MSD — Mobile Phone Screen Surface Defect Segmentation Dataset** (**80 / 100**)
3. **DataCluster Labs — Cracked Mobile Screen Dataset (Free Public Sample)** (**77 / 100**)

**Why this trio beats every single dataset alone:**
- SSGD gives scale, peer-reviewed credibility, and 7 fine-grained smartphone screen-glass defect classes including `crack` (1,775) and `broken` (1,060) — but is **lab-lit only** and has only 262 `scratch` instances.
- MSD adds **400 balanced `scratch` instances**, pixel-level masks, and **800 realistic non-structural hard negatives** (`oil`: 400, `stain`: 400) + 20 `good` screens so the model learns to distinguish *scratches* from *smudges/fingerprints*.
- DataCluster Labs' CC0 free sample adds **300 real-world handheld consumer photos** with natural glare, diverse backgrounds, and varied viewpoints — giving us an **honest out-of-distribution (OOD) / cross-domain test set** (plus optional fine-tuning ablation) that proves whether the model actually generalizes beyond fixed lab cameras!

---

## D. Best Primary Dataset

**SSGD (`VincentHancoder/SSGD`, IEEE ICASSP 2023)** is the best primary dataset for SmartInspect AI because:
- It is the **largest, highest-quality, peer-reviewed, publicly downloadable, bounding-box annotated smartphone screen glass dataset** verified today (`2,504` images, `3,914` defect boxes, uniform `1500×1000` px).
- It directly supports multi-class **Ultralytics YOLO** training (`crack`, `broken`, `spot`, `scratch`, `light-leakage`, `blot`, `broken-membrane`).
- It provides a verifiable live download link (`SSGD.zip`, `1.06 GB`, HTTP 200 confirmed).
- **Important disclosure for placement/README:** Clearly state that SSGD is **academic-use only** and captured on fixed industrial workstations (Part I & Part II), so SmartInspect AI is an educational/research portfolio project — commercial deployment would require proprietary licensed data (e.g., DataCluster/Axon commercial licenses or internal refurbishment photos).

---

## E. Recommended Supplementary Datasets

| Priority | Dataset | Role in SmartInspect AI |
|---|---|---|
| **Required Supplementary #1** | **MSD** (`jianzhang96/MSD` / Kaggle mirror) | Adds 400 `scratch` + 400 `oil` + 400 `stain` (+20 `good`) with pixel masks. Enables **bounding-box derivation** and teaches smudge-vs-scratch separation. |
| **Required Supplementary #2** | **DataCluster Cracked Screen Sample (300 imgs, CC0)** | **Held-out real-world OOD evaluation set** (or carefully stratified handheld fine-tune ablation) to measure industrial-to-consumer domain gap honestly. |
| **Optional Phase 2 Audit** | **Roboflow `screen-damage-buzm4`** & **`mobile-damage-diagnosis`** | Download **raw/unaugmented** exports only in Phase 2 to inspect whether `body_lecet`, `body_retak`, `lcd_garis`, and `dead pixel` annotations are clean and leak-free enough to extend SmartInspect AI beyond screens! |
| **Optional Negative Pool** | **York St John Figshare (`CC BY 4.0`)** | Extract `non-cracked` screens only as clean negative examples (to cut false positives) and/or a separate binary screen-classification benchmark. |
| **Do NOT Mix Into Evaluation** | **CarDD** & **AGDD** | Optional *pretraining-only* transfer-learning experiments; never blend automotive/aircraft images into smartphone validation/test metrics. |

---

## F. Key Dataset Limitations & Licensing Risks

1. **Industrial-to-Consumer Domain Gap (Biggest Technical Risk):** Both SSGD and MSD were captured on **fixed industrial camera rigs** with controlled lighting. A model scoring 85%+ mAP on SSGD may drop dramatically on blurry handheld photos with reflections, screen protectors, or cases — which is why evaluating on DataCluster's 300 handheld photos is mandatory for scientific honesty!
2. **Severe Class Imbalance in SSGD:** `crack` (1,775) vs `blot` (31) and `broken-membrane` (21) is an **84:1 imbalance**. Rare classes should either be merged cautiously or excluded from primary YOLO claims until sufficient samples exist.
3. **Critical Missing Refurbishment Classes:** **Public datasets with bounding boxes for `back-glass damage` and `body dent` essentially do not exist** (GSDD back-glass is proprietary; SCBD bezel is unpublished). Only the unverified Roboflow `screen-damage-buzm4` project mentions body damage (`body_lecet`, `body_retak`).
4. **Licensing Traps Identified:**
   - **SSGD:** Code is Apache-2.0, **dataset is academic-only** — do not redistribute raw images or deploy commercially without author consent.
   - **MSD:** GitHub states **GPL-3.0**, Kaggle states **AGPL-3.0** — copyleft restriction.
   - **DataCluster / Axon Labs:** Free samples are tiny (`300` / `71` / `100` imgs); full datasets (`7,000+` / `>3,000`) are paid commercial assets.
   - **Malik Muqeet 10k:** Verified AI-generated diffusion images + scraped web images under claimed CC BY 4.0 — **license-laundering & domain-shift trap**.
   - **M. Chairil Severity Dataset:** **Unknown license** — legally unsafe.
5. **Pre-Augmented Leakage Trap:** Never download pre-augmented Roboflow exports or unverified Kaggle mega-compilations; always deduplicate via perceptual hashing (`pHash` / `dHash`) before splitting.

---

## G. Proposed Unified Damage Taxonomy

Comparing the **user's initial target classes** against **what verified datasets actually support**:

| Proposed Initial Class | Supported by Verified Public Data? | Mapped Source Labels (Unified Draft) | Recommendation |
|---|---|---|---|
| **Screen crack** | **YES — Strong** | SSGD `crack` (1,775) + DataCluster cracked (verify boxes) + (optional Roboflow `lcd_retak` / `screen crack`) | **Retain (Core Class)** |
| **Shattered / Broken screen** | **YES — Strong** | SSGD `broken` (1,060) *(inspect vs `crack` visually in Phase 2!)* | **Retain (Core Class)** |
| **Screen scratch** | **YES — Strong** | SSGD `scratch` (262) + MSD `scratch` (400, mask→bbox) | **Retain (Core Class)** |
| **Display / Cosmetic anomaly** *(bonus supported classes)* | **YES — Strong** | SSGD `spot` (642), `light-leakage` (123); optional MSD `oil`/`stain` (400 each, **surface smudge / non-damage!**) | **Add `display_spot` / `light_leakage` (and treat `oil`/`stain` as separate `surface_smudge` class OR negative background — decide after Phase 2 EDA!)** |
| **Back-glass damage** | **NO (GSDD is proprietary)** | None verified | **Drop for v1** (explicitly document gap; revisit only if custom collected) |
| **Body dent** | **NO (unverified Roboflow `body_lecet`/`body_retak` only covers scratch/crack)** | None verified | **Drop for v1** (revisit only if `buzm4` passes Phase 2 audit) |

> **Engineering Principle:** *"Only retain classes supported by the selected datasets."* Retaining ungrounded `back-glass damage` or `body dent` classes would force guessing or using automotive CarDD images (invalid!).

---

## H. Is Combining Datasets Technically Valid?

**Yes — with strict guards; NO if done naively.**

| Combination Strategy | Technically Valid? | Reasoning |
|---|:---:|---|
| **SSGD + MSD (`scratch` + optional `surface_smudge`)** | **Yes (with Phase 2 validation)** | Both are real industrial smartphone screen rigs at high resolution (`1500×1000` vs `1920×1080`). Requires checking box-tightness equivalence between SSGD manual boxes and MSD mask-derived boxes, plus **source-tag tracking** so train/val/test never conflate distribution shifts! |
| **Training on SSGD+MSD, Testing on DataCluster (300 imgs)** | **Yes — Strongly Recommended!** | Preserves DataCluster as a **pure out-of-distribution (OOD) handheld benchmark**, directly demonstrating industrial-to-consumer robustness (or honest domain-gap analysis). |
| **Adding DataCluster into Training Split** | **Conditional (Ablation Only)** | Only valid *after* holding out a stratified subset of DataCluster as a dedicated handheld test set (e.g., 100 train / 200 test or 5-fold), **and** confirming XML labels distinguish `crack` vs `broken`. Report **both** in-domain (`SSGD+MSD`) and handheld (`DataCluster`) metrics separately! |
| **Mixing `CarDD` or `AGDD` into Smartphone Val/Test** | **NO** | Invalid evaluation domain. Pretraining-only transfer ablation is acceptable. |
| **Blindly Merging Roboflow Pre-Augmented Exports** | **NO** | Causes catastrophic train/val/test leakage and inconsistent labeling rules. |

---

## I. Does Enough Data Exist to Train YOLO for Smartphone Damage Detection?

**YES — for transfer learning with pretrained Ultralytics YOLO weights (e.g., YOLOv8s / YOLO11s), NOT for training from scratch.**

- Total verified high-quality smartphone images across Top 3: **~4,024 images** (`2,504` SSGD + `1,220` MSD + `300` DataCluster) with **>5,400+ defect instances** (`3,914` SSGD + `1,200+` MSD + `300+` DataCluster).
- For the 4–5 well-supported classes (`crack`: 1,775+, `broken`: 1,060, `scratch`: 662, `spot`: 642, plus `light-leakage`: 123 and optional `smudge`: 800), this is **comfortably sufficient** for transfer-learned YOLO object detection with proper augmentation, class-weighted/balanced sampling, and honest multi-domain evaluation.
- **Explicit honesty rule:** All models MUST be documented as **transfer learning from COCO-pretrained YOLO weights**, never "trained from scratch."

---

## J. Are Severity Classification Labels Actually Available?

**NO defensible, properly licensed severity-labeled dataset exists publicly.**

- Among all 15 candidates, **only one** dataset (`mchairilmustakim/smartphone-screen-damage`, 300 images) provides severity labels (`minor`, `mengganggu`, `berat`). It is **disqualified** due to:
  1. **Unknown license** (legally unsafe to use or redistribute).
  2. **Classification-only** (no bounding boxes/masks).
  3. **Zero documented grading rubric** (subjective labels with no inter-annotator agreement).
- **Recommended Defensible Approach (for Phase 3+ if desired):** Do **NOT** fabricate ground-truth severity labels! Instead, derive **transparent, rule-based *visual extent proxies*** strictly from verified detections (e.g., `defect_area_ratio = bbox_area / screen_area`, `defect_count`, `defect_type` such as `broken` vs single `scratch`, plus explicit disclaimer that **internal hardware/digitizer/OLED functionality cannot be inferred from an RGB photo**). This mirrors real refurbishment triage guidelines while staying 100% honest and auditable — and clearly distinguishes *visual triage score* from *clinical/human-verified severity ground truth*.

---

## Recommended Action Plan for Phase 2 (Pending Your Approval)

If you approve the selection below:
1. Download **SSGD** (`1.06 GB`, Tsinghua Cloud), **MSD** (`1.73 GB`, Kaggle mirror), and **DataCluster Cracked Screen Sample** (`921 MB`, Kaggle).
2. *(Optional)* Interactively inspect/export **raw (unaugmented)** versions of Roboflow `screen-damage-buzm4` and `mobile-damage-diagnosis`, plus York St John Figshare (`326 MB`) only if you want clean `non-cracked` negatives.
3. Run full Phase 2 programmatic validation (`research/dataset_eda.ipynb`): image integrity, exact class counts, dimensions, missing labels, bounding-box sanity, `pHash` duplicate/leakage detection across datasets, sample visualizations (`image_samples.png`, `class_distribution.png`, `annotation_analysis.png`), and `dataset_validation_report.md`.

### Decisions Needed From You Before Phase 2:
1. **Approve Primary + Supplementary Trio:** `SSGD` + `MSD` + `DataCluster Free Sample` (~3.7 GB total download)?
2. **Academic-Only / Copyleft Acceptance:** Are you comfortable using academic-only (`SSGD`) and copyleft (`MSD`) datasets for this fresher placement portfolio project (clearly documented in the README), rather than restricting exclusively to CC0/CC BY (which would leave only 300 bbox images)?
3. **Optional Roboflow Audit:** Do you want to inspect the two Roboflow datasets (`screen-damage-buzm4` for body scratches/cracks and `mobile-damage-diagnosis` for dead pixels) in Phase 2, or keep Phase 2 strictly focused on the 3 verified datasets first?
4. **MSD `oil`/`stain` Handling:** Should we keep `oil` and `stain` as an explicit `surface_smudge` class (great refurbishment feature: *"clean screen & re-inspect"*) or strictly exclude them as non-damage?
