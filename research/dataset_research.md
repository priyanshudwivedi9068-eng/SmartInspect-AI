# SmartInspect AI — Detailed Dataset Research & Evaluation

> **Phase:** Phase 1 — Comprehensive Dataset Research  
> **Date:** 2026-12-28  
> **Status:** Complete — Ready for User Review (No datasets downloaded yet; no model/backend code written)

---

## Scoring Rubric (100 Points Total)

Every dataset was scored strictly against verified evidence:

| Criterion | Weight | Scoring Guide |
|---|---:|---|
| **Relevance to smartphone damage** | 25 | Direct smartphone cosmetic/screen/body damage = 18–25; glass/electronics proxy = 8–12 |
| **Annotation quality** | 20 | Verified pixel masks / multi-class OBB or tightly verified bboxes = 16–20; unverified community boxes = 10–13; classification-only = 6–9 |
| **Dataset size and diversity** | 15 | Large real-world multi-condition sets = 12–15; medium lab sets = 9–11; tiny free samples (<500) = 4–7 |
| **Label quality and class balance** | 10 | Balanced crisp classes = 8–10; imbalanced or narrow single-class = 4–7 |
| **Availability and accessibility** | 10 | Direct public download verified = 9–10; account/API required = 7–8; unavailable/proprietary = 0 |
| **License suitability** | 10 | CC0 / MIT / CC BY 4.0 (verified provenance) = 8–10; GPL/AGPL copyleft = 5; academic-only / NC = 2–4; Unknown = 1 |
| **Research credibility** | 10 | Peer-reviewed IEEE/MDPI/university repo = 7–10; established commercial vendor = 6–7; unverified community upload = 2–3 |

---

## Detailed Candidate Profiles (18 Evaluation Criteria)

### 1. SSGD — Smartphone Screen Glass Dataset — **Score: 82 / 100**
*(Relevance: 23 | Annotation: 18 | Size/Diversity: 12 | Label/Balance: 6 | Availability: 9 | License: 4 | Credibility: 10)*

1. **Dataset name:** SSGD (Smartphone Screen Glass Dataset)
2. **Original source & direct URL:** `VincentHancoder/SSGD` — https://github.com/VincentHancoder/SSGD (Paper: https://arxiv.org/abs/2303.06673)
3. **Number of images:** 2,504 annotated images (Part I: 1,258; Part II: 1,246)
4. **Number of classes:** 7
5. **Damage categories:** 3,914 total defect instances — `crack` (1,775; 45.3%), `broken` (1,060; 27.1%), `spot` (642; 16.4%), `scratch` (262; 6.7%), `light-leakage` (123; 3.1%), `blot` (31; 0.8%), `broken-membrane` (21; 0.5%). *(Note: Part I sum verified as 988+304+175+99+63+18+10 = 1,657; Part II sum 787+756+467+163+60+13+11 = 2,257; Total = 3,914.)*
6. **Image resolution:** 1500 × 1000 px (uniform)
7. **Annotation format:** Bounding boxes (designed for `mmdetection`; exact JSON/XML schema inside `SSGD.zip` to confirm in Phase 2)
8. **Bounding boxes available:** Yes
9. **Segmentation masks available:** No
10. **Severity labels available:** No
11. **Train/validation/test split:** No fixed split mandated; authors recommend **5-fold cross-validation**. Split by workstation (`Part I` vs `Part II`) enables cross-station generalization testing.
12. **License:** Repository code is **Apache-2.0**; dataset README explicitly states **"allowed for academic purposes only"**.
13. **Commercial use permitted:** **No** (academic/research use only without explicit permission from authors).
14. **Publicly downloadable:** **Yes** — verified HTTP 200 on Tsinghua Cloud (`SSGD.zip`, 1,062,084,791 bytes ≈ 1.06 GB). Baidu mirror also listed.
15. **Last update:** Repository pushed `2024-12-01`; paper submitted `2023-03-12` (IEEE ICASSP 2023).
16. **Known limitations:** Captured on fixed industrial workstations with professional lighting (significant domain shift vs casual smartphone photos); severe long-tail imbalance (`blot`: 31, `broken-membrane`: 21); no `body dent`, `back-glass`, or intact/non-defective images explicitly documented in README.
17. **Duplicate / leakage risk:** Low within-split risk if splitting carefully, **however** multiple images of the same glass panel or workstation background (`Part I` vs `Part II`) could leak under random splits — group/station-aware splitting recommended in Phase 2.
18. **Relevance to smartphone refurbishment:** **Very High** for screen-glass defect detection (cracks, shattered/broken glass, scratches, LCD spot/light-leakage). Ideal academic benchmark for portfolio credibility.

**Score explanation:** Highest combined relevance, annotation quality, and peer-reviewed credibility; penalized primarily on license (academic-only) and long-tail class imbalance.

---

### 2. MSD — Mobile Phone Screen Surface Defect Segmentation Dataset — **Score: 80 / 100**
*(Relevance: 18 | Annotation: 19 | Size/Diversity: 9 | Label/Balance: 9 | Availability: 10 | License: 5 | Credibility: 10)*

1. **Dataset name:** MSD (Mobile Phone Screen Surface Defect Segmentation Dataset)
2. **Original source & direct URL:** https://github.com/jianzhang96/MSD (Kaggle mirror: https://www.kaggle.com/datasets/girish17019/mobile-phone-defect-segmentation-dataset)
3. **Number of images:** 1,200 defective images + 20 non-defective (`good`) images = 1,220 total (verified on Kaggle API: 400 `oil` + 400 `scratch` + 400 `stain` + 20 `good` + 1,200 ground-truth mask PNGs)
4. **Number of classes:** 3 defect classes (+ `good` non-defective subset)
5. **Damage categories:** `oil` (400), `scratch` (400), `stain` (400); non-defective `good` (20)
6. **Image resolution:** 1920 × 1080 px
7. **Annotation format:** Pixel-level ground-truth masks (PNG) and PASCAL VOC format structure
8. **Bounding boxes available:** Derivable cleanly from connected components of ground-truth masks (or VOC annotations — verify in Phase 2)
9. **Segmentation masks available:** **Yes**
10. **Severity labels available:** No
11. **Train/validation/test split:** Random 6:2:2 (720 train / 240 val / 240 test for defective images)
12. **License:** **GNU GPL-3.0** in GitHub `LICENSE` file; Kaggle mirror lists **GNU AGPL-3.0**. *(Discrepancy noted — treat as strong copyleft.)*
13. **Commercial use permitted:** Restricted under copyleft (GPL/AGPL obligations apply to derivative works / networked services under AGPL; legal review required for proprietary commercial deployment).
14. **Publicly downloadable:** **Yes** — Kaggle mirror (1.73 GB, 4,529 downloads), OneDrive, Baidu Disk.
15. **Last update:** GitHub pushed `2024-10-17`; Kaggle mirror `2023-06-21`; ICASSP 2022 publication (*FDSNeT*).
16. **Known limitations:** **No cracks, shatters, dents, or back-glass damage.** README explicitly states *"The defects are made by ourselves"* on a single industrial camera rig — controlled lab lighting and artificial smudges/scratches limit consumer-photo generalization. Only 20 intact images.
17. **Duplicate / leakage risk:** Random 6:2:2 split could place sequential shots of the same phone screen/defect across train and test; perceptual hash check required in Phase 2.
18. **Relevance to smartphone refurbishment:** **High** for teaching a detector to distinguish **actual scratches** from **cosmetic smudges (`oil`, `stain`)** — a classic real-world refurbishment false-positive problem!

**Score explanation:** Strongest annotation quality (pixel-level masks) and balance (400/400/400) among smartphone datasets; loses relevance points because it lacks cracks/structural damage.

---

### 3. DataCluster Labs — Cracked Mobile Screen Dataset (Free Public Sample) — **Score: 77 / 100**
*(Relevance: 22 | Annotation: 16 | Size/Diversity: 7 | Label/Balance: 6 | Availability: 9 | License: 10 | Credibility: 7)*

1. **Dataset name:** Cracked Mobile Screen Dataset (Free Public Sample)
2. **Original source & direct URL:** https://www.kaggle.com/datasets/dataclusterlabs/cracked-screen-dataset (GitHub sample repo: https://github.com/datacluster-labs/Cracked-Screen-Image-Dataset)
3. **Number of images:** **300 `.jpg` images** in the free Kaggle sample *(verified via Kaggle API — the frequently quoted "7,000+" figure is the PAID commercial version requiring `sales@datacluster.ai`!)*. GitHub repo contains only 14 sample images.
4. **Number of classes:** 1 primary focus (`cracked screen`; exact XML `<name>` tags to verify in Phase 2)
5. **Damage categories:** Real-world cracked / shattered mobile phone screens
6. **Image resolution:** High-resolution mobile phone photos (exact distribution to measure in Phase 2)
7. **Annotation format:** PASCAL VOC (`.xml`) — 300 `.xml` files verified 1:1 with 300 `.jpg` files
8. **Bounding boxes available:** Yes
9. **Segmentation masks available:** No
10. **Severity labels available:** No
11. **Train/validation/test split:** None (flat 300-image sample)
12. **License:** **CC0: Public Domain** (on Kaggle free sample page)
13. **Commercial use permitted:** **Yes** (for the 300-image CC0 sample ONLY; NOT for the 7,000+ proprietary full dataset).
14. **Publicly downloadable:** **Yes** — Kaggle (921 MB, 2,064 downloads, usability 0.875).
15. **Last update:** `2023-01-24` (version 4)
16. **Known limitations:** Very small sample (300 images); single damage category (no scratches/dents/back-glass); no intact negatives included.
17. **Duplicate / leakage risk:** Low internal risk (crowdsourced from diverse users), **critical cross-dataset leakage risk** if combined with Roboflow/Kaggle community datasets that may have re-uploaded DataCluster images!
18. **Relevance to smartphone refurbishment:** **Very High** — real-world handheld consumer photos with natural glare, angles, distances, and varied backgrounds. Essential as an **out-of-domain / real-world validation set** against industrial SSGD/MSD!

**Score explanation:** Exceptional real-world domain fit and CC0 license; held back solely by its 300-image free-sample cap.

---

### 4. CarDD — Car Damage Detection Dataset *(Supplementary — Non-Smartphone)* — **Score: 71 / 100**
*(Relevance: 8 | Annotation: 19 | Size/Diversity: 14 | Label/Balance: 8 | Availability: 9 | License: 4 | Credibility: 9)*

1. **Dataset name:** CarDD (Car Damage Detection)
2. **Original source & direct URL:** https://cardd-ustc.github.io/ (HF: https://huggingface.co/datasets/harpreetsahota/CarDD; Kaggle YOLO: https://www.kaggle.com/datasets/gabrielfcarvalho/cardd-with-yolo-annotations-images-labels)
3. **Number of images:** 4,000 high-resolution images (>9,000 annotated instances)
4. **Number of classes:** 6
5. **Damage categories:** `dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`
6. **Image resolution:** High-resolution variable outdoor photos
7. **Annotation format:** COCO bounding boxes + instance segmentation masks (YOLO conversion on Kaggle)
8. **Bounding boxes available:** Yes
9. **Segmentation masks available:** Yes
10. **Severity labels available:** No
11. **Train/validation/test split:** Standard train/val/test provided
12. **License:** **CC BY-NC 4.0** (some upstream images sourced from Flickr/web)
13. **Commercial use permitted:** **No** (non-commercial research/education)
14. **Publicly downloadable:** **Yes** (Hugging Face + Kaggle 3.01 GB)
15. **Last update:** HF `2025-07-10`; Kaggle YOLO `2025-08-05`
16. **Known limitations:** **Automotive domain, NOT smartphones.** Large scale/texture/background differences (metal car panels, windshields, streets).
17. **Duplicate / leakage risk:** Low within official split; irrelevant cross-dataset risk with smartphone data.
18. **Relevance to smartphone refurbishment:** **Low direct relevance.** Useful *only* if running an optional transfer-learning ablation (pretrain on `dent`/`scratch`/`crack`/`glass shatter` before fine-tuning on smartphones). Never mix into smartphone evaluation metrics.

---

### 5. AGDD — Aircraft Glass Defect Dataset *(Supplementary — Non-Smartphone)* — **Score: 70 / 100**
*(Relevance: 11 | Annotation: 19 | Size/Diversity: 11 | Label/Balance: 7 | Availability: 9 | License: 4 | Credibility: 9)*

1. **Dataset name:** AGDD (Aircraft Glass Defect Dataset)
2. **Original source & direct URL:** https://github.com/core128/AGDD (Paper: `10.3390/s24206717`)
3. **Number of images:** 1,752 spatially aligned dual-illumination image pairs (3,504 images across forward + backward lighting; 4,784 defect instances)
4. **Number of classes:** 4
5. **Damage categories:** `contusion`, `scratches`, `crack`, `spot`
6. **Image resolution:** 1280 × 720 px (400× digital microscope magnification, defects ~80–500 µm)
7. **Annotation format:** Oriented Bounding Boxes (OBB) + rectangular boxes; scripts generate YOLO format
8. **Bounding boxes available:** Yes (both OBB & HBB)
9. **Segmentation masks available:** No
10. **Severity labels available:** No
11. **Train/validation/test split:** 1,576 train pairs / 176 test pairs
12. **License:** **CC BY-NC-SA 4.0** (verified directly in GitHub `LICENSE`)
13. **Commercial use permitted:** **No** (non-commercial, share-alike)
14. **Publicly downloadable:** **Yes** (GitHub repo)
15. **Last update:** `2024-10-22`
16. **Known limitations:** Aircraft canopy glass under 400× microscopic dual-lighting — extreme magnification/domain gap compared to full-frame smartphone inspection photos.
17. **Duplicate / leakage risk:** Must split **by defect pair** (never put forward-lit in train and backward-lit of the same defect in test!).
18. **Relevance to smartphone refurbishment:** **Low–Moderate** (shared optical physics of transparent glass cracks/scratches; optional auxiliary pretraining only).

---

### 6. Mobile Damage Diagnosis (Roboflow Universe) — **Score: 69 / 100**
*(Relevance: 22 | Annotation: 12 | Size/Diversity: 11 | Label/Balance: 6 | Availability: 7 | License: 8 | Credibility: 3)*

1. **Dataset name:** Mobile Damage Diagnosis (`abhinavpoc` / `strawberrydetection-e8hwd`)
2. **Original source & direct URL:** https://universe.roboflow.com/strawberrydetection-e8hwd/mobile-damage-diagnosis-5tvci (and https://universe.roboflow.com/abhinavpoc/mobile-damage-diagnosis)
3. **Number of images:** Reported ~1,901 source images (~3,400+ in augmented v7 export). *Unverified via direct HTTP (403).*
4. **Number of classes:** 3 (`scratch`, `dead pixel`, `screen crack`)
5. **Damage categories:** Scratches, dead pixels, screen cracks *(some descriptions also mention dents — must inspect exported `data.yaml`)*
6. **Image resolution:** Variable / unverified (HTTP 403)
7. **Annotation format:** Bounding boxes exportable to YOLO / COCO / PASCAL VOC
8. **Bounding boxes available:** Yes
9. **Segmentation masks available:** No
10. **Severity labels available:** No
11. **Train/validation/test split:** Version-dependent (v7 reported ~88% train / 8% val / 4% test)
12. **License:** Listed as **CC BY 4.0** (upstream source photo provenance unverified!)
13. **Commercial use permitted:** Uncertain — claimed CC BY 4.0, but community Roboflow uploads frequently mix web-scraped or DataCluster/MSD images.
14. **Publicly downloadable:** Yes, with free Roboflow account/API key (blocked from anonymous scripted HTTP).
15. **Last update:** Unverified (HTTP 403)
16. **Known limitations:** Community-annotated noise, unverified box quality, augmented versions risk massive train/val leakage if pre-augmented exports are downloaded!
17. **Duplicate / leakage risk:** **HIGH.** Roboflow v7 pre-augmented splits often leak augmented copies of the same base image across train/valid/test, and may overlap with DataCluster/MSD.
18. **Relevance to smartphone refurbishment:** **High** if cleaned and deduplicated in Phase 2 (download **unaugmented/raw** version only!).

---

### 7. York St John — Smartphone Screen Damage Detection — **Score: 69 / 100**
*(Relevance: 20 | Annotation: 8 | Size/Diversity: 8 | Label/Balance: 6 | Availability: 10 | License: 10 | Credibility: 7)*

1. **Dataset name:** `Data Set_Smartphone Screen Damage Detection.zip`
2. **Original source & direct URL:** https://doi.org/10.25421/yorksj.29108471.v1 (Figshare file: `https://ndownloader.figshare.com/files/54670640`)
3. **Number of images:** Unverified until zip extraction (325.8 MB archive)
4. **Number of classes:** 2
5. **Damage categories:** `cracked`, `non-cracked`
6. **Image resolution:** Unverified until extraction
7. **Annotation format:** Binary classification labels only
8. **Bounding boxes available:** **No**
9. **Segmentation masks available:** **No**
10. **Severity labels available:** **No**
11. **Train/validation/test split:** Unverified until extraction
12. **License:** **CC BY 4.0** (verified via Figshare API)
13. **Commercial use permitted:** **Yes** (with attribution)
14. **Publicly downloadable:** **Yes** (direct HTTP download, no login)
15. **Last update:** Published `2025-05-20`, modified `2026-01-30`
16. **Known limitations:** **No bounding boxes or masks** — cannot train YOLO object detection without manual annotation. Paper explicitly notes limited data diversity, variable lighting issues, and overfitting risk.
17. **Duplicate / leakage risk:** Unverified until zip inspection.
18. **Relevance to smartphone refurbishment:** **High** as a **secondary binary screen-condition classifier benchmark** or pool of `non-cracked` negative images to reduce false positives!

---

### 8. GSDD — Mobile Phone Back Glass Dataset *(Not Publicly Available)* — **Score: 67 / 100**
*(Relevance: 21 | Annotation: 17 | Size/Diversity: 14 | Label/Balance: 7 | Availability: 0 | License: 0 | Credibility: 8)*
- **Source:** MDPI *Applied Sciences* (2020) — *"Surface Defect Detection for Mobile Phone Back Glass Based on Symmetric CNN Deep Learning"*.
- **Key facts:** 10,000+ raw / 30,000+ annotated images, 16000 × 8092 px line-scan bright-field imaging of screen-printed mobile phone back glass (weak scratches, dents, discoloration).
- **Why excluded:** **Not publicly released.** Proprietary industrial setup; no public download URL or dataset license. Mentioned strictly to document the state of back-glass data availability.

---

### 9. Screen Damage Dataset (`public-workspace-eocvi/screen-damage-buzm4`, Roboflow) — **Score: 65 / 100**
*(Relevance: 23 | Annotation: 11 | Size/Diversity: 7 | Label/Balance: 6 | Availability: 7 | License: 8 | Credibility: 3)*
- **URL:** https://universe.roboflow.com/public-workspace-eocvi/screen-damage-buzm4
- **Classes (5):** `smartphone`, `body_lecet` (body scratch/scuff), `body_retak` (body crack), `lcd_garis` (LCD lines), `lcd_retak` (LCD crack).
- **Status:** HTTP 403 blocked automated verification of image count, resolution, and split. **High taxonomy relevance** because it is one of the **only** public datasets with explicit **body/chassis damage** labels! Recommended for **manual inspection in Phase 2** before deciding whether to include.

---

### 10. Glass Defects — Laminated Glass (`pedrocanoas/glass-defect`, Kaggle) — **Score: 63 / 100**
*(Relevance: 9 | Annotation: 17 | Size/Diversity: 7 | Label/Balance: 5 | Availability: 9 | License: 10 | Credibility: 6)*
- **URL:** https://www.kaggle.com/datasets/pedrocanoas/glass-defect
- **Verified facts:** **503 `.jpg` + 503 YOLO `.txt`** (`381 train / 122 val` — **NO test folder** despite description mentioning test split!), 1.35 GB, **MIT License**, updated `2026-08-25`.
- **Single class:** `DEFECT` (merges bubbles, delamination, metallic particles).
- **Limitations:** Non-smartphone laminated glass manufacturing; collapses all flaws into 1 class. Low priority.

---

### 11. Axon Labs — Cracked & Intact Smartphone Images (Free Sample) — **Score: 57 / 100**
*(Relevance: 20 | Annotation: 7 | Size/Diversity: 4 | Label/Balance: 7 | Availability: 9 | License: 4 | Credibility: 6)*
- **URL:** https://www.kaggle.com/datasets/axondata/cracked-and-intact-smartphone-images-dataset
- **Verified facts:** Kaggle API shows only **71 `.png` images** (37 `Image_brokenphones`, 34 `Image_phones`) + 1 `.xlsx` (45.7 MB). Full `>3,000` set is paid commercial (`axonlabs.pro`). **Classification only**, **CC BY-NC 4.0**.
- **Assessment:** Too small for training; could only serve as a tiny sanity-check gallery (not worth adding complexity).

---

### 12. DataCluster Labs — Mobile Phone Dataset (Free Sample) — **Score: 55 / 100**
*(Relevance: 14 | Annotation: 14 | Size/Diversity: 5 | Label/Balance: 5 | Availability: 8 | License: 2 | Credibility: 7)*
- **URL:** https://www.kaggle.com/datasets/dataclusterlabs/mobile-phone-image-dataset
- **Verified facts:** Only **100 `.jpg` + 100 Pascal VOC `.xml`** (304.9 MB). Full `3,000+` set is paid. **CC BY-NC-ND 4.0** (No Derivatives!). General device detection, not damage localization.

---

### 13. Smartphone Screen Damage — Severity Classified (`mchairilmustakim/smartphone-screen-damage`) — **Score: 54 / 100**
*(Relevance: 21 | Annotation: 7 | Size/Diversity: 6 | Label/Balance: 8 | Availability: 9 | License: 1 | Credibility: 2)*
- **URL:** https://www.kaggle.com/datasets/mchairilmustakim/smartphone-screen-damage
- **Verified facts:** **300 `.jpg` images**, balanced **210 train / 45 val / 45 test** (70/15/15 per class) across **3 severity levels**: `minor`, `mengganggu` (moderate/disruptive), `berat` (severe). Includes green lines, cracks, black spots (Indonesian description). Updated `2026-11-22`.
- **Critical disqualifiers:** **Unknown license**, **classification only** (no bboxes/masks), **no documented severity grading rubric**, low usability (`0.1875`). **Do NOT use for SmartInspect AI training/evaluation.**

---

### 14. Mobile-Phone Screen Defects Dataset (`malikmuqeet/mobile-phone-screen-defects-dataset`) — **Score: 50 / 100 — DO NOT USE**
*(Relevance: 15 | Annotation: 9 | Size/Diversity: 10 | Label/Balance: 4 | Availability: 6 | License: 4 | Credibility: 2)*
- **URL:** https://www.kaggle.com/datasets/malikmuqeet/mobile-phone-screen-defects-dataset
- **CRITICAL AUDIT FINDING:** Direct Kaggle API listing of `DataSet (1)/test/images/` exposed **diffusion / AI-generated smartphone renders** disguised in filenames with prompts and seeds (e.g., `A_close_up_detailed_shot_of_a_smartphone_laying_fl_20251213_140902_seed_1501871764_image_3.png`), mixed with web-scraped review photos (`1644876223_Recensione-Samsung-Galaxy-S21-FE...jpg`).
- **Disqualifiers:** Massive **15.54 GB** download, undisclosed AI-generated imagery in description, likely augmentation leakage across splits, and **license-laundering risk** (claims CC BY 4.0 over scraped/repackaged third-party sources). **Explicitly rejected.**

---

### 15. SCBD — Smartphone Camera Bezel Dataset *(Not Publicly Available)* — **Score: 47 / 100**
*(Relevance: 14 | Annotation: 12 | Size/Diversity: 9 | Label/Balance: 5 | Availability: 0 | License: 0 | Credibility: 7)*
- **Source:** *MSAdaNet*, MDPI *Sensors* (2026). 4,936 synthetic bezel defect images. No public download repo found; excluded.
