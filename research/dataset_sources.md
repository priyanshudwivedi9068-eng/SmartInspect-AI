# SmartInspect AI — Verified Dataset Sources & Research Log

> **Phase:** Phase 1 (Dataset Research & Verification)  
> **Verification Date:** 2026-12-28  
> **Policy:** No dataset statistics, file counts, licenses, or URLs have been fabricated. Where automated verification was blocked (e.g., HTTP 403 on Roboflow Universe or archive contents not yet downloaded), that limitation is explicitly documented.

---

## 1. Sources Searched

All 9 mandated source categories were systematically searched:

| Source Platform | Search Scope & Findings | Verification Method |
|---|---|---|
| **Kaggle** | 12+ relevant queries executed (`cracked mobile screen`, `mobile phone defect segmentation`, `mobile-phone screen defects`, `cracked intact smartphone`, `glass defects laminated`, `smartphone damage`, `phone defect`, `lcd defect`, `cardd yolo`, `pcb defect`). Uncovered major discrepancies between marketing descriptions and actual free-sample file counts (e.g., DataCluster 300 vs 7,000+, Axon Labs 71 vs 3,000+, AI-generated images inside Malik Muqeet's 15.54 GB dataset). | Kaggle Public REST API (`/api/v1/datasets/list`, `/api/v1/datasets/view`, paginated `/api/v1/datasets/list/<ref>`) |
| **Roboflow Universe** | Located multiple smartphone damage object-detection projects (`mobile-damage-diagnosis`, `screen-damage-buzm4`, `cracked-screen`, `mobile-scratch-detection`, `phone-damage`, `broken-mobile-phone`). Direct HTTP requests returned `403 Forbidden`; counts/licenses are flagged for Phase 2 manual export audit. | Web search snippets (HTTP 403 on direct fetch — flagged) |
| **Hugging Face Datasets** | Queried Hub API (`smartphone screen`, `cracked screen`, `mobile phone defect`, `phone damage`, `glass defect`). Found almost no real smartphone physical damage datasets — only `34data/ai-generated-ecommerce-damaged-phone-screen` (synthetic, `<1K`, excluded) and `harpreetsahota/CarDD` (automotive, 4,000 images, supplementary only). | Hugging Face Hub API (`huggingface.co/api/datasets`) |
| **GitHub Repositories** | Verified original academic and vendor repos: `VincentHancoder/SSGD`, `jianzhang96/MSD`, `datacluster-labs/Cracked-Screen-Image-Dataset`, `core128/AGDD`, plus inspected `AryehRotberg/Mobile-Phone-Defect-Segmentation-YOLOv8`. | GitHub REST API + raw README/LICENSE inspection |
| **Google Dataset Search** | Cross-checked search index references; pointed back to the canonical Kaggle, Figshare, GitHub, and Roboflow sources already verified above. | Web search |
| **Academic Research Papers** | Verified IEEE ICASSP 2023 (`SSGD`, `arXiv:2303.06673`), IEEE ICASSP 2022 (`FDSNeT` / `MSD`), *Artificial Intelligence and Applications* 2025/2026 (York St John), MDPI *Sensors* 2024 (`AGDD`, `10.3390/s24206717`), MDPI *Applied Sciences* 2020 (`GSDD` — not public), MDPI *Sensors* 2026 (`SCBD` — not public). | arXiv HTML abstract fetch, Figshare API, Web search |
| **Mendeley Data** | Searched specifically for mobile phone/smartphone screen cracks & defects. Dominated by civil concrete crack datasets and smartphone-collected road damage (`RDD2020`). **No verified smartphone physical damage image dataset found on Mendeley Data.** | Web search |
| **Zenodo** | Searched specifically for smartphone/mobile phone screen defect/crack datasets. **No verified smartphone physical damage image dataset found on Zenodo.** | Web search |
| **Figshare** | Verified **York St John University** dataset (`DOI: 10.25421/yorksj.29108471.v1`), CC BY 4.0, 325.8 MB direct zip download. | Figshare REST API (`api.figshare.com/v2/articles/29108471`) |
| **Papers With Code** | Queried API (`?q=smartphone+screen`); returned 1 match (academic index sparse for this niche; primary citations come via ICASSP/arXiv/GitHub). | Papers With Code API + Web search |

---

## 2. Canonical URLs & Verified Checksums/Sizes

### A. Smartphone-Specific Candidates

1. **SSGD — Smartphone Screen Glass Dataset**
   - GitHub Repo: https://github.com/VincentHancoder/SSGD
   - Paper (arXiv): https://arxiv.org/abs/2303.06673
   - Paper PDF: https://arxiv.org/pdf/2303.06673.pdf
   - Direct Download (Tsinghua Cloud — verified HTTP 200, `1,062,084,791` bytes, filename `SSGD.zip`): https://cloud.tsinghua.edu.cn/f/720250d21e1b4887abf7/?dl=1
   - Secondary Link in README (HTTP 200, only `7,221` bytes — likely redirect/metadata or HTML page, NOT the full zip!): https://cloud.tsinghua.edu.cn/f/0a03abd18c0f4038a9c4/?dl=1
   - Baidu Mirror (pwd: `sted`): https://pan.baidu.com/s/1Il2t5B0ns4SO8_HwTsmtKw?pwd=sted

2. **MSD — Mobile Phone Screen Surface Defect Segmentation Dataset**
   - Original GitHub Repo: https://github.com/jianzhang96/MSD
   - Original OneDrive (`MSD.zip`, 1.57 GB): https://1drv.ms/u/s!Ao8h0xonX6XKa5HKfEqXQHr7qm4?e=STifJf
   - Original OneDrive (`good.zip`, 27.7 MB): https://1drv.ms/u/s!Ao8h0xonX6XKcJ7zk0I80T6Bgis?e=9IrRaH
   - Kaggle Verified Mirror (`1,726,275,459` bytes, 2,420 files): https://www.kaggle.com/datasets/girish17019/mobile-phone-defect-segmentation-dataset
   - Dataset Ninja Overview: https://datasetninja.com/mobile-phone-defect-segmentation

3. **DataCluster Labs — Cracked Mobile Screen Dataset (Free Sample)**
   - Kaggle Free Sample (`921,396,792` bytes, 300 `.jpg` + 300 `.xml`): https://www.kaggle.com/datasets/dataclusterlabs/cracked-screen-dataset
   - GitHub Repo (14 raw sample jpgs, commercial inquiry info): https://github.com/datacluster-labs/Cracked-Screen-Image-Dataset

4. **Mobile Damage Diagnosis (Roboflow Universe)**
   - Workspace Mirror (referenced in search): https://universe.roboflow.com/strawberrydetection-e8hwd/mobile-damage-diagnosis-5tvci
   - Original Author Workspace: https://universe.roboflow.com/abhinavpoc/mobile-damage-diagnosis
   - *(Note: Direct scripted HTTP returned 403; must be verified interactively via browser or Roboflow API in Phase 2.)*

5. **Screen Damage Dataset (Roboflow Universe)**
   - URL: https://universe.roboflow.com/public-workspace-eocvi/screen-damage-buzm4
   - *(Note: Direct scripted HTTP returned 403; image count/split unverified until Phase 2.)*

6. **York St John — Smartphone Screen Damage Detection**
   - DOI: https://doi.org/10.25421/yorksj.29108471.v1
   - Figshare API: https://api.figshare.com/v2/articles/29108471
   - Direct File Download (`325,841,246` bytes): https://ndownloader.figshare.com/files/54670640 *(duplicate file entry ID `54670865` has identical byte size)*

7. **Axon Labs — Cracked & Intact Smartphone Images (Free Sample)**
   - Kaggle Free Sample (`45,744,698` bytes, 37 broken + 34 intact + 1 `.xlsx`): https://www.kaggle.com/datasets/axondata/cracked-and-intact-smartphone-images-dataset

8. **DataCluster Labs — Mobile Phone Dataset (Free Sample)**
   - Kaggle Free Sample (`304,903,577` bytes, 100 `.jpg` + 100 `.xml`): https://www.kaggle.com/datasets/dataclusterlabs/mobile-phone-image-dataset

9. **Smartphone Screen Damage — Severity Classified**
   - Kaggle (`30,992,446` bytes, 300 `.jpg`): https://www.kaggle.com/datasets/mchairilmustakim/smartphone-screen-damage

10. **Mobile-Phone Screen Defects Dataset (Malik Muqeet) — FLAGGED**
    - Kaggle (`15,537,270,253` bytes): https://www.kaggle.com/datasets/malikmuqeet/mobile-phone-screen-defects-dataset

### B. Supplementary (Non-Smartphone) Datasets

11. **CarDD — Car Damage Detection Dataset**
    - Official Site: https://cardd-ustc.github.io/
    - Hugging Face Mirror: https://huggingface.co/datasets/harpreetsahota/CarDD
    - Kaggle YOLO Mirror (`3,010,616,273` bytes): https://www.kaggle.com/datasets/gabrielfcarvalho/cardd-with-yolo-annotations-images-labels

12. **AGDD — Aircraft Glass Defect Dataset**
    - GitHub Repo: https://github.com/core128/AGDD
    - Paper DOI: https://doi.org/10.3390/s24206717

13. **Glass Defects — Laminated Glass (IFSP)**
    - Kaggle (`1,349,007,311` bytes, 503 `.jpg` + 503 `.txt` + 2 `.yaml`): https://www.kaggle.com/datasets/pedrocanoas/glass-defect

### C. Unavailable / Non-Public Academic Datasets

14. **GSDD — Mobile Phone Back Glass Dataset (MDPI *Applied Sciences*, 2020)** — No public download link verified.
15. **SCBD — Smartphone Camera Bezel Dataset (*MSAdaNet*, MDPI *Sensors*, 2026)** — No public download link verified.

### D. Screened & Rejected Non-Datasets / Irrelevant Hits

| Candidate | Reason Rejected |
|---|---|
| `zeeshanmirza/defect-detection-of-cell-phones` (Kaggle) | Tabular `Data.csv` (688 KB) about customer sentiment / brand reputation — zero images. |
| `sayeed786/mobile-defect-detector` (Kaggle) | Uploaded application source repo (`.docx`, `app.py`, demo images), Unknown license, not a curated ML dataset. |
| `34data/ai-generated-ecommerce-damaged-phone-screen` (Hugging Face) | Explicitly AI-generated synthetic data (`<1K`), parquet text metadata, unsuitable as real inspection ground truth. |
| `PCB Defect` datasets on Kaggle (`akhatova`, `norbertelter`, `kubeedgeianvs/pcb-aoi`, `DsPCBSD+`) | Internal circuit board soldering/copper trace defects — irrelevant to external cosmetic smartphone refurbishment inspection. |
| `crack-seg.yaml` (Ultralytics default) | Infrastructure/concrete/road cracks, not glass/smartphone defects. |
| `lipi17/building-cracks` (Hugging Face) | Concrete/wall cracks — irrelevant domain. |

---

## 3. Research Log & Key Decisions

- **2026-12-28 — Decision 1 (API Verification):** Rather than trusting search-engine summaries (which repeatedly hallucinated Kaggle usernames and quoted full commercial dataset sizes for tiny free samples), all Kaggle URLs, byte sizes, licenses, and exact file counts were verified directly via Kaggle's public REST API.
- **2026-12-28 — Decision 2 (Corrected Arithmetic on SSGD):** A secondary search snippet summed SSGD Part I instances as `1,557`; recomputing the per-class breakdown (`988+304+175+99+63+18+10`) yields **`1,657`**, and `1,657 + 2,257 = 3,914`, matching the official `VincentHancoder/SSGD` README verbatim.
- **2026-12-28 — Decision 3 (Rejected 10k Kaggle Compilation):** Inspection of `malikmuqeet/mobile-phone-screen-defects-dataset` file names revealed diffusion/AI-generated prompt filenames (`..._seed_..._image_3.png`) mixed with web-scraped images and heavy augmentations. Flagged as **DO NOT USE** for primary training/evaluation.
- **2026-12-28 — Decision 4 (License Discrepancy Flagged on MSD):** GitHub `jianzhang96/MSD/LICENSE` is **GPL-3.0**, whereas the Kaggle mirror lists **AGPL-3.0**. Both are strong copyleft licenses; document both and treat as copyleft-restricted.
- **2026-12-28 — Decision 5 (Hold Before Phase 2):** Awaiting user approval of the recommended dataset combination before downloading `SSGD.zip` (1.06 GB), `MSD` (1.73 GB), and `DataCluster` sample (921 MB) and auditing any optional Roboflow exports.
