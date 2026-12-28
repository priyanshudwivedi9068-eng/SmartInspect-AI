# Colab / Kaggle GPU Training Guide (Phase 4)

Because local machines without an NVIDIA GPU cannot practically train YOLO at `960px`, follow these 4 quick steps using a free **Google Colab (T4 GPU)** or **Kaggle GPU** session:

1. **Upload the prepared zip** (`datasets/processed/smartinspect_yolo.zip`, generated locally — contains the 3,647 leak-free images + labels + `data.yaml` + `split_manifest.csv`) to Google Drive or directly into Colab `/content/`.
2. **Open** [`notebooks/train_yolo_experiments.ipynb`](notebooks/train_yolo_experiments.ipynb) in Colab and select **Runtime → Change runtime type → T4 GPU**.
3. **Unzip** inside Colab:
   ```bash
   !unzip -q /content/smartinspect_yolo.zip -d /content/smartinspect_yolo
   ```
   Then run all cells to train:
   - **Baseline:** `yolo11n.pt` (COCO pretrained), `imgsz=640`, 60 epochs (~15–20 min on T4)
   - **Improved:** `yolo11s.pt` (COCO pretrained), `imgsz=960`, 80 epochs (~35–45 min on T4)
4. **Download** both weights locally:
   - `models/detection/baseline_best.pt`
   - `models/detection/best.pt`
5. **Run local evaluation & comparison report:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluation.evaluate_detection --weights models/detection/baseline_best.pt --imgsz 640
   .\.venv\Scripts\python.exe -m src.evaluation.evaluate_detection --weights models/detection/best.pt --imgsz 960
   .\.venv\Scripts\python.exe -m src.evaluation.compare_runs --baseline reports/eval_baseline_best_640.json --improved reports/eval_best_960.json
   ```
6. **Refresh `http://127.0.0.1:8000`** — the badge switches automatically to **`Model Ready`** and live bounding-box detection activates!
