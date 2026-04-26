# Automatic Number Plate Recognition — CV + CNN + Transformer

An end-to-end system for recognising Indian vehicle registration plates, combining:

- Classical computer-vision plate localisation (adaptive thresholding, region growing, edge contours, Harris corners)
- CNN-based spatial feature extraction (ResNet-18 / EfficientNet-B0)
- Transformer decoder for autoregressive character prediction
- FastAPI serving layer with batch and real-time endpoints
- Parking zone analytics, occupancy tracking, and drift monitoring
- Streamlit dashboard for visualisation
- Docker / Kubernetes deployment manifests and CI/CD workflows

## 0. Quick Start (Clone + Run)

```bash
git clone https://github.com/Ruturaj2005/CV_ANPR.git
cd CV_ANPR
python -m venv .venv
```

Windows PowerShell:

```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

Start API:

```powershell
uvicorn anpr.api.main:application --reload
```

Start dashboard (new terminal):

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
streamlit run dashboard/app.py
```

Open:

- API docs: `http://127.0.0.1:8000/docs`
- Dashboard: `http://localhost:8501`

## 1. Repository Layout

- `Dataset/`: Raw image data (excluded from version control)
- `src/anpr/`: Core Python package (config, data, CV, models, training, inference, API, analytics)
- `scripts/`: CLI entry points for dataset preparation, training, evaluation, and inference
- `dashboard/`: Streamlit monitoring and analytics dashboard
- `deploy/`: Dockerfile and Kubernetes manifests
- `.github/workflows/`: CI/CD pipeline definitions

## 2. Environment Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Expose the source package on Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

## 3. Data Preparation

The dataset is expected under `Dataset/` with the following sub-folders:

- `in/in`: real plate image samples
- `Indian Plates/positive`: cropped plate photographs
- `Indian Number Plate/Indian Number Plate`: synthetic white-background plate renders

The preparation pipeline auto-detects folder-based datasets and extracts labels from filenames where possible (e.g. `KA 00 AA 5036.png`).
When XML annotations are present in `ANPR_ANNOTATION_DIR`, the parser switches to structured XML mode.

```bash
python scripts/prepare_dataset.py
```

Outputs:

- `artifacts/metadata.csv` — full dataset report
- `artifacts/splits/{train,val,test}.csv` — 70/15/15 stratified splits

## 4. Training

```bash
python scripts/train.py
```

Saves:

- Best weights at `artifacts/checkpoints/best_model.pt`
- Per-epoch metrics at `artifacts/logs/train_metrics.jsonl`

## 5. Evaluation

```bash
python scripts/evaluate.py
```

Prints character-level accuracy, full-plate accuracy, precision, recall, and F1.

## 6. Inference

Single image:

```bash
python scripts/infer_image.py --image path/to/image.jpg
```

Live video / webcam:

```bash
python scripts/infer_video.py --source 0
```

## 7. REST API

```bash
uvicorn anpr.api.main:application --host 0.0.0.0 --port 8000
```

Available endpoints:

- `GET /health`
- `POST /predict`
- `POST /predict/batch`
- `GET /analytics/occupancy`
- `GET /analytics/latency`
- `GET /analytics/drift`

## 8. Dashboard

```bash
streamlit run dashboard/app.py
```

## 9. Deployment

- Docker: `deploy/Dockerfile`
- Kubernetes manifests: `deploy/kubernetes/`
- CI/CD: `.github/workflows/ci-cd.yml`

## 10. Technical Notes

- Plate localisation fuses adaptive thresholding, flood-fill region growing, Canny edge contours, and Harris corner density scoring.
- The Transformer decoder generates plate characters autoregressively with a cross-entropy training objective.
- An alternative CTC loss path can be activated by setting the `ANPR_LOSS_TYPE` environment variable.
- Unseen images can be evaluated via `scripts/evaluate.py --csv <custom_split.csv>`.

## 11. Documentation

- Cloud architecture: `docs/cloud_architecture.md`
- Execution guide: `docs/execution_guide.md`
- Final report: `docs/final_report.md`
- Presentation: `docs/presentation.md`
- Branch strategy: `docs/version_control_strategy.md`
