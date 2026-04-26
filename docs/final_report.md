# CV + CNN + Transformer Number Plate Recognition System - Final Report

## 1. Abstract
This report details the implementation of an end-to-end intelligent number plate recognition (ANPR) system. By combining classical computer vision (CV) techniques for robust plate localization with a deep learning hybrid architecture (CNN + Transformer) for feature extraction and sequence modeling, the system provides high-accuracy character recognition. The pipeline is designed for scalability and real-world deployment, featuring a modular MLOps workflow, containerized REST API, and a fully interactive Streamlit monitoring dashboard.

## 2. Problem Definition
The primary objective is to reliably detect, extract, and interpret number plates from vehicle images in varying environmental conditions. Specifically, the system must address complex backgrounds and varying illumination using CV preprocessing, correctly decode character sequences using a modern deep learning backbone, and deliver actionable insights for parking management via cloud-ready deployments.

## 3. Dataset and Data Handling
- **Source datasets**: The system natively supports the Indian Number Plates Dataset (commonly found on Kaggle).
- **Train/Val/Test Split**: Through our automated data pipeline (`scripts/prepare_dataset.py`), the dataset is verified for corrupted annotations and automatically split into subsets: 70% Training, 15% Validation, and 15% Test. EasyOCR is used as a fallback pseudo-labeler for missing annotations.
- **Data Augmentation**: We utilize Albumentations for scale normalization, random brightness/contrast shifting, Gaussian blur, and rotation limits up to 10 degrees to simulate camera distortion.

## 4. Preprocessing and Classical CV Localization
Before being passed to the deep learning architecture, the Region of Interest (ROI) is refined. 
- **Grayscale & Thresholding**: To isolate the bright components.
- **Edge & Contour Detection**: Leveraging Canny edge detection and hierarchical contour filtering to find rectangular candidates.
- **Corner & Blob Detection**: Integrating both Harris Corner Detection and Hessian blob/corner detection (via second-order derivatives) to refine the exact corners of the plate boundaries, assisting in optional perspective transformations and tighter cropping.

## 5. Model Architecture
- **CNN Backbone**: Employs a pre-trained ResNet18 backbone (ImageNet weights) with an option for EfficientNet-B0. The fully-connected layers are stripped, and a 1x1 convolution projects the spatial feature maps for the transformer. Early layers are frozen during warm-up to preserve pre-trained representations.
- **Transformer Decoder**: A multi-head self-attention module extracts structural and sequential dependencies between characters, treating the plate as a sequence modeling task without the necessity of complex recurrent units.
- **Sequence Decoding Strategy**: We employ linear projections over the transformer hidden states to decode characters, using an autoregressive greedy decoding strategy and Cross-Entropy objective.

## 6. Training Setup
- **Loss Functions**: Cross Entropy (CE) by default with support for CTC.
- **Optimization Strategy**: AdamW optimizer with a Cosine Annealing Learning Rate scheduler and linear warm-up. Gradient clipping is strictly enforced (max_norm=1.0) to prevent exploding gradients and mode collapse on small datasets.
- **Metrics**: 
  - *Character Accuracy*: Levenshtein distance-based metric ensuring partial matches are rewarded.
  - *Full Plate Accuracy*: Exact sequence matching for strict accuracy measurement.
- **Early Stopping**: Automated patience counter halts training if validation accuracy plateaus, saving only the best checkpoint.

## 7. Final Model Results & Analytics Base
- **Final Training Metrics**: After resolving CV localization conflicts, the model was trained for 20 epochs, converging at:
  - **Character Accuracy**: 96.79%
  - **Full Plate Accuracy**: 93.16%
  - **Final Training Loss**: 0.003
- **Duplicate Detection**: Hashing (SHA-256) for exact matches and normalized Levenshtein distance for fuzzy OCR near-misses are used to deduplicate reads of stationary vehicles.
- **Location Intelligence & Occupancy**: A stateful `ParkingSessionTracker` ties bounding boxes to entry/exit timestamps. It computes real-time zone utilization, capacity, and parking session durations.

## 8. Deployment and MLOps
- **CI/CD**: Hosted on GitHub Actions (`.github/workflows/ci-cd.yml`), enabling automated testing (`pytest`), Docker container builds, and pushing to the GitHub Container Registry (GHCR). Includes automated deployment steps for Google Cloud Run and Kubernetes.
- **Cloud Architecture**: Containerized REST APIs utilizing FastAPI (`src/anpr/api/main.py`). The engine supports local real-time inference (<50ms).
- **Monitoring & Dashboard**: A comprehensive Streamlit dashboard (`dashboard/app.py`) provides:
  - Live API inference via image upload.
  - Training metrics and dataset health visualizations.
  - Real-time parking zone occupancy (donut charts) and a highlightable plate duplicate log.
  - Telemetry on system latency and model drift (confidence decay measured via JS Divergence).

## 9. Conclusion
This hybrid architecture bridges the gap between fast classical computer vision localization and accurate deep learning transcription. By establishing a well-defined containerized pipeline, robust training loops to prevent mode collapse, and a full-featured analytics dashboard, the project directly serves analytical value for automated parking optimization.
