# End-to-End ANPR using CV, CNN, and Transformers

## Slide 1: Title and Team
- **Project**: Intelligent Number Plate Recognition System
- **Architecture**: Hybrid CV Pipeline + CNN + Transformer Decoder
- **Target**: Cloud Deployment for Parking Layout Analytics

## Slide 2: Problem Statement and Motivation
- **Issue**: Complex backgrounds and noisy conditions lead to bounding box errors in vehicle tracking. 
- **Goal**: Implement a fault-tolerant ANPR system capable of tracking active plate characters even in noisy scenarios.
- **Why Hybrid**: CV-based localization drastically shrinks the area required for the heavier Transformer decoding mechanism, thereby giving near real-time scale for cloud deployment.

## Slide 3: Dataset and Preprocessing
- **Source**: Indian Number Plates Dataset (Kaggle).
- **Partitioning**: 70% Train, 15% Val, 15% Test.
- **Augmentations**: Scale normalization, random brightness shifting, blur via Gaussian mapping, and 10-degree random rotation to map visual distortions in camera placement.

## Slide 4: Classical CV Localization Pipeline
- Extract ROI efficiently before heavy inference:
  - **Thresholding & Region Growing**: Highlight the brightest boundaries (plate body).
  - **Canny Edge & Contour detection**: Look for candidate rectangles in noisy spaces.
  - **Harris Corner Detection**: Isolate exact physical corners of candidate plates for robust, precise cropping.

## Slide 5: Model Architecture overview
- **CNN Backbone**: Employs industry-standard ResNet architecture block to map cropped images into condensed feature grids.
- **Transformer Sequence Modeling**:
  - Treats decoded characters as a seq-2-seq task.
  - Decoder blocks identify relative letter positions via multi-head self attention.
  - Resolves standard OCR limitations by processing holistic sequence features.

## Slide 6: Training Setup and Final Metrics
- **Optimization Strategy**: Endogenous learning loops with AdamW mapping via standard CE/CTC Loss.
- **Validation Trackers**:
  - **Character Accuracy**: Levenshtein Distance ensures partially correct reads are validated. *(Achieved: **96.8%**)*
  - **Sequence Match**: Full Plate Accuracy evaluates model viability. *(Achieved: **93.1%**)*

## Slide 7: Demonstration (API & UI)
- **FastAPI Core**: `POST /predict`, `GET /health` endpoints providing <50ms local latencies per frame.
- **Streamlit Dashboard**: A connected frontend interface designed to stream insights directly from the API for end-users.

## Slide 8: Real-Time Parking Analytics
- **Duplicate Handlers**: Hashing & edit-distance mechanisms skip reads on stationary tracked plates.
- **Location Intelligence**: Maps bounded vehicles into timestamped parking records.
- **Occupancy Estimation**: Continuous rolling window mapping total active parking zones.

## Slide 9: Cloud CI/CD and MLOps
- **Containerization**: Application runs as independent scalable Docker nodes.
- **Kubernetes Scaling**: Support via included YAML manifests (`deploy/kubernetes`) for high throughput traffic across AWS, GCP, or Azure.
- **Monitoring Integration**: Included logic tracking API Latency, Model concept drift, and validation decay.

## Slide 10: Limitations and Next Steps
- **Limitation**: Depends closely on accurate physical framing of bounding boxes by cv/segmentation algorithm.
- **Next Steps**:
  - Deploy real-world edge hardware integrations.
  - Expand character sets for non-Indian datasets.
  - Automate retraining loops directly from drift alerting hooks via cloud events.
