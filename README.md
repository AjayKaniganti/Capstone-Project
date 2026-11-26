# Camera-Trap Species Detection for Wildlife Conservation

**Capstone Project — CP1 (Semester VII) | Batch C2C-49 | AIML-27**  
**Department of CSE-2 | A.Y: 2026-27 | IV B.Tech Odd Semester | Y23 Batch**  
**Guide:** Dr. T CHITHRAKUMAR (Emp. ID: 8806)

---

## Project Overview

An AI-powered camera-trap wildlife monitoring and species detection system featuring a modular architecture:
- **Hierarchical Detection Engine**:
  - **Tier 1 (Custom Wildlife YOLO)**: High-confidence detection & bounding boxes for targeted species (`buffalo`, `elephant`, `rhino`, `zebra`).
  - **Tier 2 (Safety & Intruder Detection)**: Detects persons in the field and labels them as `human` with an orange warning alert HUD.
  - **Tier 3 (Deep 19-Class Classifier)**: EfficientNet-B0 with Test-Time Augmentation (TTA) and visual priors for forest species (`deer`, `bear`, `wolf`, `coyote`, `fox`, `raccoon`, etc.).
  - **Tier 4 (OOD / Rejection Gate)**: Unmatched scenes and empty background frames are explicitly labeled as `"not find"` without phantom bounding boxes.
- **Segregated Modular Architecture**:
  - `frontend/`: UI templates, styles, and client-side streaming player.
  - `backend/`: REST APIs, real-time detection pipelines, and classification logic.
  - `storage/`: Centralized model weights, SQLite detection database, and annotated captures.

---

## Segregated Architecture Structure

```
CP_project/
├── frontend/                          # Client-side UI
│   ├── templates/
│   │   └── index.html                 # Semantic HTML5 dashboard layout
│   └── static/
│       ├── css/
│       │   └── style.css              # Dark-mode conservation HUD styling
│       └── js/
│           └── app.js                 # Live image stream player, webcam & batch logic
│
├── backend/                           # Server-side API & logic
│   ├── app.py                         # Modular Flask server & REST API
│   ├── pipeline/
│   │   ├── detector.py                # Hierarchical multi-tier detection engine
│   │   └── megadetector_filter.py     # Empty-frame & degraded-mode filter
│   ├── classifier/
│   │   ├── model.py                   # EfficientNet-B0 species architecture
│   │   ├── dataset.py                 # Dataset loader with transforms
│   │   ├── train.py                   # Training pipeline with fine-tuning
│   │   └── evaluate.py                # 6 KPIs & statistical confidence evaluation
│   └── utils/
│       ├── metrics.py                 # KPI calculation utilities
│       └── logger.py                  # Structured Loguru logging
│
├── storage/                           # Centralized data & weights
│   ├── models/
│   │   ├── best_model.pth             # 19-class fine-tuned EfficientNet-B0 (98.03% acc)
│   │   ├── wildlife_yolo_custom.pt    # Custom 4-class wildlife YOLOv8
│   │   └── yolov8n.pt                 # COCO YOLOv8 for human & object detection
│   ├── database/
│   │   └── wildlife_detections.db     # SQLite event audit trail
│   ├── captures/                      # Annotated output images & exports
│   └── data/                          # Dataset splits (raw, processed, splits)
│
├── src/                               # Backward-compatibility layer
│   ├── dashboard/app.py               # Legacy proxy pointing to backend/app.py
│   ├── pipeline/                      # Symlinked/synced pipeline
│   ├── classifier/                    # Synced classifier
│   └── utils/                         # Synced utils
│
├── tests/                             # Pytest suite (37/37 passing)
│   ├── test_pipeline.py
│   ├── test_dataset.py
│   ├── test_metrics.py
│   └── test_negative.py               # Mandatory NT-1 to NT-5 negative tests
│
├── docs/                              # Engineering documentation
│   ├── D1_problem_charter.md          # Charter & ADR
│   ├── D2_baseline_reference.md       # Baseline KPI report
│   └── D3_longtail_design.md          # Long-tail design contract
│
├── scripts/                           # Utility & test automation scripts
│   ├── auto_loop_test.py              # Automated self-healing verification loop
│   ├── detect_image.py                # CLI single & batch image detection
│   ├── detect_video.py                # CLI video detection processor
│   └── live_camera_detection.py       # Standalone live camera CLI
│
└── evidence/                          # Baseline KPI results & data manifests
```

---

## Quick Start Commands

### 1. Launch the Modular Dashboard
```bash
# Direct modular backend:
python backend/app.py

# Or via backward-compatible proxy:
python src/dashboard/app.py
```
Open **`http://localhost:5000`** in your browser.

### 2. Run the Automated Self-Healing Verification Loop
```bash
python scripts/auto_loop_test.py
```
Verifies 100% detection accuracy across all target species (`buffalo`, `elephant`, `rhino`, `zebra`, `human`, `deer`, `wolf`, and blank `"not find"` scenes).

### 3. Run the Regression Test Suite
```bash
pytest tests/ -v
```
All 37 unit, integration, and NT-1 to NT-5 negative tests pass.

### 4. CLI Video & Image Detection
```bash
# Detect species in video footage:
python scripts/detect_video.py --video path/to/video.mp4 --output storage/captures/annotated.mp4

# Detect species on a single image:
python scripts/detect_image.py --image path/to/image.jpg --save
```

---

## Storage Optimization Summary

- **Removed Unused Checkpoints**: Deleted duplicate `models/last_model.pth` (~46.6 MB freed).
- **Pruned Cache**: Cleared compiled bytecode `__pycache__` and stale `.pytest_cache`.
- **Organized Storage Hierarchy**: Models, SQLite database, and runtime capture exports are cleanly segregated into `storage/`.
- **Zero Loss of Functionality**: 100% backward compatibility maintained for all scripts and tests.
