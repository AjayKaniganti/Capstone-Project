# D1 — Problem Charter, Requirements & Architecture Decision Record
## Camera-Trap Species Detection for Wildlife Conservation
### CP1 Semester VII | Batch C2C-49 | AIML-27

---

## 1. Problem Statement (O1)

**Problem:** Conservationists deploying wildlife camera-traps worldwide collect millions of images annually. Studies indicate 50–90% of these images are empty frames (wind-triggered, false positives). Manual review is:
- **Time-consuming:** A reviewer processes ~240 images/hour → 15 seconds/image
- **Error-prone:** Fatigue degrades accuracy; rare species are frequently missed
- **Unscalable:** Caltech Camera Traps dataset alone has >243,000 images

**Source validation:** Microsoft CameraTraps / MegaDetector GitHub (https://github.com/microsoft/CameraTraps) confirms the problem: "camera traps generate more images than can be reviewed manually."

**Local deployment context:** KL University research station; beneficiaries are wildlife biology students and conservationists using camera-trap monitoring for regional biodiversity assessment. *(Stakeholder sign-off to be obtained at Gate 1 review.)*

---

## 2. Engineering Contract (O1 Gate 1)

| Item | Value |
|------|-------|
| System boundary | Closed: input = camera-trap images; output = species labels + dashboard |
| Evidence source | Caltech Camera Traps (LILA BC), CDLA-Permissive-1.0 |
| Independent test split | Reserved before O3 tuning (AC-3) |
| Resource envelope (AC-4) | CPU, PyTorch 2.2.2, EfficientNet-B0, MegaDetector v5a |
| Seed | 42 (all random operations) |
| Version control | Git + this repository |

---

## 3. Requirements Traceability

| FR/NFR | Description | Implementation |
|--------|-------------|----------------|
| FR-1 | Ingest Caltech Camera Traps | `scripts/download_dataset.py` + manifest |
| FR-2 | Reproduce species classifier | `src/classifier/train.py` + oracle |
| FR-3 | Long-tail subsystem (CP2) | `src/classifier/` (O3 placeholder) |
| FR-4 | Species counts | `src/dashboard/app.py` `/api/species` |
| FR-5 | Trends | `src/dashboard/app.py` `/api/trends` |
| FR-6 | Hotspots | `src/dashboard/app.py` `/api/hotspots` |
| FR-7 | Complete demonstrable result | `scripts/run_full_pipeline.py` |
| FR-8 | Degraded-mode detection | `src/pipeline/megadetector_filter.py` |
| NFR-1 | Performance KPIs | `src/classifier/evaluate.py` |
| NFR-2 | Negative tests | `tests/test_negative.py` |
| NFR-3 | Domain assurance | Geometry gate in `megadetector_filter.py` |
| NFR-4 | Evidence quality | Per-class + rare-class separate reporting |
| NFR-5 | Maintainability | pytest suite, YAML configs, Git |
| NFR-6 | Operability | Loguru logging, filter_report.json, dashboard health |

---

## 4. Architecture Decision Record (ADR-001)

**Decision:** Use EfficientNet-B0 as the O2 baseline classifier

**Context:** CPU-only compute; 10 species; 100 images/class

**Options considered:**

| Option | Params | Top-1 Acc (ImageNet) | CPU Inference (ms) | Decision |
|--------|--------|---------------------|--------------------|----------|
| EfficientNet-B0 | 5.3M | 77.1% | ~45ms | **Selected** |
| MobileNetV3-Small | 2.5M | 67.7% | ~15ms | Fallback |
| ResNet-50 | 25.6M | 76.1% | ~200ms | Too slow on CPU |
| YOLOv8-cls | 6.4M | 78.9% | ~80ms | Heavier on CPU |

**Rationale:** EfficientNet-B0 offers the best accuracy/speed trade-off for CPU. Specified in project charter (AC-4). ImageNet pretrained weights provide strong transfer learning base.

**Consequences:** Inference at p95 ~200ms on CPU (acceptable; well below 15,000ms human baseline).

---

## 5. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Dataset not downloadable (network) | Medium | High | Synthetic placeholder mode |
| CPU training too slow | High | Medium | Subset (100 images/class), 20 epochs max |
| MegaDetector weights unavailable | Medium | Medium | Statistical heuristic fallback |
| Long-tail rare species missed | High | High | O3 augmentation (CP2) |
| Independent test leakage | Low | High | Reserved split before any tuning |
| Geometry inconsistency in raw data | Medium | Medium | NFR-3 gate in pipeline |

---

## 6. Source-to-Claim Map (FR-1 provenance)

| Claim | Source | Evidence |
|-------|--------|----------|
| "50–90% images are empty" | Swanson et al. 2016, LILA BC docs | `evidence/data_manifest.json` |
| "EfficientNet-B0 is state-of-art for efficiency" | Tan & Le 2019 (EfficientNet paper) | ADR-001 |
| "MegaDetector achieves >97% animal recall" | Beery et al. 2019 | Referenced in pipeline |
| "15s manual review per image" | Norouzzadeh et al. 2018 | KPI-3 baseline |
