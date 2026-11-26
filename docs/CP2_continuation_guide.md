# CP1 → CP2 Continuation Guide
## Where to Continue After CP1

**Last completed:** CP1 — O1 (Problem Charter) + O2 (EfficientNet-B0 Baseline)

---

## State at End of CP1

| Item | Status | Location |
|------|--------|----------|
| Project structure | ✅ Created | `CP_project/` |
| Data pipeline (MegaDetector) | ✅ Implemented | `src/pipeline/megadetector_filter.py` |
| EfficientNet-B0 classifier | ✅ Implemented | `src/classifier/` |
| Training script | ✅ Implemented | `src/classifier/train.py` |
| Evaluation (all 6 KPIs) | ✅ Implemented | `src/classifier/evaluate.py` |
| Flask dashboard (prototype) | ✅ Implemented | `src/dashboard/app.py` |
| Negative tests NT-1 → NT-5 | ✅ Implemented | `tests/test_negative.py` |
| Unit tests | ✅ Implemented | `tests/` |
| Documentation D1-D3 | ✅ Written | `docs/` |
| Actual training run | ⬜ Run locally | See commands below |
| KPI values populated | ⬜ After training | `evidence/baseline/kpi_results.json` |

---

## Commands to Finish CP1 Training (run locally)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create synthetic dataset
python scripts/download_dataset.py --use_placeholders --max_per_class 100

# 3. Prepare splits
python scripts/prepare_data.py

# 4. Run pipeline + negative tests
python scripts/run_full_pipeline.py --fast

# 5. Train baseline (slower — allows CPU overnight)
python src/classifier/train.py --config experiments/baseline_config.yaml

# 6. Evaluate and generate KPI evidence
python src/classifier/evaluate.py --checkpoint models/best_model.pth

# 7. Launch dashboard
python src/dashboard/app.py
```

---

## CP2 O3 TODO (Semester VIII)

1. **O3 Implementation:**
   - Create `src/classifier/augmentation.py` (class-conditional augmentation)
   - Create `src/classifier/focal_loss.py`
   - Create `src/classifier/train_longtail.py`
   - Create `experiments/longtail_config.yaml`

2. **O4 Dashboard Enhancement:**
   - Add Leaflet.js map for wildlife hotspots
   - Add Chart.js population trends
   - Add image upload + live inference endpoint (`POST /api/infer`)
   - Add telemetry / health metrics

3. **O5 Acceptance Validation:**
   - Execute AC-1 to AC-4 formally
   - Obtain independent domain reviewer sign-off
   - Produce final validation report (D7)

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `experiments/baseline_config.yaml` | O2 config — do NOT change after Gate 2 |
| `data/splits/independent_test/` | AC-3 — do NOT touch until O5 |
| `evidence/data_manifest.json` | FR-1 provenance |
| `evidence/baseline/kpi_results.json` | O2 KPI baseline (compare O3 against this) |
| `evidence/negative_tests/` | NT-1 to NT-5 evidence JSON files |
| `docs/D1_problem_charter.md` | O1 engineering contract |
| `docs/D2_baseline_reference.md` | O2 baseline documentation |
| `docs/D3_longtail_design.md` | O3 design plan for CP2 |

---

## Git Workflow

```bash
git init
git add .
git commit -m "CP1: O1+O2 — MegaDetector pipeline + EfficientNet-B0 baseline"
git tag cp1-gate2

# Start CP2 on a new branch
git checkout -b cp2-o3-longtail
```
