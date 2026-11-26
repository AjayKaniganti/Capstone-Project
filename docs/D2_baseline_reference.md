# D2 — Reproducible Reference (O2): EfficientNet-B0 Species Classifier
## Baseline KPI Measurement Report Template

**Experiment:** `baseline_efficientnet_b0`  
**Date:** _(filled after first training run)_  
**Seed:** 42 | **Device:** CPU | **PyTorch:** 2.2.2 | **torchvision:** 2.17.2

---

## Model Configuration

```yaml
architecture:    efficientnet_b0
pretrained:      true (ImageNet IMAGENET1K_V1)
num_classes:     10
dropout:         0.3
freeze_phase:    epochs 1–5 (head only)
finetune_phase:  epochs 6–20 (full network, lr=0.0001)
optimizer:       Adam
lr_head:         0.001
lr_finetune:     0.0001
weight_decay:    1e-4
scheduler:       CosineAnnealingLR
```

---

## Dataset (AC-1, AC-3)

| Split | Images | Classes |
|-------|--------|---------|
| Train (70%) | — | 10 |
| Val (15%) | — | 10 |
| Independent Test (15%) | — | 10 |

> **AC-3 Note:** Independent test split reserved before O3 tuning begins. Never used in training or hyperparameter selection.

---

## KPI Baseline Results (to fill after training)

| KPI | Measure | Baseline Value | 95% CI | Method |
|-----|---------|---------------|--------|--------|
| KPI-1 | Rare species recall | — % | — | Bootstrap (n=1000) |
| KPI-2 | Empty-frame filter accuracy | — % | — | Filter report JSON |
| KPI-3 | Time saved (p95 latency) | — ms | — | 30+ trials monotonic clock |
| KPI-4 | Critical-scene failure rate | — % | — | Per-class analysis |
| KPI-5 | Cross-condition performance gap | — % | — | Max−min recall |
| KPI-6 | Inference latency p95 | — ms | — | Warm start, 30+ trials |

---

## Per-Class Recall (to fill)

| Class | Recall | Support |
|-------|--------|---------|
| coyote | — | — |
| deer | — | — |
| bobcat | — | — |
| raccoon | — | — |
| skunk | — | — |
| squirrel | — | — |
| rabbit | — | — |
| opossum | — | — |
| bird | — | — |
| empty | — | — |

---

## Independent Oracle Verification (FR-2)

**Oracle:** Class labels from Caltech Camera Traps ground-truth annotations (COCO JSON format).

**Verification command:**
```bash
python src/classifier/evaluate.py \
    --checkpoint models/best_model.pth \
    --split independent_test
```

**Expected output location:** `evidence/baseline/kpi_results.json`

---

## Reproducibility Instructions

```bash
# Clean environment
conda create -n wildguard python=3.11 -y
conda activate wildguard
pip install -r requirements.txt

# Reproduce O2
python scripts/download_dataset.py --use_placeholders --max_per_class 100
python scripts/prepare_data.py
python src/pipeline/megadetector_filter.py
python src/classifier/train.py --config experiments/baseline_config.yaml
python src/classifier/evaluate.py --checkpoint models/best_model.pth
```

One command (FR-7):
```bash
python scripts/run_full_pipeline.py
```

---

## Failure Log Template

| Run | Epoch Stopped | Val Accuracy | Failure Reason |
|-----|--------------|-------------|----------------|
| — | — | — | — |

---

## Resource Profile

| Resource | Value |
|----------|-------|
| Peak RAM | — MB |
| Training time | — min |
| Checkpoint size | — MB |
| Inference on CPU p50 | — ms |
| Inference on CPU p95 | — ms |
