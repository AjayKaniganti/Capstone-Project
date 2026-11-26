# D3 — Differentiating Contribution (O3): Long-Tail Rare Species
## Design Rationale & Implementation Plan (CP2 Semester VIII)

> **Status:** Design phase (CP1). Implementation in CP2 O3.  
> **Gate:** This document is the O3 design contract — it must be approved at CP1 Gate 2.

---

## Problem: Long-Tail Distribution in Camera-Trap Datasets

Camera-trap datasets are inherently long-tailed:
- Common species (deer, coyote): 100s to 1000s of images
- Rare species (bobcat, rare birds): 10–50 images
- **Consequence:** Standard classifiers learn to predict the majority class, achieving good aggregate accuracy but near-zero recall on rare species.

**Charter KPI-1 target:** Rare-species recall ≥ O2 Baseline + 3 percentage points.

---

## O3 Technical Approach (to be implemented in CP2)

### Strategy Comparison

| Method | Mechanism | Strength | Weakness |
|--------|-----------|----------|---------|
| **Class-balanced oversampling (SMOTE)** | Synthesize rare samples | Simple | May overfit small classes |
| **Mixup augmentation** | Blend images + labels | Robust | May confuse species |
| **Focal Loss** | Down-weight easy samples | No data duplication | Sensitive to γ hyperparameter |
| **Class-conditional augmentation** | Heavy augment only rare classes | Targeted | Complex pipeline |
| **CutMix** | Paste patches between images | Strong regularisation | Implementation effort |

**Selected O3 approach:** Class-conditional augmentation + Focal Loss (best empirical results on long-tail benchmarks for wildlife data).

---

## O3 Implementation Checklist (CP2 O3)

- [ ] `src/classifier/augmentation.py` — heavy augment pipeline for rare classes
- [ ] `src/classifier/focal_loss.py` — Focal Loss implementation
- [ ] `src/classifier/train_longtail.py` — O3 training script
- [ ] `experiments/longtail_config.yaml` — O3 experiment config
- [ ] `tests/test_longtail.py` — isolated tests for O3 subsystem
- [ ] Evidence: ablation table (class-aug vs focal loss vs combined)
- [ ] Evidence: same independent test partition as O2 (no data leakage)

---

## Evidence Plan (AC-1, AC-3, NFR-4)

```
O3 Evaluation Protocol:
1. Use SAME independent_test split as O2 (data/splits/independent_test)
2. Same resource envelope (AC-4): CPU, PyTorch 2.2.2, EfficientNet-B0
3. Report KPI-1 (rare recall) separately for each rare class
4. Report 95% CI via bootstrap (n=1000)
5. Ablation: measure each component independently
6. Negative: verify NT-1 fixture still handled in degraded mode
```

---

## Fallback Path

If the full Caltech dataset is infeasible on CPU:
- Use representative 10-class subset (current approach)
- Preserve scene diversity and independent split
- Document as approved reduced scope (preserves O2, O3, O4, O5)
