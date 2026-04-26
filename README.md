# BSSTA-Net: Burst-Aware Spatio-Temporal Action Detection

Core implementation for:

**Per-Token Temporal Mixture-of-Experts for Detecting Sub-Second Burst Actions in Sports Video**

This repository contains the essential files for BSSTA-Net:

- `bssta_core.py`: DACA, PT-MoE, BPA, and BSSTA core model modules
- `eval_per_regime.py`: per-regime mAP evaluation
- `train_reference.py`: compact training entry point
- `reported_results.csv`: manuscript-reported result summary
- `ground_truth_sample.json` and `predictions_sample.json`: annotation format examples

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run Training

```bash
python train_reference.py
```

The output will be saved to:

```text
outputs/
```

---

## Run Per-Regime Evaluation

```bash
python eval_per_regime.py \
  --ground-truth ground_truth_sample.json \
  --predictions predictions_sample.json \
  --iou-thr 0.5
```

Default duration regimes:

```text
Burst:     duration <= 8 frames
Execution: 9 <= duration <= 20 frames
Context:   duration > 20 frames
```

---

## Core Components

BSSTA-Net consists of three main modules:

1. **DACA**: Distractor-Aware Cross Attention
2. **PT-MoE**: Per-Token Temporal Mixture-of-Experts
3. **BPA**: Ball-Position-Aware auxiliary head

The core module accepts feature tensors of shape:

```text
[B, T, C, H, W]
```

and returns refined burst-aware features with the same shape.

---

## Data

Raw videos and original annotations from third-party datasets are not redistributed in this repository. Users should obtain datasets from their official providers and follow the corresponding licenses.

---

## Citation

```bibtex
@article{bssta,
  title={Per-Token Temporal Mixture-of-Experts for Detecting Sub-Second Burst Actions in Sports Video},
  author={Anonymous},
  journal={TBD},
  year={TBD}
}
```

---

## License

Apache-2.0
