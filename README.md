# Polyp Segmentation: nnU-Net, nnWNet & Prediction-Level Fusion

**EBME/CSDS 463 — AI in Medical Imaging | Case Western Reserve University | Fall 2026**

**Authors:** Ankith Janumpally and Eva-Jessy Guech

A five-fold study of nnU-Net and nnWNet for polyp segmentation on the 1,000-image
[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) dataset, followed by a
comparison of three **prediction-level fusion** strategies: equal averaging,
fixed scalar weighting, and a deterministic pixelwise confidence gate.

> **Scope:** This repository contains the evaluation/fusion scripts and selected
> results provided with the project submission. It does **not** contain the
> dataset, original model training code/trainer patches, pretrained checkpoints,
> or exported softmax probability archives. See [Reproducibility](#reproducibility).

## Results

Five-fold, out-of-fold evaluation (1,000 paired validation cases):

| Method | Mean Dice ↑ | Mean IoU ↑ | Mean HD95 (pixels) ↓ |
| --- | ---: | ---: | ---: |
| nnU-Net | 0.8876 | 0.8289 | 53.44 |
| nnWNet | 0.8947 | 0.8365 | 52.28 |
| **Equal-weight fusion** | **0.9015** | **0.8461** | **46.59** |
| Scalar-weighted fusion | 0.8981 | 0.8413 | 50.49 |
| Confidence-gated fusion | 0.9015 | 0.8461 | 46.59 |

Equal-weight fusion improved Dice over nnWNet by +0.0069
(Holm-adjusted *p* = 0.000329, pooled paired case-level analysis).
The confidence gate did **not** measurably improve upon equal averaging.
The tests do not fully account for dependencies between cases within
training folds; these results do not establish clinical efficacy.

## Method

Both networks were trained on matched five-fold splits (800 training and 200
validation images per fold), using 200 epochs and the same nnU-Net v2 plans.

For each pixel, let `pU` and `pW` denote foreground probabilities:

- **Equal:** `p = 0.5 * pU + 0.5 * pW`
- **Scalar:** `p = 0.35 * pU + 0.65 * pW`
- **Confidence gate:** `c = abs(2 * p - 1)`, `wW = sigmoid(5 * (cW - cU))`,
  `p = (1 - wW) * pU + wW * pW`

Each fused map was converted to a binary mask using foreground probability `> 0.5`.
The scalar coefficient and gate sharpness were fixed exploratory settings,
**not trained or optimized** on ground-truth evaluation labels.

## Qualitative results

Our experiments showed both an ensemble rescue and a degradation case:

- **Rescue (large polyp):** nnWNet Dice 0.2366 → equal-weight fusion 0.7749; the standalone nnU-Net prediction reached 0.8106.
- **Degradation (small polyp):** nnWNet Dice 0.8940 → equal-weight fusion 0.0672 when an nnU-Net false-positive region influenced the ensemble.
- Equal fusion reduced nnWNet cases with Dice below 0.5 from 40 to 35, rescuing 12 but introducing 7 new cases below that cutoff.

Original qualitative PNG figures and the full PDF report are available in the downloadable project package, but are **not yet hosted in this GitHub repository**.

## Repository structure

```text
scripts/
  analyze_allfolds.py          # Five-fold paired overlap and size analysis
  complete_allfolds.py         # Standalone-model HD95 evaluation
  plot_allfolds.py             # Summary visualizations
  prediction_fusion.py         # Equal, scalar, and confidence-gated fusion
  fusion_hd95.py               # Fusion boundary analysis / paired statistics
  make_fusion_qualitative.py   # Segmentation examples
results/                       # Selected per-image and summary CSV files
figures/                       # Selected project-generated PNG figures
docs/evaluation_instructions.md  # Inputs, commands and output information
requirements.txt
```

## Reproducibility

Install analysis dependencies:

```bash
python -m pip install -r requirements.txt
```

The scripts require Kvasir-SEG images/masks, predictions and saved softmax
probabilities from independent nnU-Net/nnWNet training runs. They are **not**
self-contained model-training programs.

See [the evaluation README](docs/evaluation_instructions.md) for the original
script-by-script commands and expected input formats.

Original architecture and upstream code:

- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (used version 2.8.1)
- [nnWNet](https://github.com/Yanfeng-Zhou/nnWNet) (released 2D trainer;
  this repository does not redistribute the upstream nnWNet source)
- [Kvasir-SEG dataset](https://datasets.simula.no/kvasir-seg/)

The course report documents the trainer compatibility patch and notes that the
released nnWNet 2D global-mixing block uses PoolFormer-style average pooling,
rather than multihead self-attention.

## Contributors

- **Eva-Jessy Guech:** dataset preparation, training setup and matched
  five-fold model runs, inference probability exports, fusion study design,
  and report contributions.
- **Ankith Janumpally:** evaluation protocol, per-image metrics and statistical
  comparisons, implementation and evaluation of fusion rules, polyp-size and
  failure analyses, qualitative figures, and report contributions.
- **Both:** research design, interpretation, writing, and presentation.

## Citation and attribution

This is a **course research project** using established segmentation
architectures and ensemble techniques; it is not a claim to have invented
model averaging or a new trainable segmentation architecture.

Please cite the upstream nnU-Net, nnWNet, and Kvasir-SEG publications if
using their methods or dataset. Key upstream references are linked above; the full course report is part of the downloadable project archive.