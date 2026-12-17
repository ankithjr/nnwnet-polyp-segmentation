# EBME 463 Project 2 — Ankith's evaluation and prediction-level fusion code

This is **Ankith's portion** of the final code submission. Eva-Jessy can place her dataset conversion, architecture, trainer patches, training, and inference/export code in a sibling `training/` folder and combine the README files.

## Included

- `scripts/analyze_allfolds.py`: five-fold paired Dice/IoU, polyp-size grouping, and paired analyses
- `scripts/complete_allfolds.py`: standalone-model HD95 (surface-distance based) using original predicted masks
- `scripts/plot_allfolds.py`: five-fold Dice and polyp-size comparison plots
- `scripts/prediction_fusion.py`: prediction-level equal-weight, fixed scalar (nnWNet 0.65), and per-pixel confidence-gated fusion (sharpness 5)
- `scripts/fusion_hd95.py`: fusion HD95 and paired comparisons; imports functions from `prediction_fusion.py`, so both must remain in `scripts/`
- `scripts/make_fusion_qualitative.py`: five-panel rescue/degradation visualization on Kvasir-SEG images
- `results/`: selected compact CSV outputs from the actual five-fold evaluation
- `figures/`: final illustrative figure outputs

These scripts are the actual provided/used evaluation code recovered from this project's working files, not newly invented replicas. Data archives and trained checkpoints are **not included**. The RGB colonoscopy images, ground-truth masks, prediction-mask ZIP, and both large softmax probability ZIPs are external inputs. No independent model training is performed by these scripts.

## Dependencies

```bash
python -m pip install -r requirements.txt
```

## Typical commands

Run from the package root, adjusting paths to your local datasets and predictions:

```bash
python scripts/analyze_allfolds.py --zip /path/to/p2_allfolds_masks.zip --areas /path/to/foreground_pixels.csv --out results_allfolds
python scripts/complete_allfolds.py --zip /path/to/p2_allfolds_masks.zip --gt-dir /path/to/Kvasir-SEG/masks --paired results_allfolds/paired_per_image_results.csv --out results_allfolds_hd95
python scripts/plot_allfolds.py --results results_allfolds --out figures_generated
python scripts/prediction_fusion.py --baseline-probs /path/to/p2_probs_nnunet.zip --nnwnet-probs /path/to/p2_probs_nnwnet.zip --paired results_allfolds/paired_per_image_results.csv --gt-dir /path/to/Kvasir-SEG/masks --out results_prediction_fusion
python scripts/fusion_hd95.py --baseline-probs /path/to/p2_probs_nnunet.zip --nnwnet-probs /path/to/p2_probs_nnwnet.zip --mask-zip /path/to/p2_allfolds_masks.zip --paired results_allfolds/paired_per_image_results.csv --fusion-csv results_prediction_fusion/per_case_fusion.csv --gt-dir /path/to/Kvasir-SEG/masks --out results_fusion_hd95
python scripts/make_fusion_qualitative.py --baseline-probs /path/to/p2_probs_nnunet.zip --nnwnet-probs /path/to/p2_probs_nnwnet.zip --images /path/to/Kvasir-SEG/images --gt-dir /path/to/Kvasir-SEG/masks --out qualitative_generated
```

## Methodological notes

All predictions are paired by case and validation fold. Ground-truth JPG masks are binarized at intensity 127. Original binary nnU-Net/nnWNet prediction PNGs use 0/1 values. Saved softmax arrays were verified to reproduce the models' original argmax predictions. Fusion masks classify foreground when fused foreground probability is strictly greater than 0.5.

The 0.65 nnWNet scalar coefficient and gate sharpness 5 are fixed exploratory settings, not trained/tuned weights. Confidence gating uses `abs(2*p-1)` for confidence and a sigmoid of 5 times nnWNet-minus-nnU-Net confidence to determine nnWNet's weight. This is **prediction-level** fusion; the proposed trainable feature-level ALGF network was **not implemented**.

Case-level paired Wilcoxon tests and Holm adjustments are exploratory and do not model between-fold training variability. HD95 in pixels is undefined when a predicted mask is empty; finite values are used in HD95 comparisons.

## Merge instructions for Eva-Jessy

1. Add her scripts (dataset conversion, baseline/nnWNet trainer compatibility patch, train and export commands) under `training/`.
2. Add the exact upstream nnWNet source repository link and commit/version. The nnWNet source itself was **not** redistributed in this ZIP; verify the source license before including it.
3. Confirm the paths for the softmax archives and final masks in the final combined README.
4. Zip the **combined** folder for the course upload. This evaluation ZIP alone does not contain the training implementation.