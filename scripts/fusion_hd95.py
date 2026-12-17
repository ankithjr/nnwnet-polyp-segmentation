#!/usr/bin/env python3
"""Kvasir-SEG prediction-level fusion HD95, consistent with complete_allfolds.py.

Uses two verified nnU-Net/nnWNet OOF softmax ZIP archives; checks 0/1 PNG masks
exactly and original GT dimensions. Undefined HD95 for empty predicted masks.
Calculates HD95 with a 3x3 boundary erosion and symmetric 95th percentile of
both directional surface distances (pixels, no resizing). The parameters for
scalar and gate fusion are fixed, not calibrated using these evaluation cases.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

# Import the same model probability parsing code used by the validated fusion experiment.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prediction_fusion import parse_archive, read_prob, holm

PREFIX = {
    'nnU-Net': 'nnUNetTrainer_200epochs__nnUNetPlans__2d',
    'nnWNet': 'nnUNetTrainer_WNet2D__nnUNetPlans__2d',
}
METHODS = ['nnU-Net', 'nnWNet', 'equal', 'scalar_fixed', 'confidence_gate_fixed']


def hd95(pred, gt):
    if not pred.any() or not gt.any():
        return np.nan
    st = np.ones((3, 3), dtype=bool)
    a = pred & ~binary_erosion(pred, structure=st, border_value=0)
    b = gt & ~binary_erosion(gt, structure=st, border_value=0)
    d1 = distance_transform_edt(~b)[a]
    d2 = distance_transform_edt(~a)[b]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def score(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    den = pred.sum() + gt.sum()
    return (2 * tp / den if den else 1.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-probs', required=True)
    p.add_argument('--nnwnet-probs', required=True)
    p.add_argument('--mask-zip', required=True, help='Original 0/1 binary PNG predictions across 5 folds')
    p.add_argument('--paired', required=True, help='results_allfolds/paired_per_image_results.csv')
    p.add_argument('--fusion-csv', required=True, help='results_prediction_fusion/per_case_fusion.csv')
    p.add_argument('--gt-dir', required=True)
    p.add_argument('--alpha', type=float, default=.65)
    p.add_argument('--gate-sharpness', type=float, default=5.)
    p.add_argument('--out', default='results_fusion_hd95')
    p.add_argument('--expected-cases', type=int, default=1000)
    args = p.parse_args()
    if not 0 <= args.alpha <= 1 or not 0 <= args.gate_sharpness <= 50:
        raise ValueError('Invalid alpha or gate sharpness')

    paired = pd.read_csv(args.paired)
    fusion = pd.read_csv(args.fusion_csv)
    if len(paired) != args.expected_cases or paired.case.duplicated().any():
        raise ValueError('Paired CSV must have exactly the expected number of unique cases')
    if len(fusion) != args.expected_cases or fusion.case.duplicated().any():
        raise ValueError('Fusion CSV must have exactly the expected number of unique cases')
    expected = set(paired.case)
    if expected != set(fusion.case):
        raise ValueError('Paired and fusion CSV case IDs differ')
    fusion = fusion.set_index('case')
    bnames = parse_archive(args.baseline_probs)
    wnames = parse_archive(args.nnwnet_probs)
    for model, mapping in [('nnU-Net', bnames), ('nnWNet', wnames)]:
        if set(mapping) != expected:
            raise ValueError(f'{model} probability archive does not match paired CSV cases')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(args.baseline_probs) as bz, zipfile.ZipFile(args.nnwnet_probs) as wz, zipfile.ZipFile(args.mask_zip) as mz:
        mask_names = set(mz.namelist())
        for idx, row in enumerate(paired.itertuples(index=False), 1):
            case, fold = row.case, int(row.fold)
            with Image.open(Path(args.gt_dir) / f'{case}.jpg') as im:
                gt = np.asarray(im.convert('L')) >= 127
            if not gt.any():
                raise ValueError(f'{case}: ground truth is empty')
            b = read_prob(bz, bnames[case])
            w = read_prob(wz, wnames[case])
            if b.shape != w.shape or b.shape != gt.shape:
                raise ValueError(f'{case}: probability or GT dimensions mismatch')
            cb, cw = np.abs(2*b-1), np.abs(2*w-1)
            gate = 1 / (1+np.exp(-args.gate_sharpness*(cw-cb)))
            probabilities = {
                'nnU-Net': b,
                'nnWNet': w,
                'equal': .5*b + .5*w,
                'scalar_fixed': (1-args.alpha)*b + args.alpha*w,
                'confidence_gate_fixed': (1-gate)*b + gate*w,
            }
            preds = {k: v > .5 for k, v in probabilities.items()}
            # Fail fast if base predictions don't exactly match the original masks.
            for model in ['nnU-Net', 'nnWNet']:
                path = f'{PREFIX[model]}/fold_{fold}/validation/{case}.png'
                if path not in mask_names:
                    raise ValueError(f'Missing original mask {path}')
                with Image.open(io.BytesIO(mz.read(path))) as im:
                    orig = np.asarray(im) > 0
                if orig.shape != gt.shape or not np.array_equal(preds[model], orig):
                    raise ValueError(f'{case}: {model} softmax does not reproduce original binary PNG')
            recorded = fusion.loc[case]
            rec = {'case': case, 'fold': fold, 'size_group': row.size_group}
            for method in METHODS:
                actual_dice = score(preds[method], gt)
                if abs(actual_dice - recorded[f'{method}_Dice']) > 1e-5:
                    raise ValueError(f'{case}: {method} Dice does not match prior fusion CSV; settings or data changed')
                rec[f'{method}_HD95_px'] = hd95(preds[method], gt)
                rec[f'{method}_empty'] = int(not preds[method].any())
            records.append(rec)
            if idx % 200 == 0 or idx == args.expected_cases:
                print(f'Fusion HD95 checked: {idx}/{args.expected_cases}', flush=True)

    data = pd.DataFrame(records)
    data.to_csv(out / 'fusion_hd95_per_case.csv', index=False)
    summaries, tests = [], []
    # Prespecified comparison family: all 3 fusions vs both individual models,
    # plus confidence gate vs equal, across overall + each size group: 28 comparisons.
    comparisons = [(f, b) for f in METHODS[2:] for b in METHODS[:2]] + [('confidence_gate_fixed', 'equal')]
    for group in ['Overall', 'Small', 'Medium', 'Large']:
        sub = data if group == 'Overall' else data[data.size_group == group]
        for method in METHODS:
            vals = sub[f'{method}_HD95_px'].dropna()
            summaries.append({'group': group, 'model': method, 'cases': len(sub),
                              'HD95_valid_n': len(vals),
                              'empty_predictions': int(sub[f'{method}_empty'].sum()),
                              'HD95_mean_px': vals.mean(), 'HD95_median_px': vals.median()})
        for target, baseline in comparisons:
            x = sub[f'{target}_HD95_px']
            y = sub[f'{baseline}_HD95_px']
            delta = (x-y).dropna()
            pval = float(wilcoxon(delta).pvalue) if len(delta) and np.any(delta != 0) else 1.
            tests.append({'group': group, 'method': target, 'reference': baseline,
                          'paired_valid_n': len(delta), 'mean_delta_px': delta.mean(),
                          'median_delta_px': delta.median(), 'p_unadjusted': pval})
    summ = pd.DataFrame(summaries)
    tt = pd.DataFrame(tests)
    tt['p_holm_28_hd95_tests'] = holm(tt.p_unadjusted)
    summ.to_csv(out / 'fusion_hd95_summary.csv', index=False)
    tt.to_csv(out / 'fusion_hd95_paired_tests.csv', index=False)
    print('\nOVERALL HD95 (nonempty predictions, lower is better)')
    print(summ[summ.group == 'Overall'].round(4).to_string(index=False))
    print('\nOVERALL PAIRED HD95 COMPARISONS (both values finite)')
    print(tt[tt.group == 'Overall'].round(5).to_string(index=False))
    print('\nHD95 correction is across 28 HD95 comparisons only. Do not claim a study-wide'
          ' Holm correction including previous Dice/IoU tests without recomputing it.')
    print('Wrote:', out.resolve())


if __name__ == '__main__':
    main()