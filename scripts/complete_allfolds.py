#!/usr/bin/env python3
"""Augment 5-fold paired case CSV with HD95 computed from PNG masks + GT JPG.

Does not silently resize or infer missing masks. Uses old fold-0 HD95 boundary
convention (3x3 erosion and symmetric 95th percentile of all surface distances).
"""
import argparse, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

FOLD_PREFIX = {'nnU-Net':'nnUNetTrainer_200epochs__nnUNetPlans__2d',
               'nnWNet':'nnUNetTrainer_WNet2D__nnUNetPlans__2d'}

def hd95(pred, gt):
    if not pred.any() or not gt.any(): return np.nan
    st=np.ones((3,3),dtype=bool)
    a=pred & ~binary_erosion(pred,structure=st,border_value=0)
    b=gt & ~binary_erosion(gt,structure=st,border_value=0)
    d1=distance_transform_edt(~b)[a]
    d2=distance_transform_edt(~a)[b]
    return float(np.percentile(np.concatenate([d1,d2]),95))

def holm(ps):
    ps=np.asarray(ps,dtype=float); ix=np.argsort(ps); out=np.empty_like(ps)
    out[ix]=np.maximum.accumulate(np.minimum(1.0,ps[ix]*(len(ps)-np.arange(len(ps)))))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zip',required=True,help='All folds ZIP with nested model/fold/validation PNG files')
    ap.add_argument('--gt-dir',required=True,help='Original Kvasir-SEG JPG masks')
    ap.add_argument('--paired',required=True,help='paired_per_image_results.csv from analyze_allfolds.py')
    ap.add_argument('--out',default='results_allfolds_hd95')
    args=ap.parse_args(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    gt_dir=Path(args.gt_dir)
    df=pd.read_csv(args.paired)
    if len(df)!=1000 or df.case.duplicated().any() or df.fold.isna().any():
        raise ValueError('Expected exactly 1000 unique paired cases with fold IDs')
    records=[]
    with zipfile.ZipFile(args.zip) as z:
        present=set(z.namelist())
        for index,row in enumerate(df.itertuples(index=False),1):
            case=row.case; fold=int(row.fold)
            path=gt_dir/f'{case}.jpg'
            if not path.exists(): raise FileNotFoundError(path)
            with Image.open(path) as im: gt=np.asarray(im.convert('L'))>=127
            if not gt.any():raise ValueError(f'Unexpected empty GT for {case}')
            rec={'case':case,'fold':fold,'size_group':row.size_group,'area_fraction':row.area_fraction}
            for model in FOLD_PREFIX:
                member=f'{FOLD_PREFIX[model]}/fold_{fold}/validation/{case}.png'
                if member not in present:raise ValueError(f'Missing mask {member}')
                with Image.open(io.BytesIO(z.read(member))) as im: arr=np.asarray(im.convert('L'))
                if arr.shape!=gt.shape:raise ValueError(f'{case} {model}: dimensions {arr.shape} vs GT {gt.shape}')
                if not np.isin(np.unique(arr),[0,1]).all():raise ValueError(f'{case} {model}: binary PNG expected 0/1')
                pred=arr>0
                expected_n=int(row.baseline_empty if model=='nnU-Net' else row.nnwnet_empty)
                if (pred.sum()==0)!=bool(expected_n): raise ValueError(f'{case} {model}: empty-mask mismatch')
                dice=2*(pred&gt).sum()/(pred.sum()+gt.sum())
                expected_dice=row.baseline_Dice if model=='nnU-Net' else row.nnwnet_Dice
                if abs(dice-expected_dice)>1e-5:
                    raise ValueError(f'{case} {model}: Dice mismatch PNG {dice} vs summary {expected_dice}')
                rec[f'{model}_HD95_px']=hd95(pred,gt)
            rec['delta_HD95_px']=rec['nnWNet_HD95_px']-rec['nnU-Net_HD95_px']
            records.append(rec)
            if index%200==0:print(f'HD95 checked: {index}/1000 images',flush=True)
    results=pd.DataFrame(records);results.to_csv(out/'per_case_hd95.csv',index=False)
    summaries=[]; tests=[]
    for group in ['Overall','Small','Medium','Large']:
        sub=results if group=='Overall' else results[results.size_group==group]
        for model in FOLD_PREFIX:
            valid=sub[f'{model}_HD95_px'].dropna()
            summaries.append({'group':group,'model':model,'cases':len(sub),'HD95_valid_n':len(valid),'HD95_mean_px':valid.mean(),'HD95_median_px':valid.median()})
        vals=sub.delta_HD95_px.dropna()
        tests.append({'group':group,'paired_valid_n':len(vals),'mean_delta_px':vals.mean(),'median_delta_px':vals.median(),'p_unadjusted':wilcoxon(vals).pvalue if len(vals) else np.nan})
    ss=pd.DataFrame(summaries);ss.to_csv(out/'hd95_summary.csv',index=False)
    tt=pd.DataFrame(tests);tt['p_holm_within_hd95_family']=holm(tt.p_unadjusted.values);tt.to_csv(out/'hd95_paired_tests.csv',index=False)
    print('\nHD95 means across nonempty masks:\n',ss.round(4).to_string(index=False))
    print('\nPaired HD95 tests (only cases where both HD95 values exist):\n',tt.round(5).to_string(index=False))
    print('\nNOTE: HD95 correction above is across four HD95 tests only. For a single overall study-wide multiplicity family, recompute Holm over all tested metrics/groups.')
    print('Saved:',out.resolve())
if __name__=='__main__':main()