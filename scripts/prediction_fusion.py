#!/usr/bin/env python3
"""Leakage-aware, fixed-rule prediction-level fusion for Kvasir-SEG OOF probabilities.

Inputs: 2 ZIPs of .npz/.npy per-case arrays; each archive has exactly one file
per case. Each array may be HxW foreground probabilities, or 2xHxW / HxWx2
(background, foreground). .npz supports `probabilities`, `softmax`, `probs`,
`arr_0` or exactly one array. Raw LOGITS ARE NOT SUPPORTED.

Three explicitly pre-specified methods: equal 0.5/0.5; scalar alpha for
nnWNet (default 0.65; sensitivity setting, NOT a fitted coefficient); and
confidence gate using |2p-1| (deterministic, no trained gate). No hyperparameters
are selected from these validation labels.

All comparisons are descriptive/exploratory. Use held-out calibration data
and independent test cases before claiming improvements for tuned parameters.
"""
import argparse,io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

KEYS=('probabilities','softmax','probs','arr_0')

def parse_archive(zpath):
    names={}
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if not n.lower().endswith(('.npz','.npy')):continue
            case=Path(n).stem
            if case in names:raise ValueError(f'Duplicate case {case} in {zpath}')
            names[case]=n
    if not names:raise ValueError(f'No .npz/.npy found in {zpath}')
    return names

def read_prob(z,entry):
    raw=z.read(entry)
    data=np.load(io.BytesIO(raw),allow_pickle=False)
    if isinstance(data,np.lib.npyio.NpzFile):
        with data:
            available=list(data.files)
            matches=[k for k in KEYS if k in available]
            if len(matches): arr=data[matches[0]]
            elif len(available)==1:arr=data[available[0]]
            else:raise ValueError(f'{entry}: unsupported keys {available}')
    else:arr=data
    arr=np.asarray(arr,dtype=np.float32)
    if arr.ndim==4 and arr.shape[0]==2 and arr.shape[1]==1:arr=arr[:,0]
    if arr.ndim==3 and arr.shape[0]==2:arr=arr[1]
    elif arr.ndim==3 and arr.shape[-1]==2:arr=arr[...,1]
    if arr.ndim!=2:raise ValueError(f'{entry}: expected HxW or two-class probabilities, received {arr.shape}')
    if not np.isfinite(arr).all() or arr.min() < -1e-5 or arr.max() > 1+1e-5:
        raise ValueError(f'{entry}: invalid probability range (raw logits must first be softmaxed)')
    return np.clip(arr,0,1)

def score(pred,gt):
    tp=np.logical_and(pred,gt).sum(); sp=pred.sum()+gt.sum()
    dice=2*tp/sp if sp else 1.
    union=np.logical_or(pred,gt).sum()
    iou=tp/union if union else 1.
    return dice,iou

def holm(pvals):
    a=np.asarray(pvals,dtype=float);res=np.full_like(a,np.nan)
    valid=np.flatnonzero(np.isfinite(a))
    if len(valid):
        ix=valid[np.argsort(a[valid])]
        res[ix]=np.maximum.accumulate(np.minimum(1,a[ix]*(len(ix)-np.arange(len(ix)))))
    return res

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-probs',required=True,help='ZIP of case-specific nnU-Net probability .npz/.npy')
    p.add_argument('--nnwnet-probs',required=True,help='ZIP of case-specific nnWNet probability .npz/.npy')
    p.add_argument('--paired',required=True,help='paired_per_image_results.csv with fold and case')
    p.add_argument('--gt-dir',required=True,help='Kvasir-SEG JPG ground truth directory')
    p.add_argument('--alpha',type=float,default=.65,help='Fixed nnWNet weight for scalar fusion, not trained (default 0.65)')
    p.add_argument('--gate-sharpness',type=float,default=5.,help='Fixed confidence-gate sharpness (default 5)')
    p.add_argument('--out',default='results_prediction_fusion')
    args=p.parse_args()
    if not 0<=args.alpha<=1 or not 0<=args.gate_sharpness<=50:raise ValueError('Invalid alpha/gate-sharpness')
    pair=pd.read_csv(args.paired)
    if pair.case.duplicated().any() or len(pair)!=1000:raise ValueError('Expect 1000 unique paired cases')
    expected=set(pair.case)
    maps={'nnU-Net':parse_archive(args.baseline_probs),'nnWNet':parse_archive(args.nnwnet_probs)}
    for model,mapping in maps.items():
        if set(mapping)!=expected:raise ValueError(f'{model}: missing {len(expected-set(mapping))}, extra {len(set(mapping)-expected)} cases')
    gt_dir=Path(args.gt_dir);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    with zipfile.ZipFile(args.baseline_probs) as bzip,zipfile.ZipFile(args.nnwnet_probs) as wzip:
        for idx,r in enumerate(pair.itertuples(index=False),1):
            gt_file=gt_dir/f'{r.case}.jpg'
            if not gt_file.exists():raise FileNotFoundError(gt_file)
            with Image.open(gt_file) as im: gt=np.asarray(im.convert('L'))>=127
            b=read_prob(bzip,maps['nnU-Net'][r.case]);w=read_prob(wzip,maps['nnWNet'][r.case])
            if b.shape!=gt.shape or w.shape!=gt.shape:
                raise ValueError(f'{r.case}: GT {gt.shape}, nnU-Net {b.shape}, nnWNet {w.shape}; check network-vs-original resolution before fusion')
            # For two-class softmax, strict foreground >0.5 matches argmax
            # with background chosen on an exact tie. Preflight validated against all PNG masks.
            base=(b>.5);wn=(w>.5)
            db,ib=score(base,gt);dw,iw=score(wn,gt)
            if abs(db-r.baseline_Dice)>1e-4 or abs(dw-r.nnwnet_Dice)>1e-4:
                raise ValueError(f'{r.case}: thresholded probabilities do not reproduce the supplied binary masks (Dice {db:.4f}/{dw:.4f} vs {r.baseline_Dice:.4f}/{r.nnwnet_Dice:.4f}). Verify probability alignment, class channel, and interpolation; do not trust fusion scores yet.')
            # Gate weights are per-pixel, confidence-driven, not learned.
            # Confidence = |2p-1|, same as max(class prob)-min(class prob).
            c_b=np.abs(2*b-1);c_w=np.abs(2*w-1)
            gate=1/(1+np.exp(-args.gate_sharpness*(c_w-c_b)))
            pred_prob={'equal':.5*b+.5*w,
                       'scalar_fixed':(1-args.alpha)*b+args.alpha*w,
                       'confidence_gate_fixed':(1-gate)*b+gate*w}
            rec={'case':r.case,'fold':int(r.fold),'size_group':r.size_group,
                 'nnU-Net_Dice':db,'nnWNet_Dice':dw,'nnU-Net_IoU':ib,'nnWNet_IoU':iw,
                 'mean_gate_to_nnWNet':float(gate.mean())}
            for method,probs in pred_prob.items():
                dice,iou=score(probs>.5,gt)
                rec[f'{method}_Dice']=dice;rec[f'{method}_IoU']=iou
            records.append(rec)
            if idx%200==0:print(f'Fused and validated {idx}/1000 cases',flush=True)
    df=pd.DataFrame(records);df.to_csv(out/'per_case_fusion.csv',index=False)
    summary=[];tests=[]
    for group in ['Overall','Small','Medium','Large']:
        s=df if group=='Overall' else df[df.size_group==group]
        for model in ['nnU-Net','nnWNet','equal','scalar_fixed','confidence_gate_fixed']:
            summary.append({'group':group,'model':model,'n':len(s),'Dice_mean':s[f'{model}_Dice'].mean(),'IoU_mean':s[f'{model}_IoU'].mean()})
        for model in ['equal','scalar_fixed','confidence_gate_fixed']:
            for metric in ['Dice','IoU']:
                d=s[f'{model}_{metric}']-s[f'nnWNet_{metric}']
                tests.append({'group':group,'method':model,'metric':metric,'n':len(s),'mean_delta_vs_nnWNet':d.mean(),'p_unadjusted':(float(wilcoxon(d).pvalue) if (np.abs(d)>1e-12).any() else np.nan)})
    summ=pd.DataFrame(summary);ts=pd.DataFrame(tests);ts['p_holm_24_tests']=holm(ts.p_unadjusted)
    summ.to_csv(out/'fusion_summary.csv',index=False);ts.to_csv(out/'fusion_vs_nnwnet_wilcoxon.csv',index=False)
    print('\nOVERALL PERFORMANCE\n',summ[summ.group=='Overall'].round(5).to_string(index=False))
    print('\nNOTE: scalar .65 and confidence gate k=5 are fixed demonstration settings, not optimized. No feature-level ALGF is being evaluated.')
    print('Wrote:',out.resolve())
if __name__=='__main__':main()