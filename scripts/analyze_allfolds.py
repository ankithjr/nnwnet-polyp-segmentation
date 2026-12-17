#!/usr/bin/env python3
"""Analyze 5-fold nnUNet/nnWNet validation export using embedded nnU-Net metrics.
Dice/IoU are directly from summary.json; HD95 requires original ground-truth images.
No model fitting or selection is performed here.
"""
import argparse, zipfile, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOW, HIGH = .076958, .166871

def holm(pvals):
    a=np.array(pvals, dtype=float); result=np.full(len(a), np.nan)
    valid=np.where(np.isfinite(a))[0]
    if not len(valid):return result
    order=valid[np.argsort(a[valid])]; m=len(order)
    result[order]=np.minimum(1.,np.maximum.accumulate(a[order]*(m-np.arange(m))))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--zip', required=True);p.add_argument('--areas',required=True);p.add_argument('--out',default='allfolds_results');args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    areas=pd.read_csv(args.areas); expected_cols={'case','foreground_pixels','image_pixels','area_fraction'}
    if not expected_cols.issubset(areas.columns) or len(areas)!=1000 or areas.case.duplicated().any():raise ValueError('Area CSV must contain 1000 unique cases and original size columns')
    areas['size_group']=pd.cut(areas.area_fraction,[-np.inf,LOW,HIGH,np.inf],labels=['Small','Medium','Large']).astype(str)
    rows=[]; maskcases={};summarycases={}
    with zipfile.ZipFile(args.zip) as z:
        for n in z.namelist():
            if not n.endswith('/summary.json'):continue
            parts=n.split('/')
            if len(parts)!=4 or parts[2]!='validation':continue
            trainer,fold_dir=parts[0],parts[1]
            if 'WNet2D' in trainer:model='nnWNet'
            elif '200epochs' in trainer:model='nnU-Net'
            else:raise ValueError(f'Unrecognized trainer: {trainer}')
            fold=int(re.fullmatch(r'fold_(\d+)',fold_dir).group(1))
            d=json.loads(z.read(n)); key=(model,fold);summ=set()
            for entry in d['metric_per_case']:
                case=Path(entry['prediction_file']).stem
                if case in summ:raise ValueError(f'Duplicate case in summary {key}: {case}')
                summ.add(case)
                m=entry['metrics']['1'];rows.append(dict(case=case,model=model,fold=fold,Dice=float(m['Dice']),IoU=float(m['IoU']),n_ref=int(m['n_ref']),n_pred=int(m['n_pred'])))
            pngs={Path(x).stem for x in z.namelist() if x.startswith('/'.join(parts[:3])+'/') and x.endswith('.png')}
            if summ!=pngs:raise ValueError(f'Summary vs PNG case mismatch in {key}')
            if len(summ)!=200:raise ValueError(f'Expected 200 cases in {key}, got {len(summ)}')
            maskcases[key]=pngs;summarycases[key]=summ
    expected={(model,fold) for model in ('nnU-Net','nnWNet') for fold in range(5)}
    if set(maskcases)!=expected:raise ValueError(f'Unexpected/missing model folds: {expected-set(maskcases)}')
    df=pd.DataFrame(rows).merge(areas,on='case',how='left',validate='many_to_one')
    if df.area_fraction.isna().any():raise ValueError('Prediction missing size data')
    if not (df.n_ref==df.foreground_pixels).all():raise ValueError('Reference pixels do not match area CSV')
    for model in ('nnU-Net','nnWNet'):
        x=df[df.model==model]
        if len(x)!=1000 or x.case.duplicated().any() or set(x.case)!=set(areas.case):raise ValueError(f'Not exactly one validation prediction per original case for {model}')
    pairing=df.pivot(index='case',columns='model',values=['Dice','IoU','fold','n_pred'])
    if not np.array_equal(pairing['fold']['nnU-Net'].to_numpy(),pairing['fold']['nnWNet'].to_numpy()):raise ValueError('Fold assignment differs between models')
    pairs=pd.DataFrame({'case':pairing.index, 'fold':pairing['fold']['nnU-Net'].to_numpy().astype(int),
                        'baseline_Dice':pairing['Dice']['nnU-Net'].to_numpy(), 'nnwnet_Dice':pairing['Dice']['nnWNet'].to_numpy(),
                        'baseline_IoU':pairing['IoU']['nnU-Net'].to_numpy(), 'nnwnet_IoU':pairing['IoU']['nnWNet'].to_numpy(),
                        'baseline_empty':(pairing['n_pred']['nnU-Net'].to_numpy()==0),
                        'nnwnet_empty':(pairing['n_pred']['nnWNet'].to_numpy()==0)})
    pairs=pairs.merge(areas[['case','area_fraction','size_group']],on='case',validate='one_to_one')
    pairs['delta_Dice']=pairs.nnwnet_Dice-pairs.baseline_Dice; pairs['delta_IoU']=pairs.nnwnet_IoU-pairs.baseline_IoU
    df.to_csv(out/'all_per_image_results.csv',index=False);pairs.to_csv(out/'paired_per_image_results.csv',index=False)
    summ=[]
    for group in ['Overall','Small','Medium','Large']:
        for model in ['nnU-Net','nnWNet']:
            sub=df[df.model==model];sub=sub if group=='Overall' else sub[sub.size_group==group]
            summ.append({'model':model,'group':group,'n':len(sub),'Dice_mean':sub.Dice.mean(),'IoU_mean':sub.IoU.mean(),'empty_predictions':int((sub.n_pred==0).sum())})
    ss=pd.DataFrame(summ);ss.to_csv(out/'size_summary.csv',index=False)
    folds=df.groupby(['model','fold'],as_index=False).agg(n=('case','count'),Dice_mean=('Dice','mean'),IoU_mean=('IoU','mean'),empty_predictions=('n_pred',lambda x:int((x==0).sum())))
    folds.to_csv(out/'fold_summary.csv',index=False)
    tests=[]
    for group in ['Overall','Small','Medium','Large']:
        groupdf=pairs if group=='Overall' else pairs[pairs.size_group==group]
        for metric in ['Dice','IoU']:
            delta=groupdf['delta_'+metric].to_numpy();res=wilcoxon(delta,alternative='two-sided')
            tests.append({'group':group,'metric':metric,'n':len(delta),'mean_delta':delta.mean(),'median_delta':np.median(delta),'nnwnet_wins':int((delta>1e-8).sum()),'baseline_wins':int((delta<-1e-8).sum()),'ties':int((abs(delta)<=1e-8).sum()),'p_unadjusted':float(res.pvalue)})
    tests=pd.DataFrame(tests);tests['p_holm']=holm(tests.p_unadjusted.to_numpy());tests.to_csv(out/'paired_comparisons.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.5,5)); ax.hist(pairs.delta_Dice,bins=40,edgecolor='black');ax.axvline(0,ls='--',label='Equal performance');ax.axvline(pairs.delta_Dice.mean(),label=f'Mean {pairs.delta_Dice.mean():+.4f}');ax.set(xlabel='Paired Dice difference (nnWNet - nnU-Net)',ylabel='Cases',title='Kvasir-SEG: Out-of-fold paired Dice differences (n=1,000)');ax.legend();fig.tight_layout();fig.savefig(out/'paired_dice_distribution.png',dpi=220);plt.close(fig)
    print('Verified: 1000 unique, matched out-of-fold predictions PER model; 200 per fold')
    print('Frozen thresholds: 7.6958%, 16.6871%')
    print('\nOVERALL AND SIZE SUMMARY\n'+ss.round(5).to_string(index=False))
    print('\nPER-FOLD\n'+folds.round(5).to_string(index=False))
    print('\nPAIRED COMPARISONS (Holm over 8 tests; Dice, IoU x 4 groups)\n'+tests.round(6).to_string(index=False))
    print('\nHD95 not computed: original GT masks not included in attached ZIP. Probability-level fusion cannot be computed from binary PNGs.')
    print('Wrote:',out.resolve())
if __name__=='__main__':main()