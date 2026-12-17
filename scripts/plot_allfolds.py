#!/usr/bin/env python3
"""Generate report-ready graphs and fold-aware descriptive tables from allfolds analysis."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',default='results_allfolds');p.add_argument('--out',default='final_figures');a=p.parse_args()
    src=Path(a.results);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cases=pd.read_csv(src/'paired_per_image_results.csv')
    folds=pd.read_csv(src/'fold_summary.csv')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for model,style in [('nnU-Net','o-'),('nnWNet','s-')]:
        x=folds[folds.model==model].sort_values('fold')
        ax.plot(x.fold,x.Dice_mean,style,lw=2,ms=7,label=model)
    ax.set(xticks=range(5),xlabel='Validation fold',ylabel='Mean Dice',title='Five-fold out-of-fold Dice performance')
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'figure_fold_dice.png',dpi=250);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    sizes=['Small','Medium','Large'];vals=[cases[cases.size_group==s].delta_Dice.to_numpy() for s in sizes]
    ax.boxplot(vals,tick_labels=[f'{s} (n={len(v)})' for s,v in zip(sizes,vals)],showfliers=True)
    ax.axhline(0,color='black',ls='--',lw=1)
    ax.set(xlabel='Ground-truth polyp area group',ylabel='Paired Dice difference (nnWNet − nnU-Net)',title='Paired performance varies across polyp sizes')
    fig.tight_layout();fig.savefig(out/'figure_size_delta_boxplot.png',dpi=250);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.hist(cases.delta_Dice,bins=42,edgecolor='black',alpha=.8)
    ax.axvline(0,color='black',ls='--',label='No difference')
    ax.axvline(cases.delta_Dice.mean(),color='tab:red',label=f'Mean ΔDice {cases.delta_Dice.mean():+.4f}')
    ax.set(xlabel='Paired Dice difference (nnWNet − nnU-Net)',ylabel='Number of images',title='Distribution of model-level improvements (n=1,000)')
    ax.legend();fig.tight_layout();fig.savefig(out/'figure_paired_dice_histogram.png',dpi=250);plt.close(fig)
    wins=[]
    for group in ['Overall','Small','Medium','Large']:
        part=cases if group=='Overall' else cases[cases.size_group==group]
        wins.append({'group':group,'n':len(part),'nnWNet_better':int((part.delta_Dice>1e-8).sum()),'nnUNet_better':int((part.delta_Dice< -1e-8).sum()),'ties':int((part.delta_Dice.abs()<=1e-8).sum()),'median_delta':part.delta_Dice.median(),'mean_delta':part.delta_Dice.mean()})
    pd.DataFrame(wins).to_csv(out/'wins_by_group.csv',index=False)
    print(pd.DataFrame(wins).round(5).to_string(index=False));print('Figure PNGs in',out.resolve())
if __name__=='__main__':main()