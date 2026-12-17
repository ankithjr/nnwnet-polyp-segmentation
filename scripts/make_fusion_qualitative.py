#!/usr/bin/env python3
"""Generate two genuine Kvasir-SEG five-panel fusion qualitative figures.

Shows: original colonoscopy, ground truth, nnU-Net, nnWNet, equal fusion.
Uses the exact previously evaluated probabilities and 0.5 threshold.
"""
import argparse
import io
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CASES = [
    ('Fusion rescue (large polyp)', 'cju40jl7skiuo0817p0smlgg8'),
    ('Fusion degradation (small polyp)', 'cju76o55nymqd0871h31sph9w'),
]

def files_in_zip(path):
    with zipfile.ZipFile(path) as z:
        names = {Path(n).stem:n for n in z.namelist() if n.endswith('.npz')}
    return names

def read_foreground(z, entry):
    with np.load(io.BytesIO(z.read(entry)), allow_pickle=False) as data:
        a = np.asarray(data['probabilities'], dtype=np.float32)
    if a.ndim == 4 and a.shape[0] == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 3 or a.shape[0] != 2:
        raise ValueError(f'Unexpected array {a.shape}: {entry}')
    return a[1]

def dice(a, b):
    denominator=int(a.sum())+int(b.sum())
    return 2*int(np.logical_and(a,b).sum())/denominator if denominator else 1.0

def image_for(images, case):
    matches=[images/(case+ext) for ext in ('.jpg','.png','.jpeg','.JPG')]
    for f in matches:
        if f.is_file():
            with Image.open(f) as im: return np.asarray(im.convert('RGB'))
    raise FileNotFoundError(f'Original RGB image not found for {case} in {images}')

def panel(ax, rgb, mask=None, gt=None, title='', show_gt=False):
    ax.imshow(rgb)
    if mask is not None:
        overlay=np.zeros((*mask.shape,4),dtype=float)
        overlay[mask]=[1.0,0.12,0.15,0.40]
        ax.imshow(overlay)
    if show_gt and gt is not None and gt.any():
        ax.contour(gt.astype(float),levels=[0.5],colors=['#33e66b'],linewidths=1.4)
    ax.set_title(title,fontsize=11,fontweight='medium',pad=8)
    ax.axis('off')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline-probs',required=True)
    p.add_argument('--nnwnet-probs',required=True)
    p.add_argument('--images',required=True)
    p.add_argument('--gt-dir',required=True)
    p.add_argument('--out',default='final_fusion_qualitative')
    args=p.parse_args()
    images=Path(args.images); gt_dir=Path(args.gt_dir)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    bs=files_in_zip(args.baseline_probs);ws=files_in_zip(args.nnwnet_probs)
    with zipfile.ZipFile(args.baseline_probs) as bz,zipfile.ZipFile(args.nnwnet_probs) as wz:
        for label,case in CASES:
            if case not in bs or case not in ws: raise ValueError(f'{case} absent from an archive')
            rgb=image_for(images,case)
            with Image.open(gt_dir/f'{case}.jpg') as img:
                gt=np.asarray(img.convert('L'))>=127
            b=read_foreground(bz,bs[case]);w=read_foreground(wz,ws[case])
            if b.shape != gt.shape or w.shape != gt.shape or rgb.shape[:2]!=gt.shape:
                raise ValueError(f'{case}: dimension mismatch: {rgb.shape}, {gt.shape}, {b.shape}, {w.shape}')
            pb=b>0.5;pw=w>0.5;pf=(.5*b+.5*w)>0.5
            scores=[dice(pb,gt),dice(pw,gt),dice(pf,gt)]
            fig,axs=plt.subplots(1,5,figsize=(17,4.6),layout='constrained')
            panel(axs[0],rgb,title='Original image')
            panel(axs[1],rgb,gt,title='Ground truth')
            panel(axs[2],rgb,pb,gt,title=f'nnU-Net | Dice {scores[0]:.3f}',show_gt=True)
            panel(axs[3],rgb,pw,gt,title=f'nnWNet | Dice {scores[1]:.3f}',show_gt=True)
            panel(axs[4],rgb,pf,gt,title=f'Equal fusion | Dice {scores[2]:.3f}',show_gt=True)
            fig.suptitle(label,fontsize=15,fontweight='bold')
            fig.legend(handles=[Line2D([0],[0],color='#33e66b',lw=2,label='Ground-truth outline'),
                                Line2D([0],[0],color='#ee4545',lw=7,alpha=.5,label='Predicted region')],
                       loc='lower center',ncol=2,bbox_to_anchor=(.5,-.04),fontsize=10,frameon=False)
            name='fusion_rescue.png' if 'rescue' in label.lower() else 'fusion_degradation.png'
            fig.savefig(out/name,dpi=220,bbox_inches='tight',facecolor='white')
            plt.close(fig)
            print(f'{name}: {case}, Dice nnU-Net={scores[0]:.6f}, nnWNet={scores[1]:.6f}, equal={scores[2]:.6f}')
    print('Saved figures to:',out.resolve())

if __name__=='__main__':main()