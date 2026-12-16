"""Resolve the extra complex one-copy branch and refine phase boundaries.

Writes a denser one-copy-only map independently from the expensive two-code
scan. Every saved one-copy result is at least the explicit family envelope.
A seeded unrestricted factor search is performed at all supplementary points.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,csv,json,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from brauer_core import *
ROOT=Path(__file__).resolve().parents[1]


def phase_point(arg):
    ix,x0,nu=arg
    f,b=ray_point(x0,nu);p,q,t=parameters(f,b)
    base=one_copy_families(p,q)
    if 1e-8<nu<1-1e-8:
        res=optimize_one_copy(p,q,starts=2,seed=9743+ix,baseline=base)
    else:res={**base,'improvement':0.}
    family=res['family'] if res['value']>1e-9 else 0
    out=dict(x0=x0,nu=nu,f=f,b=b,one_copy=res['value'],one_family=family,
             complex_u=res['u'],conjugate_epsilon=base['conjugate_epsilon'],
             family_envelope=base['value'],unrestricted_improvement=res['improvement'])
    for a in range(3):
        for bb in range(3):
            out[f'rho_re_{a}{bb}']=float(res['rho'][a,bb].real)
            out[f'rho_im_{a}{bb}']=float(res['rho'][a,bb].imag)
    return out


def main():
    ts=time.time();d=pd.read_csv(ROOT/'results/triangle_scan.csv')
    # Reclassify the unrestricted improvements on the edge using an explicit representative.
    for i,r in d[d.one_family==4].iterrows():
        val,eps,rho=optimize_conjugate_pair(r.p,r.q)
        if abs(val-r.one_copy)<2e-9:
            d.at[i,'one_family']=4;d.at[i,'conjugate_epsilon']=eps
            if val>r.one_copy:
                d.at[i,'one_copy']=val
                d.at[i,'gain_rep']=r.repetition-val;d.at[i,'gain_rho14']=r.rho14-val
        else:d.at[i,'one_family']=5
    d.to_csv(ROOT/'results/triangle_scan.csv',index=False)
    cols=['x0','nu','f','b','one_copy','one_family','complex_u','family_envelope','unrestricted_improvement']
    cols += [c for c in d.columns if c.startswith('rho_re_') or c.startswith('rho_im_')]
    base=d[cols].copy();base['conjugate_epsilon']=d.get('conjugate_epsilon',np.nan)
    # Dense active-region samples, including the circular-pair sliver next to the left edge.
    points=[]
    for x in np.linspace(-1,1,81):
        for nu in np.linspace(.20,.405,42):points.append((float(x),float(nu)))
    for delta in [0.,1e-8,3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3]:
        for nu in np.linspace(.3895,.397,41):points.append((-1+delta,float(nu)))
    print(f'Phase refinement: {len(points)} points',flush=True)
    extra=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[(i,x,nu) for i,(x,nu) in enumerate(points)]
        for i,r in enumerate(pool.map(phase_point,jobs)):
            extra.append(r)
            if (i+1)%500==0:print(i+1,time.time()-ts,flush=True)
    d2=pd.concat([base,pd.DataFrame(extra)],ignore_index=True)
    d2.loc[d2.one_copy<=1e-9,'one_family']=0
    d2=d2.drop_duplicates(subset=['f','b'])
    d2.to_csv(ROOT/'results/one_copy_phase.csv',index=False)
    print(d2.one_family.value_counts().to_dict(),flush=True)
    report={'phase_points':len(d2),'additional_points':len(extra),'seconds':time.time()-ts,
            'families':FAMILY_NAMES,'plot_zero_tolerance':1e-9,
            'maximum_unclassified_improvement':max([r['unrestricted_improvement'] for r in extra if r['one_family']==5]+[0.]),
            'status':'Numerical maximizers. No proof of global optimality.'}
    (ROOT/'results/phase_summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
