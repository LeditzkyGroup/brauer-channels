"""Refine the three positive-gain bands found by the full-triangle scan.

The weight-optimized grid is checked against the explicit uniform-support
candidate envelope. Its smooth boundaries use that envelope and are checked
with unrestricted one-copy and weight optimization at every midpoint.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from brauer_core import *
from dicke_brauer import DickeBrauer
from scan_triangle import threshold_one
ROOT=Path(__file__).resolve().parents[1]


def _work(args):
    ix,which,x=args;T=DickeBrauer();th=threshold_one(x)
    def evaluated(nu):
        p,q,t=parameters(*ray_point(x,float(nu)))
        if which=='rho14':value=T.evaluate(p,q)
        else:
            value=-np.inf
            for n in range(2,16):
                for r in (2,3):
                    w=np.zeros(3);w[:r]=1/r
                    value=max(value,repetition_ci(n,w,p,q)/n)
        return value,p,q
    def gap(nu):
        value,p,q=evaluated(nu)
        return value-one_copy_families(p,q)['value']
    before=th-.02;after=th+.02
    if gap(th)<=1e-12:return None
    start=brentq(gap,before,th,xtol=1e-12)
    end=brentq(lambda nu:evaluated(nu)[0],th,after,xtol=1e-12)
    mid=(start+end)/2;p,q,t=parameters(*ray_point(x,mid))
    one=optimize_one_copy(p,q,starts=6,seed=91533+ix)
    rep=optimize_repetition(p,q,15)
    sy=T.evaluate(p,q)
    gain=(rep['value'] if which=='rep' else sy)-one['value']
    if gain<-1e-10:raise ArithmeticError('Refined point invalidated by unrestricted search')
    f0,b0=ray_point(x,start);f1,b1=ray_point(x,end)
    return dict(code=which,x0=x,nu_start=start,nu_end=end,nu_one=th,
                f_start=f0,b_start=b0,f_end=f1,b_end=b1,
                midpoint_one=one['value'],midpoint_rep=rep['value'],midpoint_rho14=sy,
                midpoint_rep_n=rep['n'],midpoint_w0=rep['weights'][0],
                midpoint_w1=rep['weights'][1],midpoint_w2=rep['weights'][2],
                midpoint_one_improvement=one['improvement'])


def main():
    ts=time.time();T=DickeBrauer();tips={}
    for side,which,bracket,n,r in [
        ('rep_left_start','rep',(-.75,-.70),3,3),
        ('rep_left_end','rep',(-.47,-.42),3,2),
        ('rho14_start','rho14',(.1,.2),0,0),
        ('rho14_end','rho14',(.3,.4),0,0),
        ('rep_right_start','rep',(.76,.81),5,3),
        ('rep_right_end','rep',(.94,.97),3,3)]:
        def g(x):
            nu=threshold_one(x);p,q,t=parameters(*ray_point(x,nu))
            if which=='rho14':return T.evaluate(p,q)
            w=np.zeros(3);w[:r]=1/r
            return repetition_ci(n,w,p,q)/n
        x=brentq(g,*bracket,xtol=3e-11)
        nu=threshold_one(x);f,b=ray_point(x,nu)
        tips[side]=dict(x0=x,nu=nu,f=f,b=b)
        print(side,tips[side],flush=True)
    jobs=[]
    intervals=[('rep',tips['rep_left_start']['x0'],tips['rep_left_end']['x0'],81),
               ('rho14',tips['rho14_start']['x0'],tips['rho14_end']['x0'],81),
               ('rep',tips['rep_right_start']['x0'],tips['rep_right_end']['x0'],61)]
    for which,left,right,count in intervals:
        xs=np.linspace(left+1e-6,right-1e-6,count)
        if which=='rho14':xs=np.unique(np.r_[xs,.25])
        for x in xs:jobs.append((len(jobs),which,float(x)))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,row in enumerate(pool.map(_work,jobs)):
            if row is not None:rows.append(row)
            if (i+1)%40==0:print(i+1,time.time()-ts,flush=True)
    for key,tip in tips.items():
        which='rho14' if key.startswith('rho14') else 'rep'
        rows.append(dict(code=which,x0=tip['x0'],nu_start=tip['nu'],nu_end=tip['nu'],nu_one=tip['nu'],
                         f_start=tip['f'],b_start=tip['b'],f_end=tip['f'],b_end=tip['b']))
    refined=ROOT/'results/superadditivity_bands.csv'
    pd.DataFrame(rows).sort_values(['code','x0']).to_csv(refined,index=False)
    (ROOT/'results/band_endpoints.json').write_text(json.dumps(tips,indent=2))
    print('Region refinement finished',time.time()-ts,flush=True)

if __name__=='__main__':main()
