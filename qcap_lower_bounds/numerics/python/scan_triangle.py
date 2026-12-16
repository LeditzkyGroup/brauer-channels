#!/usr/bin/env python3
"""Numerical Brauer-triangle scan. Writes data, not figures.

Default: full complex one-copy multistart optimization at every point, weighted
repetition optimization for 2<=n<=15 at every point, and the fixed rho14.
The mesh is refined around the one-copy zero. This is numerical evidence,
not a global optimality certificate. --quick reduces mesh sizes and starts.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, json, math, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq
from brauer_core import *
from dicke_brauer import DickeBrauer
ROOT=Path(__file__).resolve().parents[1]


def threshold_one(x0):
    """Center the scan on the zero of the first three mixed branches.

    The gain comparisons also include the conjugate-pair branch.
    """
    def g(nu):
        p,q,t=parameters(*ray_point(x0,nu))
        return max(one_copy_families(p,q)['branch_values'][1:4])
    return brentq(g,.1,.6,xtol=1e-12)


def _row_job(arg):
    ix,x0,nus,nmax,starts,weights=arg
    calc=DickeBrauer(); rows=[]
    for j,nu in enumerate(nus):
        f,b=ray_point(x0,float(nu));p,q,t=parameters(f,b)
        base=one_copy_families(p,q)
        if 1e-9<nu<1-1e-9 and starts>0:
            one=optimize_one_copy(p,q,starts=starts,seed=25097+1009*ix+j,baseline=base)
        else:
            one={**base,'family_value':base['value'],'improvement':0.,'starts':0}
        if weights:
            rep=optimize_repetition(p,q,n_max=nmax,refine=True)
        else:
            val,n,r=repetition_uniform_envelope(p,q,nmax)
            w=np.zeros(3);w[:r]=1/r
            rep={'value':val,'n':n,'weights':w}
        sym=calc.evaluate(p,q)
        rho=one['rho']
        row=dict(x0=float(x0),nu=float(nu),f=f,b=b,p=p,q=q,t=t,
                 one_copy=one['value'],one_family=int(one['family']),
                 complex_u=one['u'],family_envelope=base['value'],
                 unrestricted_improvement=one['improvement'],
                 repetition=rep['value'],repetition_n=rep['n'],
                 w0=float(rep['weights'][0]),w1=float(rep['weights'][1]),w2=float(rep['weights'][2]),
                 rho14=sym,gain_rep=rep['value']-one['value'],gain_rho14=sym-one['value'])
        for a in range(3):
            for bb in range(3):
                row[f'rho_re_{a}{bb}']=float(rho[a,bb].real)
                row[f'rho_im_{a}{bb}']=float(rho[a,bb].imag)
        rows.append(row)
    return rows


def save_csv(path,rows):
    with open(path,'w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def _boundary_job(arg):
    ix,x0,nmax,starts=arg
    nu1=threshold_one(float(x0));calc=DickeBrauer()
    memo={}
    def data(nu):
        k=float(nu)
        if k not in memo:
            p,q,t=parameters(*ray_point(x0,k))
            one=one_copy_families(p,q)
            rep=repetition_uniform_envelope(p,q,nmax)
            sy=calc.evaluate(p,q)
            memo[k]=(one['value'],rep,sy,p,q)
        return memo[k]
    def gap(nu,which):
        one,rep,sy,p,q=data(nu)
        return (rep[0] if which=='rep' else sy)-one
    # Broad exploration plus dense focus. Multiple positive components allowed.
    grid=np.unique(np.r_[np.linspace(.0001,.9999,41),
                        nu1+np.linspace(-.025,.004,35),
                        nu1+np.linspace(-.0015,.0015,25),nu1])
    grid=grid[(grid>0)&(grid<1)]
    result=[]
    for which in ('rep','rho14'):
        vals=np.array([gap(float(nu),which) for nu in grid])
        active=vals>1e-10
        js=np.flatnonzero(np.diff(np.r_[False,active,False].astype(int)))
        for lo,hi in zip(js[::2],js[1::2]):
            # The repetition envelope includes the pure-state value zero.
            # Root-find the positive-to-zero edge via its signed best mixed rate.
            def signed(nu):
                one,rep,sy,p,q=data(nu)
                if which=='rho14':return sy-one
                v=-np.inf
                for n in range(2,nmax+1):
                    for r in (2,3):
                        w=np.zeros(3);w[:r]=1/r
                        v=max(v,repetition_ci(n,w,p,q)/n)
                return v-one
            l=float(grid[max(0,lo-1)]);r=float(grid[lo])
            onset=brentq(signed,l,r,xtol=2e-11) if signed(l)<0 else l
            l=float(grid[hi-1]);r=float(grid[min(hi,len(grid)-1)])
            end=brentq(signed,l,r,xtol=2e-11) if signed(r)<0 else r
            mid=(onset+end)/2;p,q,t=parameters(*ray_point(x0,mid))
            fullone=optimize_one_copy(p,q,starts=max(starts,4),seed=90011+ix)
            fullrep=optimize_repetition(p,q,nmax,refine=True)
            sy=calc.evaluate(p,q)
            if (fullrep['value'] if which=='rep' else sy)-fullone['value']<=1e-10:
                raise ArithmeticError('An unrestricted one-copy check invalidated a band')
            f0,b0=ray_point(x0,onset);f1,b1=ray_point(x0,end)
            result.append(dict(code=which,x0=float(x0),nu_start=onset,nu_end=end,nu_one=nu1,
                f_start=f0,b_start=b0,f_end=f1,b_end=b1,
                midpoint_one=fullone['value'],midpoint_rep=fullrep['value'],midpoint_rho14=sy,
                midpoint_rep_n=fullrep['n'],midpoint_w0=fullrep['weights'][0],
                midpoint_w1=fullrep['weights'][1],midpoint_w2=fullrep['weights'][2],
                midpoint_one_improvement=fullone['improvement']))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--rays',type=int,default=65)
    ap.add_argument('--coarse-noise',type=int,default=35)
    ap.add_argument('--focus-noise',type=int,default=25)
    ap.add_argument('--n-max',type=int,default=15)
    ap.add_argument('--starts',type=int,default=2)
    ap.add_argument('--boundary-rays',type=int,default=161)
    ap.add_argument('--no-weight-refinement',action='store_true')
    ap.add_argument('--boundaries-only',action='store_true')
    ap.add_argument('--quick',action='store_true')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.quick:
        args.rays=17;args.coarse_noise=15;args.focus_noise=9;args.boundary_rays=31
        args.n_max=5;args.starts=1
    ts=time.time()
    if not args.boundaries_only:
        x0s=np.unique(np.r_[np.linspace(-1,1,args.rays),.25,-.6009265922696477,.9278727111307062])
        jobs=[]
        for ix,x0 in enumerate(x0s):
            th=threshold_one(float(x0))
            nus=np.unique(np.r_[np.linspace(0,1,args.coarse_noise),
                                th+np.linspace(-.045,.005,args.focus_noise),
                                th+np.linspace(-.0015,.0015,17),th])
            nus=nus[(nus>=0)&(nus<=1)]
            jobs.append((ix,float(x0),nus,args.n_max,args.starts,not args.no_weight_refinement))
        print(f'Triangle: {sum(len(j[2]) for j in jobs)} points, n_max={args.n_max}, starts={args.starts}',flush=True)
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,part in enumerate(pool.map(_row_job,jobs)):
                rows.extend(part)
                print(f'Triangle rays {i+1}/{len(jobs)} ({time.time()-ts:.1f}s)',flush=True)
                if (i+1)%8==0:save_csv(args.output/'triangle_scan.partial.csv',rows)
        save_csv(args.output/'triangle_scan.csv',rows)
        (args.output/'triangle_scan.partial.csv').unlink(missing_ok=True)
        print('Triangle complete',flush=True)
    else:
        with open(args.output/'triangle_scan.csv') as f:rows=list(csv.DictReader(f))
    x0s=np.unique(np.r_[np.linspace(-1,1,args.boundary_rays),.25,-.6009265922696477,.9278727111307062])
    bands=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(i,float(x),args.n_max,args.starts) for i,x in enumerate(x0s)]
        for i,part in enumerate(pool.map(_boundary_job,jobs)):
            bands.extend(part)
            if (i+1)%10==0:print(f'Boundary rays {i+1}/{len(jobs)} ({time.time()-ts:.1f}s)',flush=True)
    # Preserve the original coarse rows across repeated refinement runs.
    save_csv(args.output/'superadditivity_bands_coarse.csv',bands)
    summary={'coordinate_convention':'p=(12b-f-1)/10, q=(4f-3b-1)/10, t=(4-3*b-f)/10',
             'triangle_vertices':[[-1,0],[1,0],[1,1]],
             'n_max':args.n_max,'one_copy_random_starts_per_rank':args.starts,
             'weighted_repetition_refined_every_grid_point':not args.no_weight_refinement,
             'points':len(rows),'boundary_rays':len(x0s),'seconds':time.time()-ts,
             'max_unrestricted_one_copy_improvement':max(float(r['unrestricted_improvement']) for r in rows),
             'superadditivity_tolerance_bits_per_use':1e-9,
             'status':'Numerical search, not a certified global one-copy upper bound',
             'families':FAMILY_NAMES}
    for key in ['gain_rep','gain_rho14']:
        item=max(rows,key=lambda r:float(r[key]));summary['max_'+key]={k:float(item[k]) for k in ['x0','nu','f','b',key]}
    (args.output/'scan_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
