#!/usr/bin/env python3
"""Independent checks of both code evaluators, gradients, and stored witnesses."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,math,time,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'python'))
from brauer_core import *
from dicke_brauer import DickeBrauer,state14
import gl3_reference


def dense_repetition(n,w,p,q):
    D=3**n;r=3
    code=np.zeros((D,r),complex)
    for i in range(3):code[i*sum(3**j for j in range(n)),i]=math.sqrt(w[i])
    psi=code.T.reshape(-1);R=np.outer(psi,psi.conj())
    T=np.zeros((3,3,3,3),complex)
    for i in range(3):
        for j in range(3):
            A=np.zeros((3,3));A[i,j]=1;T[:,:,i,j]=channel(A,p,q)
    dims=[r]+[3]*n;A=R.reshape(dims+dims)
    for k in range(1,n+1):
        A=np.moveaxis(A,[k,k+n+1],[-2,-1]);A=np.einsum('abij,...ij->...ab',T,A)
        A=np.moveaxis(A,[-2,-1],[k,k+n+1])
    R=A.reshape(r*D,r*D)
    B=sum(R[a*D:(a+1)*D,a*D:(a+1)*D] for a in range(r))
    return (entropy(B)-entropy(R))/n


def main():
    ts=time.time();rng=np.random.default_rng(38501);checks=[]
    for f,b in [(-1,0),(1,0),(1,1),(.54,.7),(.8,.74)]:
        p,q,t=parameters(f,b)
        assert abs(p+q+3*t-1)<1e-14
        assert abs(p+3*q+t-f)<1e-14
        assert abs(p+(q+t)/3-b)<1e-14
        assert min(t-q,t+q,3*p+q+t)>-1e-14
    checks.append(dict(test='Brauer_coordinate_and_CPTP_checks',points=5))
    # Nonzero transpose coefficients are essential for this validation.
    for n in range(1,5):
        C=rng.normal(size=(n+1,2))+1j*rng.normal(size=(n+1,2));C/=np.linalg.norm(C)
        for x0,nu in [(-.6,.29),(.5,.27)]:
            p,q,t=parameters(*ray_point(x0,nu))
            poly=DickeBrauer(C).evaluate(p,q)
            dense=gl3_reference.dense_ci(C,lambda A:channel(A,p,q))
            diff=abs(poly-dense);assert diff<3e-10
            checks.append(dict(test='dicke_vs_dense_brauer',n=n,x0=x0,nu=nu,error=diff))
    for n in range(1,4):
        w=rng.dirichlet([1,1,1])
        p,q,t=parameters(.54,.7)
        fast=weighted_repetition(n,w,p,q);dense=dense_repetition(n,w,p,q)
        diff=abs(fast-dense);assert diff<3e-10
        checks.append(dict(test='weighted_repetition_vs_dense',n=n,weights=w.tolist(),error=diff))
    C=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3));C/=np.linalg.norm(C)
    p,q,t=parameters(.5,.7);v,g=one_copy_from_factor(C,p,q,True)
    direction=rng.normal(size=C.shape)+1j*rng.normal(size=C.shape);direction/=np.linalg.norm(direction)
    step=2e-6
    fd=(one_copy_from_factor(C+step*direction,p,q)-one_copy_from_factor(C-step*direction,p,q))/(2*step)
    analytic=np.vdot(g,direction).real;assert abs(fd-analytic)<2e-8
    checks.append(dict(test='one_copy_gradient',error=abs(fd-analytic)))
    C=state14();calc=DickeBrauer(C)
    for qd,target in [(.29106,2.687666612686177e-5),(.2911,2.378375672642335e-5)]:
        a=calc.evaluate(1-qd,0,True);err=abs(a['rate']-target)
        assert err<3e-10 and abs(a['output_trace']-1)<3e-10
        checks.append(dict(test='rho14_benchmark',q_depolarizing=qd,rate=a['rate'],error=err,
                           trace=a['output_trace']))
    for p,q in [(.7,-.1),(.7,.01)]:
        fast=calc.evaluate(p,q)
        slow=gl3_reference.ci(C,lambda A:channel(A,p,q))
        error=abs(fast-slow['rate']);assert error<3e-9
        checks.append(dict(test='rho14_vs_GL3_generators',p=p,q=q,rate=fast,error=error))
    for x0,nu in [(-.6009265922696477,.291658841057179),(.9278727111307062,.28676206964574075)]:
        p,q,t=parameters(*ray_point(x0,nu))
        rep=optimize_repetition(p,q,n_max=15);one=optimize_one_copy(p,q,starts=12)
        assert rep['value']-one['value']>5e-4
        checks.append(dict(test='brauer_repetition_witness',x0=x0,nu=nu,
                           repetition=rep['value'],one_copy=one['value'],n=rep['n'],
                           weights=rep['weights'].tolist()))
    report=dict(status='PASS',seconds=time.time()-ts,checks=checks,
                implementation='Python numerical tests')
    (ROOT/'results/validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
