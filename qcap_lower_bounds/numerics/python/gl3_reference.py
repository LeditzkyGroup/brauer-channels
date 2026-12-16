#!/usr/bin/env python3
"""Independent numerical check of the Fourier + GL(3) algorithm.

This is a self-contained Python implementation.  It builds normalized
Gelfand--Tsetlin generators of GL(3) and is used to check the faster
evaluator in dicke_brauer.py.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.linalg import expm, logm, eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent


def partitions(n):
    return [(a,b,n-a-b) for a in range(n,-1,-1)
            for b in range(min(a,n-a),-1,-1) if 0<=n-a-b<=b]


def multiplicity(lam):
    n=sum(lam)
    num=math.factorial(n)
    for i in range(3):
        for j in range(i+1,3): num*=lam[i]-lam[j]+j-i
    den=math.prod(math.factorial(lam[i]+2-i) for i in range(3))
    return num//den


@lru_cache(None)
def generators(lam):
    a,b,c=lam
    pats=[(m1,m2,l) for m1 in range(b,a+1) for m2 in range(c,b+1)
          for l in range(m2,m1+1)]
    ix={p:i for i,p in enumerate(pats)}
    d=len(pats)
    E=np.zeros((3,3,d,d),complex)
    for j,(m1,m2,l) in enumerate(pats):
        E[0,0,j,j]=l
        E[1,1,j,j]=m1+m2-l
        E[2,2,j,j]=sum(lam)-m1-m2
        new=(m1,m2,l+1)
        if new in ix:
            E[0,1,ix[new],j]=math.sqrt((m1-l)*(l-m2+1))
        mids=[m1,m2]
        for k in range(2):
            raised=mids.copy(); raised[k]+=1
            new=(raised[0],raised[1],l)
            if new not in ix: continue
            li=mids[k]-k
            top=[a,b-1,c-2]
            other=mids[1-k]-(1-k)
            num=-math.prod(li-v for v in top)*(li-l+1)
            den=(li-other)*(li-other+1)
            val=num/den
            if val<-1e-12: raise ValueError((lam,pats[j],k,val))
            E[1,2,ix[new],j]=math.sqrt(max(0,val))
    E[1,0]=E[0,1].conj().T
    E[2,1]=E[1,2].conj().T
    E[0,2]=E[0,1]@E[1,2]-E[1,2]@E[0,1]
    E[2,0]=E[0,2].conj().T
    return E


def state():
    raw=np.loadtxt(ROOT/'rho14_coefficients.csv',delimiter=',',skiprows=1)
    V=np.column_stack([raw[:,1]+1j*raw[:,2],raw[:,3]+1j*raw[:,4]])
    Q,_=np.linalg.qr(V)
    return Q/np.sqrt(2)


def depol(q):
    return lambda X: (1-q)*X+(q/3)*np.trace(X)*np.eye(3)


def entropy(A):
    v=np.linalg.eigvalsh((A+A.conj().T)/2)
    if min(v)<-2e-10: raise ArithmeticError(f'Negative eigenvalue {min(v)}')
    v=v[v>0]
    return float(-v@np.log2(v))


def polar_logs(X):
    """X = U H, with log(U) skew-Hermitian and log(H) Hermitian.

    Work on exact coordinate components of X to preserve structural zeros.
    No perturbation is added to singular matrices.
    """
    nc, lab = connected_components(csr_matrix((abs(X)>0)|(abs(X.T)>0)), directed=False)
    A=np.zeros_like(X); B=np.zeros_like(X)
    for cc in range(nc):
        ix=np.flatnonzero(lab==cc)
        sub=X[np.ix_(ix,ix)]
        U,s,Vh=np.linalg.svd(sub)
        if min(s)<=1e-13*max(s):
            raise ValueError('The logarithm backend needs nonsingular node images')
        W=U@Vh
        aw=logm(W); aw=(aw-aw.conj().T)/2
        bh=(Vh.conj().T*np.log(s))@Vh
        A[np.ix_(ix,ix)]=aw
        B[np.ix_(ix,ix)]=(bh+bh.conj().T)/2
    if np.linalg.norm(expm(A)@expm(B)-X)>2e-11*max(1,np.linalg.norm(X)):
        raise ArithmeticError('Polar reconstruction failed')
    return A,B


def polar_rep(A,B,E):
    G=np.einsum('ab,abij->ij',A,E)
    H=np.einsum('ab,abij->ij',B,E)
    K=-1j*(G-G.conj().T)/2
    w,V=eigh(K)
    U=(V*np.exp(1j*w))@V.conj().T
    w,V=eigh((H+H.conj().T)/2)
    P=(V*np.exp(w))@V.conj().T
    return U@P


def ci(C,N,verbose=False):
    C=np.asarray(C,complex)
    n=C.shape[0]-1; r=C.shape[1]
    if abs(np.sum(abs(C)**2)-1)>1e-10: raise ValueError('C is not normalized')
    L=n+1
    if L%2==0: L+=1
    norms=np.sqrt([math.comb(n,w) for w in range(n+1)])
    alpha=np.fft.fft(C/norms[:,None],n=L,axis=0)/L
    phases=np.exp(2j*np.pi*np.arange(L)/L)
    phi=np.column_stack([np.ones(L),phases,np.zeros(L)])
    F=norms[:,None]*phases[None,:]**np.arange(n+1)[:,None]
    reconstruct=np.max(abs(F@alpha-C))
    if reconstruct>2e-12: raise AssertionError(reconstruct)
    pairs=[]
    for j in range(L):
        for k in range(j,L):
            X=N(np.outer(phi[j],phi[k].conj()))
            if np.linalg.cond(X)>1e12:
                raise ValueError('The logarithm backend needs invertible node images')
            A,B=polar_logs(X)
            coeff=np.outer(alpha[j],alpha[k].conj())
            pairs.append((j,k,A,B,coeff))
    # Identify invariant coordinate components using exact structural zeros.
    # This is only a sparse matrix operation on the supplied generators.
    active=np.any(np.abs(np.array([x[2] for x in pairs]))>0,axis=0) | np.any(np.abs(np.array([x[3] for x in pairs]))>0,axis=0)
    Btrace=0.; RBtrace=0.; SB=0.; SRB=0.; rows=[]
    for lam in partitions(n):
        E=generators(lam)
        adjacency=np.any(np.abs(E[active])>0,axis=0)
        ncomp,labels=connected_components(csr_matrix(adjacency|adjacency.T),directed=False)
        hsB=0.; hsRB=0.; trB=0.; trRB=0.; anti=0.
        for idxcomp in range(ncomp):
            ids=np.flatnonzero(labels==idxcomp); d=len(ids)
            small=E[:,:,ids,:][:,:,:,ids]
            R=np.zeros((r*d,r*d),complex)
            for j,k,A,Blog,coeff in pairs:
                Q=polar_rep(A,Blog,small)
                term=np.kron(coeff,Q)
                R+=term if j==k else term+term.conj().T
            anti=max(anti,float(np.linalg.norm(R-R.conj().T)))
            if anti>2e-9: raise ArithmeticError(f'Nonhermitian {anti}')
            R=(R+R.conj().T)/2
            B=sum(R[a*d:(a+1)*d,a*d:(a+1)*d] for a in range(r))
            hsB+=entropy(B); hsRB+=entropy(R)
            trB+=np.trace(B).real; trRB+=np.trace(R).real
        mult=multiplicity(lam)
        SB+=mult*hsB; SRB+=mult*hsRB
        Btrace+=mult*trB; RBtrace+=mult*trRB
        rows.append(dict(partition=str(lam),multiplicity=mult,
                         output_trace=mult*trB,joint_trace=mult*trRB,
                         ic=mult*(hsB-hsRB),coordinate_components=ncomp,
                         hermiticity_residual=anti))
        if verbose: print(lam,flush=True)
    if abs(Btrace-1)>2e-9 or abs(RBtrace-1)>2e-9:
        raise ArithmeticError((Btrace,RBtrace))
    return dict(rate=(SB-SRB)/n,total_ic=SB-SRB,output_entropy=SB,
                joint_entropy=SRB,output_trace=Btrace,joint_trace=RBtrace,
                fourier_reconstruction_error=float(reconstruct),sectors=rows)


def dense_ci(C,N):
    n=C.shape[0]-1; r=C.shape[1]; D=3**n
    basis=np.zeros((D,n+1),complex)
    import itertools
    for x in itertools.product(range(2),repeat=n):
        i=sum(x[k]*3**(n-1-k) for k in range(n))
        basis[i,sum(x)]=1/math.sqrt(math.comb(n,sum(x)))
    code=basis@C
    psi=code.T.reshape(-1)
    R=np.outer(psi,psi.conj())
    # Superoperator in row-index/column-index order.
    T=np.zeros((3,3,3,3),complex)
    for i in range(3):
        for j in range(3):
            X=np.zeros((3,3));X[i,j]=1
            T[:,:,i,j]=N(X)
    dims=[r]+[3]*n
    A=R.reshape(dims+dims)
    for k in range(1,n+1):
        A=np.moveaxis(A,[k,k+n+1],[-2,-1])
        A=np.einsum('abij,...ij->...ab',T,A)
        A=np.moveaxis(A,[-2,-1],[k,k+n+1])
    R=A.reshape(r*D,r*D)
    B=sum(R[a*D:(a+1)*D,a*D:(a+1)*D] for a in range(r))
    return (entropy(B)-entropy(R))/n


def validate_generators(n):
    worst=0.
    for lam in partitions(n):
        E=generators(lam); D=E.shape[-1]
        assert np.max(abs(sum(E[i,i] for i in range(3))-n*np.eye(D)))<1e-11
        for i,j,k,l in [(0,1,1,0),(1,2,2,1),(0,1,1,2),(0,2,2,0)]:
            target=(E[i,l] if j==k else 0)-(E[k,j] if l==i else 0)
            worst=max(worst,float(np.max(abs(E[i,j]@E[k,l]-E[k,l]@E[i,j]-target))))
    assert worst<1e-10
    assert sum(multiplicity(lam)*generators(lam).shape[-1] for lam in partitions(n))==3**n
    return worst


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true')
    args=p.parse_args(); out=ROOT/'results';out.mkdir(exist_ok=True)
    report=dict(implementation='Python implementation of the Fourier + GL(3) algorithm',tests=[])
    rng=np.random.default_rng(7251)
    for n in range(1,5):
        err=validate_generators(n)
        C=rng.normal(size=(n+1,2))+1j*rng.normal(size=(n+1,2))
        C/=np.linalg.norm(C)
        a=ci(C,depol(.23));b=dense_ci(C,depol(.23))
        delta=abs(a['rate']-b)
        assert delta<1e-10,(n,a['rate'],b)
        report['tests'].append(dict(n=n,gl3_rate=a['rate'],dense_rate=b,absolute_error=delta,
                                    generator_residual=err))
        print(f'n={n}: dense comparison error {delta:.3e}',flush=True)
    if args.full:
        C=state(); rows=[]
        for q,target in [(0.29106,2.687666612686177e-5),(0.2911,2.378375672642335e-5)]:
            start=time.perf_counter(); data=ci(C,depol(q))
            assert abs(data['rate']-target)<5e-10,(q,data['rate'],target)
            report['tests'].append(dict(q=q,rate=data['rate'],reference_rate=target,
                                       absolute_error=abs(data['rate']-target),
                                       seconds=time.perf_counter()-start,
                                       output_trace=data['output_trace'],joint_trace=data['joint_trace']))
            rows.append(dict(q=q,rate=data['rate'],output_trace=data['output_trace'],joint_trace=data['joint_trace']))
            (out/f'fourier_gl3_q_{q}.json').write_text(json.dumps(data,indent=2))
            print(f'q={q}: rate {data["rate"]:.14e}',flush=True)
        with (out/'fourier_gl3_benchmarks.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'python_validation.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__': main()
