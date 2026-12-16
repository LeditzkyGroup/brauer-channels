"""Qutrit Brauer channels and coherent information, in bits per use.

The one-copy optimizer is numerical, not a certified global upper bound.
Coordinates: -1 <= f <= 1, 0 <= b <= (1+f)/2.
Phi(X) = p X + q X.T + t Tr(X) I, with
p=(12b-f-1)/10, q=(4f-3b-1)/10, t=(4-3*b-f)/10.
"""
from __future__ import annotations
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from numba import njit

FAMILY_NAMES = ['zero / pure', 'maximally mixed', 'rank-two real',
                'rank-two complex: circular + real', 'rank-two complex: conjugate pair', 'other mixed']


def parameters(f: float, b: float):
    if not (-1-1e-11 <= f <= 1+1e-11 and -1e-11 <= b <= (1+f)/2+1e-11):
        raise ValueError(f'Outside the CPTP triangle: {(f,b)}')
    return (12*b-f-1)/10, (4*f-3*b-1)/10, (4-3*b-f)/10


def ray_point(x0, nu):
    return 1-(1-x0)*nu, 1-nu


def channel(X, p, q):
    t=(1-p-q)/3
    return p*X+q*X.T+t*np.trace(X)*np.eye(3)


def h(eigenvalues):
    x=np.asarray(eigenvalues).real
    if x.min(initial=0)<-2e-9: raise ArithmeticError(f'Negative eigenvalue {x.min()}')
    x=x[x>0]
    return float(-x@np.log2(x))


def entropy(A):
    return h(np.linalg.eigvalsh((A+A.conj().T)/2))


def one_copy_from_factor(C, p, q, gradient=False):
    """Input CC*, trace-normalized, with 3-by-r C. Optional exact gradient."""
    C=np.asarray(C,complex)
    norm=np.linalg.norm(C)
    if C.ndim!=2 or C.shape[0]!=3 or not np.isfinite(norm) or norm==0:
        raise ValueError('C must be a finite nonzero 3-by-r matrix')
    C=C/norm
    r=C.shape[1]; psi=C.T.reshape(-1)
    rho=C@C.conj().T; t=(1-p-q)/3
    B=p*rho+q*rho.T+t*np.eye(3)
    P=np.outer(psi,psi.conj())
    T=P.reshape(r,3,r,3)
    R=p*P+q*T.transpose(0,3,2,1).reshape(3*r,3*r) \
        +t*np.kron(np.einsum('aibi->ab',T),np.eye(3))
    vb,Ub=np.linalg.eigh((B+B.conj().T)/2)
    vr,Ur=np.linalg.eigh((R+R.conj().T)/2)
    value=h(vb)-h(vr)
    if not gradient: return value
    LB=(Ub*np.log2(np.maximum(vb,1e-16)))@Ub.conj().T
    LR=(Ur*np.log2(np.maximum(vr,1e-16)))@Ur.conj().T
    LT=LR.reshape(r,3,r,3)
    adjLR=p*LR+q*LT.transpose(0,3,2,1).reshape(3*r,3*r) \
        +t*np.kron(np.einsum('aibi->ab',LT),np.eye(3))
    F=adjLR-np.kron(np.eye(r),channel(LB,p,q))
    g=(2*F@psi).reshape(r,3).T
    g=(g-C*np.vdot(C,g).real)/norm
    return value,g


def factor_from_state(rho, tol=1e-13):
    e,V=np.linalg.eigh(rho); mask=e>tol
    return V[:,mask]*np.sqrt(e[mask])


def rho_complex(u):
    return np.array([[u/2,1j*u/2,0],[-1j*u/2,u/2,0],[0,0,1-u]],complex)


@njit(cache=True)
def _entropy_scalar(x):
    return -x*math.log2(x) if x>0 else 0.0


@njit(cache=True)
def repetition_ci(n,w,p,q):
    """Exact spectrum of sum_i w_i |i^n><i^n|. Returns total CI."""
    t=(1-p-q)/3
    a=p+q+t
    sb=0.0
    for i in range(n+1):
        for j in range(n-i+1):
            k=n-i-j
            prob=(w[0]*a**i*t**(n-i)+w[1]*a**j*t**(n-j)+w[2]*a**k*t**(n-k))
            mult=1.0
            for ell in range(1,i+1): mult*=float(n-ell+1)/ell
            for ell in range(1,j+1): mult*=float(n-i-ell+1)/ell
            sb+=mult*_entropy_scalar(prob)
    sr=n*(_entropy_scalar(a)+2*_entropy_scalar(t))
    for wi in w: sr+=_entropy_scalar(wi)
    M=np.diag(w*a**n)
    for i in range(3):
        for j in range(i+1,3):
            M[i,j]=math.sqrt(w[i]*w[j])*p**n;M[j,i]=M[i,j]
    for wi in w: sr-=_entropy_scalar(wi*a**n)
    for v in np.linalg.eigvalsh(M): sr+=_entropy_scalar(v)
    for i in range(3):
        for j in range(i+1,3):
            mult=1.0
            for k in range(n):
                scale=a**k*t**(n-k)
                u=w[i]*scale;v=w[j]*scale
                c=math.sqrt(w[i]*w[j])*p**k*q**(n-k)
                gap=math.sqrt((u-v)**2+4*c*c)
                sr+=mult*(_entropy_scalar((u+v+gap)/2)+_entropy_scalar((u+v-gap)/2)
                          -_entropy_scalar(u)-_entropy_scalar(v))
                mult*=float(n-k)/(k+1)
    return sb-sr


def weighted_repetition(n,w,p,q):
    w=np.asarray(w,float)
    if n<1 or int(n)!=n or w.shape!=(3,) or min(w)<-1e-12 or abs(w.sum()-1)>1e-10:
        raise ValueError('Require n>=1 and three nonnegative weights summing to one')
    t=(1-p-q)/3
    if not np.isfinite(p+q) or min(t-q,t+q,3*p+q+t)<-1e-11:
        raise ValueError('The specified Brauer map is not completely positive')
    return repetition_ci(int(n),np.maximum(w,0)/w.sum(),float(p),float(q))/n


def complex_value(u,p,q):
    C=np.array([[math.sqrt(u/2),0],[-1j*math.sqrt(u/2),0],[0,math.sqrt(1-u)]])
    return one_copy_from_factor(C,p,q)


def conjugate_pair_value(epsilon,p,q):
    e=float(epsilon)
    C=np.array([[math.sqrt((1-e)/2),math.sqrt(e/2)],
                [-1j*math.sqrt((1-e)/2),1j*math.sqrt(e/2)],[0,0]])
    return one_copy_from_factor(C,p,q)


def optimize_conjugate_pair(p,q):
    # The maximizing small eigenvalue can be of order 1e-5, so search its log.
    grid=np.linspace(-32,math.log(.5),25)
    vals=np.array([conjugate_pair_value(math.exp(l),p,q) for l in grid])
    k=int(np.argmax(vals));value=float(vals[k]);eps=math.exp(grid[k])
    for j in range(1,len(grid)-1):
        if vals[j]>=vals[j-1] and vals[j]>=vals[j+1]:
            opt=minimize_scalar(lambda z:-conjugate_pair_value(math.exp(z),p,q),
                                bounds=(grid[j-1],grid[j+1]),method='bounded',
                                options={'xatol':1e-10})
            if -opt.fun>value:value=-float(opt.fun);eps=math.exp(float(opt.x))
    rho=np.array([[.5,1j*(1-2*eps)/2,0],[-1j*(1-2*eps)/2,.5,0],[0,0,0]],complex)
    return value,eps,rho


def one_copy_families(p,q):
    """Optimize the previously identified state families. No global claim."""
    values=[0.,repetition_ci(1,np.ones(3)/3,p,q),
            repetition_ci(1,np.array([.5,.5,0.]),p,q)]
    # Include endpoints and enough brackets not to assume unimodality.
    grid=np.linspace(0.01,.99,9)
    vals=np.array([complex_value(float(u),p,q) for u in grid])
    u=float(grid[np.argmax(vals)]); best=float(max(vals))
    for j in range(1,len(grid)-1):
        if vals[j]>=vals[j-1] and vals[j]>=vals[j+1]:
            res=minimize_scalar(lambda z:-complex_value(float(z),p,q),
                                bounds=(grid[j-1],grid[j+1]),method='bounded',
                                options={'xatol':1e-11})
            if -res.fun>best: best=-float(res.fun);u=float(res.x)
    values.append(best)
    extra,eps,rhopm=optimize_conjugate_pair(p,q)
    values.append(extra)
    i=int(np.argmax(values))
    # Prefer a simpler representative for numerical ties.
    i=next(j for j,x in enumerate(values) if x>=max(values)-1e-10)
    states=[np.diag([1.,0.,0.]),np.eye(3)/3,np.diag([.5,.5,0]),rho_complex(u),rhopm]
    return {'value':float(max(values)), 'family':i, 'u':u,
            'rho':states[i], 'conjugate_epsilon':eps, 'branch_values':np.array(values)}


def optimize_one_copy(p,q,starts=6,seed=127,baseline=None):
    """Multistart rank-2 and rank-3 optimization over all complex factors.

    Includes the family envelope. Local optimization is not a global certificate.
    Returns the actual best density matrix and a family label.
    """
    base=one_copy_families(p,q) if baseline is None else baseline
    best=base['value']; rho=base['rho']; rng=np.random.default_rng(seed)
    initial=[factor_from_state(base['rho'])]
    initial += [factor_from_state(rho_complex(.5)),factor_from_state(np.diag([.5,.5,0]))]
    for r in (2,3):
        for _ in range(starts):
            C=rng.normal(size=(3,r))+1j*rng.normal(size=(3,r))
            initial.append(C/np.linalg.norm(C))
    for C0 in initial:
        if C0.shape[1]==1: continue
        shape=C0.shape; m=C0.size
        def objective(z):
            C=(z[:m]+1j*z[m:]).reshape(shape)
            val,g=one_copy_from_factor(C,p,q,True)
            return -val,-np.r_[g.real.ravel(),g.imag.ravel()]
        z0=np.r_[C0.real.ravel(),C0.imag.ravel()]
        res=minimize(objective,z0,jac=True,method='L-BFGS-B',
                     options={'ftol':2e-14,'gtol':2e-8,'maxiter':180,'maxls':30})
        C=(res.x[:m]+1j*res.x[m:]).reshape(shape);C/=np.linalg.norm(C)
        val=one_copy_from_factor(C,p,q)
        if val>best:
            best=val;rho=C@C.conj().T
    label=base['family'] if best<=base['value']+2e-8 else 5
    return dict(value=max(0.,best),family=label,u=base['u'],rho=rho,
                family_value=base['value'],improvement=best-base['value'],starts=starts)


def optimize_repetition(p,q,n_max=15,refine=True):
    """Optimize weights on the simplex for each 2<=n<=n_max.

    Boundary faces and all permutations are accounted for by permutation
    symmetry. For arbitrary weights use weighted_repetition directly.
    """
    best={'value':0.,'n':1,'weights':np.array([1.,0.,0.])}
    records=[]
    for n in range(2,n_max+1):
        starts=[np.ones(3)/3,np.array([.5,.5,0]),np.array([.8,.2,0]),
                np.array([.7,.15,.15]),np.array([.8,.15,.05])]
        candidates=[(weighted_repetition(n,w,p,q),w) for w in starts]
        if refine:
            for w0 in starts:
                def objective(x):
                    w=np.array([x[0],x[1],1-x.sum()])
                    if min(w)<-1e-10:return 1e3
                    w=np.maximum(w,0);w/=w.sum()
                    return -repetition_ci(n,w,p,q)/n
                opt=minimize(objective,w0[:2],method='SLSQP',bounds=[(0,1)]*2,
                             constraints=[{'type':'ineq','fun':lambda x:1-x.sum()}],
                             options={'ftol':1e-13,'maxiter':120})
                w=np.maximum([opt.x[0],opt.x[1],1-opt.x.sum()],0);w/=w.sum()
                candidates.append((weighted_repetition(n,w,p,q),w))
        v,w=max(candidates,key=lambda x:x[0]);records.append((n,v,w))
        if v>best['value']:best={'value':v,'n':n,'weights':w.copy()}
    best['records']=records
    return best


def repetition_uniform_envelope(p,q,n_max=15):
    best=(0.,1,1)
    for n in range(2,n_max+1):
        for r in (2,3):
            w=np.zeros(3);w[:r]=1/r
            v=repetition_ci(n,w,p,q)/n
            if v>best[0]:best=(v,n,r)
    return best
