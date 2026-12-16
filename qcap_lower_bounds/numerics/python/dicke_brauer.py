"""Direct qutrit Fourier/Schur evaluation for binary Dicke codewords.

The reference backend is gl3_reference.ci, which evaluates the GL(3)
representations with their Lie algebra generators. This scan backend evaluates
those same polynomial matrices by finite binomial sums. It is defined even
when a Fourier-node matrix is singular. No channel is replaced by another.
"""
from __future__ import annotations
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
from numba import njit
from brauer_core import entropy, parameters


def state14():
    a=np.loadtxt(Path(__file__).with_name('rho14_coefficients.csv'),delimiter=',',skiprows=1)
    C=np.column_stack([a[:,1]+1j*a[:,2],a[:,3]+1j*a[:,4]])
    # The exact reproducible state is the normalized projector onto these columns.
    Q,_=np.linalg.qr(C)
    return Q/np.sqrt(2)


def partitions(n):
    return [(a,b,n-a-b) for a in range(n,-1,-1) for b in range(min(a,n-a),-1,-1)
            if 0<=n-a-b<=b]


def multiplicity(lam):
    a,b,c=lam;n=a+b+c
    return math.factorial(n)*(a-b+1)*(a-c+2)*(b-c+1)//(
        math.factorial(a+2)*math.factorial(b+1)*math.factorial(c))


@njit(cache=True)
def symmetric_powers(nodes,n,binom):
    """Polynomial representation matrices for all degrees <= n and 2x2 nodes."""
    L=nodes.shape[0]
    out=np.zeros((n+1,L,n+1,n+1),np.complex128)
    powers=np.empty((L,4,n+1),np.complex128)
    for s in range(L):
        vals=(nodes[s,0,0],nodes[s,0,1],nodes[s,1,0],nodes[s,1,1])
        for a in range(4):
            powers[s,a,0]=1.
            for k in range(1,n+1):powers[s,a,k]=powers[s,a,k-1]*vals[a]
    for m in range(n+1):
        for u in range(m+1):
            for v in range(m+1):
                norm=math.sqrt(binom[m,v]/binom[m,u])
                for k in range(max(0,u-v),min(m-v,u)+1):
                    ell=u-k
                    coef=norm*binom[m-v,k]*binom[v,ell]
                    for s in range(L):
                        out[m,s,u,v]+=coef*powers[s,0,m-v-k]*powers[s,2,k] \
                            *powers[s,1,v-ell]*powers[s,3,ell]
    return out


@njit(cache=True)
def contract_block(S,factor,coeff,d):
    r=coeff.shape[0]; nodes=coeff.shape[2]
    R=np.zeros((r*d,r*d),np.complex128)
    for a in range(r):
        for b in range(r):
            for u in range(d):
                for v in range(d):
                    x=0j
                    for s in range(nodes):x+=coeff[a,b,s]*factor[s]*S[s,u,v]
                    R[a*d+u,b*d+v]=x
    return R


class DickeBrauer:
    def __init__(self,C=None):
        C=state14() if C is None else np.asarray(C,complex)
        if C.ndim!=2 or C.shape[0]<2 or not np.all(np.isfinite(C)):
            raise ValueError('C must be a finite (n+1)-by-r matrix with n>=1')
        if abs(np.linalg.norm(C)**2-1)>1e-10:raise ValueError('Normalize C in Frobenius norm')
        self.C=C;self.n=n=C.shape[0]-1;self.r=C.shape[1]
        L=n+1
        self.L=L
        norms=np.sqrt([math.comb(n,w) for w in range(n+1)])
        alpha=np.fft.fft(C/norms[:,None],n=L,axis=0)/L
        z=np.exp(2j*np.pi*np.arange(L)/L)
        self.z=np.repeat(z,L);self.w=np.tile(z.conj(),L)
        self.coeff=np.ascontiguousarray(np.einsum('ja,kb->abjk',alpha,alpha.conj()).reshape(self.r,self.r,L*L))
        self.binom=np.zeros((n+1,n+1))
        for m in range(n+1):
            for k in range(m+1):self.binom[m,k]=math.comb(m,k)
        # Group identical small matrices in the standard qutrit Schur blocks.
        # Their weights are the sums of the original Specht multiplicities.
        weights={}
        for lam in partitions(n):
            mult=multiplicity(lam)
            for a in range(lam[1],lam[0]+1):
                for b in range(lam[2],lam[1]+1):
                    key=(a-b,b,n-a-b)
                    weights[key]=weights.get(key,0)+mult
        self.groups=sorted(weights.items())
        assert sum(mult*(m+1) for (m,r,e),mult in self.groups)==3**n

    def evaluate(self,p,q,details=False):
        n=self.n;z=self.z;w=self.w;t=(1-p-q)/3;s=1+z*w
        if not np.isfinite(p+q) or min(t-q,t+q,3*p+q+t)<-1e-11:
            raise ValueError('The specified Brauer map is not completely positive')
        A=np.empty((len(z),2,2),complex)
        A[:,0,0]=p+q+t*s
        A[:,0,1]=p*w+q*z
        A[:,1,0]=p*z+q*w
        A[:,1,1]=(p+q)*z*w+t*s
        c=t*s;det=A[:,0,0]*A[:,1,1]-A[:,0,1]*A[:,1,0]
        S=symmetric_powers(A,n,self.binom)
        detpow=det[None,:]**np.arange(n//2+1)[:,None]
        cpow=c[None,:]**np.arange(n+1)[:,None]
        sb=sr=tr=0.;minimum=0.
        for (m,r,e),mult in self.groups:
            factor=detpow[r]*cpow[e]
            R=contract_block(S[m],factor,self.coeff,m+1)
            R=(R+R.conj().T)/2
            d=m+1
            B=sum(R[a*d:(a+1)*d,a*d:(a+1)*d] for a in range(self.r))
            # No blockwise normalization: every eigenvalue has multiplicity mult.
            sb+=mult*entropy(B);sr+=mult*entropy(R);tr+=mult*np.trace(B).real
        if abs(tr-1)>5e-9:raise ArithmeticError(f'Trace check failed: {tr}')
        value=(sb-sr)/n
        return dict(rate=value,total_ci=sb-sr,output_trace=tr,output_entropy=sb,
                    joint_entropy=sr) if details else value

    def at(self,f,b,details=False):
        p,q,t=parameters(f,b)
        return self.evaluate(p,q,details)
