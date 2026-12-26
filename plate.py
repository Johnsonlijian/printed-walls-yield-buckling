"""Layer-growth plate solver. All lengths scaled by the reference length.
Tensor Ritz basis, exact cell integration for piecewise-constant rigidity."""
import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss
from functools import lru_cache
from scipy.signal import lfilter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
H=.05
L=4.
@lru_cache(256)
def basis(n,d,clamp):
    # Unit interval. Integrating twice makes the functions clamped at 0.
    polys=[Legendre.basis(i,domain=[0,1])*np.sqrt(2*i+1) for i in range(d)]
    if clamp: polys=[f.integ(2,lbnd=0) for f in polys]
    t,w=leggauss(d+2)
    s=(np.arange(n)[:,None]+(t+1)/2)/n
    A=np.array([[f.deriv(k)(s) for f in polys] for k in range(3)])
    mid=np.array([[f.deriv(k)((np.arange(n)+.5)/n) for f in polys] for k in range(3)])
    if clamp:
        G=np.einsum('inq,jnq,nq,q->ij',A[1],A[1],1-s,w/(2*n))
        U=np.linalg.inv(np.linalg.cholesky(G))
        A=np.einsum('ij,kjnq->kinq',U,A)
        mid=U@mid
    cross=np.einsum('kinq,kjnq,q->knij',A,A,w/(2*n))
    return cross,mid
def matrices(D,length=4.,h=.05,order=(4,5)):
    # G is the identity after normalizing the vertical derivative inner product.
    batch,n,nx=D.shape
    a,b=order; height=n*h
    X,_=basis(nx,a,False); Z,_=basis(n,b,True)
    K=0.
    for i,factor in enumerate((height**-3,2/(length**2*height),height/length**4)):
        A=D.reshape(-1,nx)@X[i].reshape(nx,a*a)
        B=A.reshape(batch,n,a*a).swapaxes(1,2)@Z[2-i].reshape(n,b*b)
        K=K+B*factor
    return K.reshape(batch,a,a,b,b).transpose(0,1,3,2,4).reshape(batch,a*b,a*b)
def fields(E,ell,v=.15,length=4.):
    N,n,nx=E.shape
    rho=np.exp(-length/(nx*ell))
    inp=E.reshape(N,-1)*np.sqrt(1-rho**2)
    inp[:,0]=E[:,0,0]
    Y=lfilter([1],[1,-rho],inp,axis=1).reshape(E.shape)
    Y[:,1::2,:]=Y[:,1::2,::-1]
    return Y
def mult(Z,v):
    s=np.sqrt(np.log1p(v*v))
    return np.exp(s*Z-.5*s*s)
def offset(n,nx,h=.05):
    phase=.5-(np.arange(nx)+.5)/nx
    return h*(1-2*(np.arange(n)%2))[:,None]*phase
def rigidity(M,n,xi,h=.05,age=False):
    depth=h*(n-.5-np.arange(n))[:,None]
    return M[:,:n]*(1+xi*(depth+(offset(n,M.shape[2],h) if age else 0)))
def buck(M,xi,guess,order=(4,5),length=L,h=H,age=False,check=False):
    N,Nz,nx=M.shape
    if guess<1 or guess>Nz: raise ValueError("initial layer outside supplied wall")
    out=np.full((N,Nz+1),np.nan)
    active=np.arange(N); cur=np.full(N,guess,dtype=int)
    for _ in range(Nz):
        for n in np.unique(cur[active]):
            if n<1 or n>Nz: raise ValueError(('unresolved',n,xi,length))
            ii=active[cur[active]==n]
            K=matrices(rigidity(M[ii,:n],n,xi,h,age),length,h,order)
            out[ii,n]=np.linalg.eigvalsh(K)[:,0]
        down=out[active,cur[active]]<=1
        cur[active]+=np.where(down,-1,1)
        if np.any(cur[active]<1) or np.any(cur[active]>Nz):
            raise ValueError("bifurcation not bracketed within supplied layers")
        active=active[np.isnan(out[active,cur[active]])]
        if not len(active):break
    if len(active):raise ValueError("layer search unresolved")
    high=(out<=1).argmax(1)
    i=np.arange(N)
    lo=np.log(out[i,high-1]);hi=np.log(out[i,high])
    assert np.all(lo>0) and np.all(hi<=0)
    B=h*(high-1+lo/(lo-hi))
    if check:
        for n in range(1,high.max()+1):
            mask=high>n
            if mask.any(): assert np.all(np.linalg.eigvalsh(matrices(rigidity(M[mask],n,xi,h,age),length,h,order))[:,0]>1)
    return B
def critical(B,Y,xp,h=H,age=False):
    # Exact inversion of the local strength test at the buckling height.
    n,nx=Y.shape[1:]
    d=np.maximum(0,B[:,None]-(np.arange(n)+.5)*h)
    if not age:return (d/(Y.min(2)*(1+xp*d))).max(1)
    return (d[:,:,None]/(Y*(1+xp*np.maximum(0,d[:,:,None]+offset(n,nx,h))))).max((1,2))
def plastic(Y,s,xp,h=H,age=False):
    n,nx=Y.shape[1:]
    z=(np.arange(n)+.5)*h
    m=s*(Y if age else Y.min(2))
    den=1-xp*m
    r=m*(1+xp*offset(n,nx,h)) if age else m
    dep=np.divide(r,den,out=np.full_like(m,np.inf),where=den>0)
    if age:
        dep=np.where(m+offset(n,nx,h)<=0,m,dep)
        dep=dep.min(2)
    return (dep+z).min(1)
def constant(xi,v,n=65536,h=H):
    # Common multiplier. For each realization buckling eigenvalues scale exactly.
    from scipy.special import ndtri
    m=mult(ndtri((np.arange(n)+.5)/n),v)
    ns=np.arange(3,151)
    vals=np.array([np.linalg.eigvalsh(matrices(rigidity(np.ones((1,k,1)),k,xi,h),L,h,(1,7)))[0,0] for k in ns])
    assert np.all(np.diff(vals)<0)
    assert m.min()*vals[0]>1 and m.max()*vals[-1]<1
    return h*np.interp(np.log(m),-np.log(vals),ns),m
