"""Discrete growth imperfection test. First onset only.
Use bending stress on the compressed face, at the material cell centre.
Redistribution probes are conditional tangent bounds, not flow predictions."""
from plate import *
import pandas as pd
def experiment(field,xi,c,s,order=(5,6),N=512,shift=0,thin=False):
    mu=np.random.default_rng(52610+round(10*xi)+shift)
    M=mult(fields(mu.standard_normal((N,78,48)),1.),.15) if field else np.broadcast_to(mult(mu.standard_normal((N,1,1)),.15),(N,78,48))
    B=buck(M,xi,round(40+16*xi),order)
    eps=np.array([0.,.001,.005,.01,.025,.05])
    first=np.full((len(eps),N),np.inf)
    unstable=np.full_like(first,np.nan);frac=np.full_like(first,np.nan)
    a,b=order
    for n in range(1,1+int(B.max()/H)):
        I=np.flatnonzero(B>n*H)
        if not len(I):continue
        d=(n-.5-np.arange(n))*H
        Y=s*(1+c*xi*d[:,None])*M[I,:n]
        D=rigidity(M[I,:n],n,xi)
        K=matrices(D,L,H,order)
        assert np.min(np.linalg.eigvalsh(K))>1-1e-9
        F=np.zeros((len(I),a*b))
        F[:,0]=2*(n*H/2)**2/np.sqrt(12)
        W=np.linalg.solve(K-np.eye(a*b),F[:,:,None]).reshape(-1,a,b)
        X=basis(48,a,False)[1][0]
        Z=basis(n,b,True)[1][2]
        bend=6*D*np.abs(Z.T@W.transpose(0,2,1)@X)/(n*H)**2
        for j,e in enumerate(eps):
            hit=(d[:,None]+e*bend>=Y)
            mask=hit.any((1,2))&np.isinf(first[j,I])
            if not mask.any():continue
            ii=I[mask]
            first[j,ii]=n*H
            frac[j,ii]=hit[mask].mean((1,2))
            reduced=D[mask]*(1-.9*hit[mask])
            unstable[j,ii]=np.linalg.eigvalsh(matrices(reduced,L,H,order))[:,0]<=1
    P=plastic(M,s,c*xi)
    assert np.all((first[0]<B)==(np.ceil(P/H)*H<B))
    return [dict(field=field,x=xi,c=c,s=s,N=N,e=e,modes=a*b,
                 perfect_continuous=(P<B).mean(),first=(first[j]<B).mean(),
                 early=(first[j]<=.95*B).mean(),tangent=np.nansum(unstable[j])/N,
                 first_height_p05=np.quantile(np.minimum(B,first[j]),.05))
            for j,e in enumerate(eps)]
if __name__=='__main__':
    rows=[]
    for field in [True,False]:
        for s in [1.9,2.22,2.6]:
            rows+=experiment(field,.1,1.424,s)
        for k in [1,2]:
            for order in [(5,6),(8,9)]:
                rows+=experiment(field,k/10,1.424,1.9,order,128,8700)
        rows+=experiment(field,.5,.1,2.7)
    pd.DataFrame(rows).to_csv(OUT/'interaction.csv',index=False)

