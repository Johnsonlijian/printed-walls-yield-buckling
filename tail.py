"""Held-out seeds for a selected cut. Quantile targets, contact widths,
cross-property dependence and truncation stress tests."""
from plate import *
import pandas as pd
from scipy.special import ndtri
def probe():
    xi=.1; xp=xi*1.424
    U,m=constant(xi,.15,131072)
    rng=np.random.default_rng(888321)
    anchor=[]; Hstar=np.quantile(U,.05)
    for block in range(16):
        G=fields(rng.normal(size=(512,78,48)),1)
        M=mult(G,.15)
        D=fields(rng.normal(size=G.shape),1)
        B=buck(M,xi,42,(5,6))
        d=np.maximum(B[:,None]-(np.arange(78)+.5)*.05,0)
        for rho in [1,.5,0,-.5]:
            A=mult(G*rho+np.sqrt(1-rho**2)*D,.15)
            for width in ([1,3,6,12,24,48] if rho==1 else [1]):
                W=A.reshape(512,78,48//width,width).mean(-1)
                T=critical(B,W,xp)
                t95=critical(.95*B,W,xp)
                tx=critical(np.full(512,Hstar),W,xp);tx[B<Hstar]=np.inf
                for s in [1.9,2.4,2.7]:
                    p=plastic(W,s,xp)
                    assert np.array_equal(T>s,p<B) and np.array_equal(t95>s,p<.95*B)
                    if width==1 and rho==1 and s==1.9:
                        A0=W.min(2)
                        anchor.append((B,A0,T,t95,tx))
                if block==0 and rho==1 and width==1:rows=[]
                rows.extend(zip([rho]*512,[width]*512,B,T,t95,tx))
    df=pd.DataFrame(rows,columns='rho width B T early tx'.split())
    df.to_csv(OUT/'support.csv',index=False,float_format='%.10g')
    rrows=[]
    for rho in [1,.5,0,-.5]:
        # Independent normal midpoint quadrature in the two latent directions.
        R,a=constant(xi,.15,1024)
        Z=ndtri((np.arange(1024)+.5)/1024)
        y=mult(Z[:,None]*rho+np.sqrt(1-rho*rho)*Z[None,:],.15)
        dd=R[:,None]-.025
        t=dd/(1+xp*dd)/y
        rrows.append([rho,np.median(t),(t>1.9).mean()])
    pd.DataFrame(rrows,columns=['rho','q50','p19']).to_csv(OUT/'cross_uniform.csv',index=False)
    B,Y,T,E,tx=[np.concatenate(t) for t in zip(*anchor)]
    data=[];boot=[]
    D=U-.025; R=D/(m*(1+xp*D))
    rgen=np.random.default_rng(70088)
    for s in np.round(np.arange(1.2,3.001,.01),3):
        Z=plastic(Y[:,:,None],s,xp)
        Z0=.025+np.divide(s*m,1-xp*s*m,out=np.full_like(m,np.inf),where=xp*s*m<1)
        HF=np.minimum(B,Z); HU=np.minimum(U,Z0)
        data.append([s,(T>s).mean(),(R>s).mean(),(E>s).mean(),(Z0<.95*U).mean(),np.quantile(HF,.05),np.quantile(HU,.05),np.median(HF),np.median(HU)])
        if s==1.9:
            for j in range(50):
                idx=rgen.integers(0,len(T),(40,len(T)))
                boot.extend(zip(np.median(T[idx],axis=1),np.quantile(tx[idx],.95,axis=1),np.quantile(HF[idx],.05,axis=1)))
    pd.DataFrame(data,columns='s pf pr pef per hf hr medf medr'.split()).to_csv(OUT/'profile.csv',index=False)
    pd.DataFrame(boot,columns='mode switch h05'.split()).to_csv(OUT/'bootstrap.csv',index=False)
    print(Hstar,min(B),np.quantile(tx,.95),np.quantile(T,[.1,.5,.9]),np.quantile(R,[.1,.5,.9]))
if __name__=='__main__':probe()
