"""Panel of simulated wall trials. Run from code/. No outside files used here."""
from plate import *
import pandas as pd
from scipy.stats import binom
import time
def summary(B,T,sampled=True):
    N=len(T); a,b=binom.interval(.95,N,.5)
    t=np.sort(T)
    return dict(N=N,b_mean=B.mean(),b_sd=B.std(ddof=1),q10=np.quantile(T,.1),q50=np.median(T),q90=np.quantile(T,.9),
                qlo=t[max(0,int(a)-1)] if sampled else np.nan,qhi=t[min(N-1,int(b))] if sampled else np.nan)
def panel(k):
    xi=k/10; guess=round(40+19*xi-2*xi**2)
    n=1024; cases=[]; curves=[]; featured=[]; detail=[]; census=[]
    E=np.random.default_rng(52610+k).standard_normal((n,78,48))
    for v in [.05,.10,.15,.20,.25]:
        U,m=constant(xi,v)
        for c in [.1,1.424]:
            d=U-.025; T=d/(m*(1+c*xi*d))
            cases.append(dict(xi=xi,v=v,ell=0,c=c,**summary(U,T,sampled=False)))
    for ell in [.25,.5,1.,2.,4.]:
        G=fields(E,ell)
        for v in [.05,.10,.15,.20,.25]:
            M=mult(G,v)
            B=buck(M,xi,guess,order=(5,6))
            for c in [.1,1.424]:
                xp=c*xi
                T=critical(B,M,xp)
                cases.append(dict(xi=xi,v=v,ell=ell,c=c,**summary(B,T)))
                if ell!=1 or v!=.15:continue
                U,m=constant(xi,v)
                d=U-.025; T0=d/(m*(1+xp*d))
                for s in np.round(np.arange(.3,4.51,.025),4):
                    curves.append(dict(xi=xi,c=c,s=s,field=(T>s).mean(),rv=(T0>s).mean()))
                for s in [1.4,1.9,2.4,2.5,2.7,3.3]:
                    P=plastic(M,s,xp)
                    den=1-s*xp*m
                    P0=.025+np.divide(s*m,den,out=np.full_like(m,np.inf),where=den>0)
                    assert np.all((P<B)==(T>s)) and np.all((P0<U)==(T0>s))
                    row=dict(xi=xi,c=c,s=s)
                    for key,bb,pp in [('f',B,P),('r',U,P0)]:
                        Hf=np.minimum(bb,pp)
                        for label,val in [('p',(pp<bb).mean()),('inf',np.isinf(pp).mean()),('h05',np.quantile(Hf,.05)),('h50',np.median(Hf)),('mean',Hf.mean())]:
                            row[key+label]=val
                    featured.append(row)
                for i,(b,t) in enumerate(zip(B,T)):detail.append((k,c,i,b,t))
                for s in np.round(np.arange(1.4,3.31,.1),4):
                    inf=~np.isfinite(plastic(M,s,xp))
                    census.append([k,c,s,inf.sum(),np.sum(m*s*xp>=1)])
    return cases,curves,featured,detail,census
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    t=time.time()
    acc=[[] for i in range(5)]
    with ProcessPoolExecutor(5) as pool:
        for j,res in enumerate(pool.map(panel,range(15))):
            for x,a in zip(res,acc):a.extend(x)
            print(j,time.time()-t,flush=True)
    for name,rows,cols in zip(['sweep','probability','cases','thresholds','census'],acc,[None,None,None,['k','c','i','B','T'],['k','c','s','field_inf','rv_inf']]):
        pd.DataFrame(rows,columns=cols).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')

