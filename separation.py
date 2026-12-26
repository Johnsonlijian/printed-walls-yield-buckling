"""Scope of the gap under the crossed parameter study and input substitutions."""
from plate import *
import pandas as pd
def scope(k):
    x=k/10; E=np.random.default_rng(52610+k).normal(size=(1024,78,48))
    rows=[]
    for v in [.05,.1,.15,.2,.25]:
        U,m=constant(x,v); target=np.quantile(U,.05)
        for ell in [.25,.5,1.,2.,4.]:
            M=mult(fields(E,ell),v)
            B=buck(M,x,round(40+19*x-2*x*x),(5,6))
            for c in [.1,1.424]:
                xp=x*c
                T=critical(B,M,xp);Ustar=critical(np.full_like(B,target),M,xp)
                Ustar[B<target]=np.inf
                s=np.median(T)
                sat=(target-.025)/(1+xp*(target-.025))/mult(-1.6448536269514722,v)
                catch=np.quantile(Ustar,.95)
                gap=np.quantile(np.minimum(B,plastic(M,s,xp)),.05)-target
                rows.append([x,c,v,ell,s,sat,catch,gap,sum(B<target)])
    return rows
def separate():
    # Use the same independent stream for the common value in both uniform branches.
    rng=np.random.default_rng(151005)
    out=[]
    for j in range(16):
        E=rng.normal(size=(512,78,48)); G=fields(E,1)
        f=mult(G,.15)
        r=np.broadcast_to(mult(rng.normal(size=(512,1,1)),.15),G.shape)
        for tag,D in [('F',f),('U',r)]:
            B=buck(D,.1,42,(5,6))
            for ty,Y in [('F',f),('U',r)]:
                T=critical(B,Y,.1424)
                h=np.minimum(B,plastic(Y,1.9,.1424))
                out.extend(zip([tag+ty]*512,B,T,h))
    df=pd.DataFrame(out,columns=['case','B','T','H'])
    df.groupby('case').agg(sdB=('B','std'),meanB=('B','mean'),q50=('T','median'),p19=('T',lambda d:(d>1.9).mean()),h05=('H',lambda d:d.quantile(.05))).to_csv(OUT/'substitution.csv')
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as pool:
        a=[r for rows in pool.map(scope,range(15)) for r in rows]
    pd.DataFrame(a,columns='xi c v ell mode sat catch gap lost'.split()).to_csv(OUT/'scope.csv',index=False)
    separate()
