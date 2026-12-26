"""Separate equal odds from the strength needed to attain a reference lower tail.
Track the distinction across all nominal stations with continuous heights."""
from plate import *
import pandas as pd
rows=[]
for k in range(15):
    x=k/10
    U,m=constant(x,.15,131072)
    target=np.quantile(U,.05)
    M=mult(fields(np.random.default_rng(52610+k).normal(size=(1024,78,48)),1),.15)
    B=buck(M,x,round(40+19*x-2*x*x),(5,6))
    for c in [.1,1.424]:
        xp=x*c
        d=target-.025
        tr=d/(1+xp*d)/m
        tr[U<target]=np.inf
        # saturation strength for the uniform case is set by the multiplier at its .05 quantile
        m05=mult(-1.6448536269514722,.15)
        sr=d/(1+xp*d)/m05
        t=critical(B,M,xp)
        ref=(U-.025)/m/(1+xp*(U-.025))
        tf=critical(np.full_like(B,target),M,xp)
        tf[B<target]=np.inf
        assert np.isfinite(tf).all()
        sf=np.quantile(tf,.95)
        def gaps(s):
            Q=np.quantile(np.minimum(B,plastic(M,s,xp)),.05)
            return Q-target
        rows.append([x,c,target,B.min(),np.median(ref),np.median(t),sr,sf,gaps(.99*sf),gaps(1.01*sf),gaps(np.median(t)),(t>sf).mean()])
pd.DataFrame(rows,columns='xi c target bmin rv50 field50 sat catch below above gap50 pcatch'.split()).to_csv(OUT/'frontiers.csv',index=False)
