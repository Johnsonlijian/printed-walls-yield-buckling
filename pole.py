"""Check the point mass at infinity and the pole in a uniform wall."""
from plate import OUT, mult, plastic
from scipy.special import ndtri, ndtr
import numpy as np
import pandas as pd
def census(a, c, s, cv):
    p=a*c
    if p<=0 or s<=0 or cv<=0:raise ValueError('positive inputs required')
    eta=np.sqrt(np.log1p(cv*cv))
    exact=ndtr((np.log(s*p)-eta**2/2)/eta)
    rows=[]
    for k in [10,12,14,16,18,20]:
        n=2**k
        m=mult(ndtri((np.arange(n)+.5)/n),cv)
        P=plastic(m[:,None,None],s,p)
        finite=np.isfinite(P)
        assert np.array_equal(finite,m<1/(s*p))
        mass=1-finite.mean()
        assert abs(mass-exact)<=.5/n
        rows.append(dict(a=a,c=c,s=s,cv=cv,n=n,mass_inf=mass,exact=exact,finite_node_mean=P[finite].mean()))
    return rows
if __name__=='__main__':
    pd.DataFrame(census(.4,1.424,1.9,.15)).to_csv(OUT/'pole.csv',index=False)
