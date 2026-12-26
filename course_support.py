"""Test vertical sampling of the axial event at the same buckling height.
Reproduce all 375 initial field settings. The physical wall, plate stiffness,
random innovations, correlation model and ageing law are unchanged.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from plate import OUT,fields,mult,buck,H

def solve(k):
    a=k/10
    E=np.random.default_rng(52610+k).standard_normal((1024,78,48))
    out=[]
    for ell in (.25,.5,1.,2.,4.):
        g=fields(E,ell)
        for v in (.05,.10,.15,.20,.25):
            m=mult(g,v)
            B=buck(m,a,round(40+19*a-2*a*a),order=(5,6))
            y=m.min(axis=2)
            for c in ((.1,1.424) if k else (.1,)):
                t=[]
                for frac in (0.,.5,1.):
                    depth=np.maximum(B[:,None]-H*(np.arange(y.shape[1])+frac),0.)
                    t.append(np.max(depth/(y*(1+a*c*depth)),axis=1))
                assert (t[0]>=t[1]).all() and (t[1]>=t[2]).all()
                out.append((a,c,v,ell,len(B),B.mean(),*(np.median(ti) for ti in t)))
    print('growth setting',k,flush=True)
    return out

def verify(t):
    index=['xi','c','v','ell']
    original=pd.read_csv(OUT/'sweep.csv').set_index(index)
    m=t.set_index(index)
    p=original.loc[m.index]
    assert len(t)==725 and len(p)==725 and (p.N==t.N.to_numpy()).all()
    assert np.allclose(m.mid,p.q50,rtol=1.e-8,atol=1.e-10)
    assert np.allclose(m.b_mean,p.b_mean,rtol=1.e-8,atol=1.e-10)
    print('max relative change against archived midpoint',abs(m.mid/p.q50-1).max())
    wide=t.pivot(index=index[:-1],columns='ell',values=['bottom','mid','top'])
    for method in ('bottom','mid','top'):
        q=wide[method]
        decline=100*(1-q[4.]/q[.25])
        print(method, 'all steps decreasing', ((q.diff(axis=1).iloc[:,1:]<0).all(axis=1)).sum(),
              'steps', (q.diff(axis=1)<0).sum().sum(),'endpoints', (decline>0).sum(), 'range',decline.min(),decline.max(),
              'shift from midpoint / percent',100*(m[method]/m.mid-1).min(),100*(m[method]/m.mid-1).max())
    lower=100*(1-wide.bottom[4.]/wide.top[.25])
    print('short top versus long bottom', (lower>0).sum(),lower.min(),lower.max())
    return t
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows=[r for section in pool.map(solve,range(15)) for r in section]
    t=verify(pd.DataFrame(rows,columns='xi c v ell N b_mean bottom mid top'.split()))
    t.to_csv(OUT/'course_support.csv',index=False,float_format='%.15g')
