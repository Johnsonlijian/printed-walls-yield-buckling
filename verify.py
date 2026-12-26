"""Consistency and perturbation tests. Use independently of the report build."""
from plate import *
import pandas as pd
def load(s):return pd.read_csv(OUT/(s+'.csv'))
def verify():
    S=load('sweep')
    assert len(S)==900 and not S.duplicated(['xi','v','ell','c']).any()
    m=load('match')
    assert len(m)==3840 and m[['i','k','c']].drop_duplicates().shape[0]==3840
    assert abs(m.B/m.Bref-1).max()<.02
    F=load('scope').merge(S,on=['xi','c','v','ell'])
    assert len(F)==750 and np.allclose(F['mode'],F.q50,atol=1.e-8)
    q=load('thresholds')
    for (k,c),r in q.groupby(['k','c']):
        assert len(r)==1024 and r.i.nunique()==1024
        T=r['T'].values
        line=S.query('ell==1 and v==.15 and xi==@k/10 and c==@c')
        assert np.allclose(np.quantile(T,[.1,.5,.9]),line[['q10','q50','q90']])
        z=load('probability').query('xi==@k/10 and c==@c')
        assert np.allclose((T[:,None]>z.s.values).mean(axis=0),z.field)
        assert np.all(np.diff(z.field)<=0) and np.all(np.diff(z.rv)<=0)
    t=load('frontiers')
    assert (t.below<0).all() and (t.above>0).all()
    # Independent direct field recurrence for a held-out sample; no filters.
    n=78; nx=48
    eps=np.random.default_rng(888321).normal(size=(n,nx))
    M=mult(fields(eps[None],1.),.15)
    a=eps.flatten().copy();rho=np.exp(-4/nx)
    for i in range(1,len(a)):a[i]=rho*a[i-1]+np.sqrt(1-rho*rho)*a[i]
    y=mult(a.reshape(n,nx),.15);y[1::2]=y[1::2,::-1]
    assert np.allclose(M[0],y)
    B=buck(M,.1,42,(5,6))
    assert np.isclose(B[0],load('support').iloc[0].B)
    for c in [0,.1424,2]:
        T=critical(B,M,c)
        for s in [.01,1.9,float(T[0])*.9999,float(T[0])*1.0001,20.]:
            pf=min([(.05*(i+.5)+s*v/(1-s*c*v)) for i,row in enumerate(y) for v in row if s*c*v<1]+[np.inf])
            assert (pf<B[0])==(T[0]>s)
            assert np.isclose(pf,plastic(M,s,c)[0])
    assert np.isinf(plastic(np.ones((2,n,nx)),1.,1.)).all()
    assert np.allclose(critical(B,M*2,.1424),critical(B,M,.1424)/2)
    assert buck(1.2*M,.1,42,(5,6))[0]>B[0]
    assert not np.allclose(critical(B,M,.1424),critical(B,M*1.02,.1424))
    assert abs(buck(M*0+1,0,40,(5,6))[0]-1.98635)<.0002
    for scale in (1.e-9,1.e8):
        try: buck(np.full((1,8,3),scale),.1,4,(3,4))
        except ValueError as e: assert 'not bracketed' in str(e)
        else: raise AssertionError("unbracketed control should fail")
    print('Verified plate, control and paired threshold tests.')
if __name__=='__main__':verify()
