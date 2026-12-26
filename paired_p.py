"""Paired length effects on target completion. Counts are conditional on the strip model.
The fixed-grid family comprises 930 scans. Interpolation and monotonic projection are not used.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from io import BytesIO
OUT = Path(__file__).resolve().parent/'results'
DIMS = ['panel','regime','a','c','V','width','ell']
N = 256
def records(read):
    raw = pd.read_csv(BytesIO(read('decisions_p')), dtype={'success_bits':str},float_precision='round_trip')
    reg = pd.read_csv(BytesIO(read('asynchronous_p')),float_precision='round_trip')
    ref = reg.set_index(DIMS)
    assert ref.index.is_unique and len(ref)==640
    refs = reg.set_index(['a','c','V']).s_ref.groupby(level=[0,1,2]).first()
    levels = np.array([.3,.4,.5,.6,.7,.8,.9,.95,1.,1.05,1.1,1.2,1.4,1.6])
    ne = raw.fixed.sum()
    assert ne == len(levels)*930
    j = int(binom.ppf(.05/(2*ne),N,.5))
    assert 2*ne*binom.cdf(j-1,N,.5)<=.05<2*ne*binom.cdf(j,N,.5)
    print('fixed family',ne,'below <=',j-1,'above >=',N-j+1)
    rows = []
    flags = {}
    for key,b in raw.groupby(DIMS,sort=True):
        label,regime,a,c,v,width,e=key
        ds=b.sort_values('ratio')
        x=ds.ratio.to_numpy()
        assert np.all(np.diff(x)>0)
        fixed=ds.fixed.to_numpy().astype(bool)
        assert np.array_equal(x[fixed],levels)
        y=np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8)) for s in ds.success_bits]).astype(int)
        ok=y.sum(1)
        assert y.shape==(len(x),N) and np.array_equal(ok,ds.n_ok.to_numpy())
        t=np.flatnonzero(ok>=N//2)
        assert not len(t) or t[0]>0
        lo,hi=(x[t[0]-1],x[t[0]]) if len(t) else (x[-1],np.inf)
        assert hi-lo<=.00312501 or np.isinf(hi)
        L=int(np.cumprod(ok[fixed]<j).sum())
        U=np.flatnonzero(ok[fixed]>N-j)
        lgrid=levels[L-1] if L else 0
        ugrid=levels[U[0]] if len(U) else np.inf
        sr=refs.loc[(a,c,v)]
        miss=1-y[x==1][0]
        if label!='mean_control':
            z=ref.loc[key]
            assert np.allclose([sr,lo*sr,hi*sr,100*miss.mean()],[z.s_ref,z.lo,z.hi,z.miss_pct],rtol=0,atol=1.e-12),key
        row=dict(zip(DIMS,key))
        row.update(lo_ratio=lo,hi_ratio=hi,bound_lo=lgrid,bound_hi=ugrid,n_miss=int(miss.sum()),n_grid=len(x),wall_reversals=int((np.diff(y,axis=0)<0).any(0).sum()),decreases=int((np.diff(ok)<0).sum()),recross=int(((ok[:-1]>=128)&(ok[1:]<128)).sum()))
        rows.append(row)
        if label!='benchmark_5lengths': flags[label,width,a,c,v,e]=miss
    tab=pd.DataFrame(rows)
    assert len(tab)==930
    assert not len(ref.index.difference(tab.set_index(DIMS).index))
    for w in [1,48]:
        for ell in [.25,4.]:
            seq=raw[(raw.regime=='independent_gamma0') & (raw.width==w) & (raw.a==.1) & (raw.c==1.424) & (raw.V==.15) & (raw.ell==ell) & (raw.panel!='mean_control')]
            assert (seq.groupby('ratio').success_bits.nunique()==1).all() and (seq.groupby('ratio').size()==2).all()
    return tab,flags

def paired(tab,flags):
    studied=tab[tab.panel!='benchmark_5lengths']
    cols=DIMS[:-1]
    z=studied[studied.ell==.25].merge(studied[studied.ell==4],on=cols,suffixes=('_short','_long'),validate='1:1')
    z=z[cols].assign(down=(z.hi_ratio_long<=z.lo_ratio_short),up=(z.lo_ratio_long>=z.hi_ratio_short),fixed_down=(z.bound_hi_long<=z.bound_lo_short),fixed_up=(z.bound_lo_long>=z.bound_hi_short))
    assert len(z)==435 and not (z.up & z.down).any()
    ms={}
    for i,r in z.iterrows():
        key=(r.panel,r.width,r.a,r.c,r.V)
        u=flags[key+(.25,)];v=flags[key+(4.,)]
        diff=v-u
        ms.setdefault(key[:2],np.zeros((15,2,N)))[round(r.a*10)]+=np.stack([u,v])
        b=int((diff>0).sum());c=int((diff<0).sum())
        pv=binomtest(b,b+c,.5).pvalue if b+c else 1.
        z.loc[i,['short_misses','long_misses','new_misses','avoided_misses','p_exact']]=[u.sum(),v.sum(),b,c,pv]
    # Family of all 435 fixed-strength endpoint contrasts, including the course-mean control.
    z['p_adj']=np.minimum(1,z.p_exact*len(z))
    def describe(q):
        means=q.sum(0).mean(1)*100/145
        se=np.sqrt(q.var(2,ddof=1).sum(0)/N)*100/145
        err=np.sqrt((q[:,1]-q[:,0]).var(1,ddof=1).sum()/N)*100/145
        return np.r_[means,np.diff(means),se,err]
    group=[]
    for k,q in ms.items():
        v=z[(z.panel==k[0])&(z.width==k[1])]
        assert len(v)==145
        print(k,'bracket down/up, simultaneous down/up',v[['down','up','fixed_down','fixed_up']].sum().to_list())
        sign=np.sign(v.long_misses-v.short_misses)
        n=[int((sign==a).sum()) for a in [-1,0,1]]
        m=[int(((sign==a)&(v.p_adj<=.05)).sum()) for a in [-1,1]]
        print('miss down/equal/up, significant down/up',n,m)
        group.append([*k,*describe(q)])
    group.append(['resolved_minus_mean',48,*describe(ms['grid145_gamma0_endpoints',48]-ms['mean_control',48])])
    av=pd.DataFrame(group,columns='panel width short long delta se_short se_long se_delta'.split())
    print(av.to_string(index=False))
    return z,av

def main(read,write=True):
    tab,flags=records(read)
    print(tab.assign(censored=np.isinf(tab.hi_ratio)).groupby(['panel','width'])[['n_grid','wall_reversals','decreases','recross','censored']].sum().to_string())
    results=[tab,*paired(tab,flags)]
    if write:
        for n,d in zip(['bounds_p','pairs_p','averages_p'],results):
            d.to_csv(OUT/(n+'.csv'),index=False,float_format='%.15g')
    return results

if __name__=='__main__':
    main(lambda name:(OUT/(name+'.csv')).read_bytes())

