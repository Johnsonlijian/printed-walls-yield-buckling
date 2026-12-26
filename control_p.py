"""Within-course contrast at matched means. Monte Carlo calculations retain shared draws."""
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent/'results'
def evaluate(read,write=True):
    tab=pd.read_csv(BytesIO(read('bounds_p')),float_precision='round_trip')
    def shared(t):
        return t[(t.width==48)&(t.panel!='benchmark_5lengths')]
    b=shared(tab).pivot(index=['a','c','V','ell'],columns='panel',values=['lo_ratio','hi_ratio'])
    assert list(b.lo_ratio.columns)==['grid145_gamma0_endpoints','mean_control']
    lo=(b.lo_ratio.iloc[:,0]-b.hi_ratio.iloc[:,1]).unstack()
    hi=(b.hi_ratio.iloc[:,0]-b.lo_ratio.iloc[:,1]).unstack()
    out=pd.DataFrame(dict(short_lo=lo[.25],short_hi=hi[.25],long_lo=lo[4],long_hi=hi[4],
                        diff_lo=lo[.25]-hi[4],diff_hi=hi[.25]-lo[4])).reset_index()
    print(len(out),'series, short penalty exceeds long by numerical brackets:',sum(out.diff_lo>0))
    print(out.iloc[:,3:].mean().round(6).to_string())
    raw=shared(pd.read_csv(BytesIO(read('decisions_p')),dtype={'success_bits':str}))
    raw=raw[raw.fixed==1]
    x=np.sort(raw.ratio.unique())
    assert len(x)==14 and len(raw)==145*4*14
    z=np.zeros((15,2,2,14,256))
    for key,g in raw.groupby(['a','c','V','panel','ell']):
        u=g.sort_values('ratio')
        assert np.array_equal(u.ratio,x)
        ok=np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(w),np.uint8)) for w in u.success_bits])
        z[round(key[0]*10),int(key[3]=='mean_control'),int(key[4]==4)]+=1-ok
    # Extra misses due to retained heterogeneity. Positive = more misses at short length.
    delta=z[:,0]-z[:,1]
    diff=delta[:,0]-delta[:,1]
    mu=lambda w:w.sum(0).mean(-1)*100/145
    se=lambda w:np.sqrt(w.var(-1,ddof=1).sum(0)/256)*100/145
    d=pd.DataFrame(dict(ratio=x,extra_short=mu(delta[:,0]),extra_long=mu(delta[:,1]),contrast=mu(diff),mcse=se(diff)))
    d.loc[len(d)]=[np.nan,*mu(delta.mean(2)),mu(diff.mean(1)),se(diff.mean(1))]
    print('Mean across fixed levels',d.tail(1).to_string(index=False))
    if write:
        for name,frame in [('control_p',out),('level_p',d)]:
            frame.to_csv(OUT/(name+'.csv'),index=False,float_format='%.15g')
    return out,d
if __name__=='__main__':evaluate(lambda n:(OUT/(n+'.csv')).read_bytes())

