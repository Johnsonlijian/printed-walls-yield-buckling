"""Disentangle finite paired brackets from directions supported at common tested levels."""
import pandas as pd
import numpy as np
from scipy.stats import binom
from pathlib import Path
out=Path(__file__).resolve().parent/'results'
grid=[.3,.4,.5,.6,.7,.8,.9,.95,1.,1.05,1.1,1.2,1.4,1.6]

def tabulate(file, panel, regime):
    data=pd.read_csv(out/(file+'.csv'),dtype={'success_bits':str},float_precision='round_trip')
    family=data[['width','a','c','V','ell']+(['panel','regime'] if panel else [])].drop_duplicates()
    J=len(family)*len(grid)
    if panel:data=data[data.panel==panel]
    data=data[(data.width==1)&data.ell.isin([.25,4.])].copy()
    bits=data.success_bits.map(lambda s: int(s,16).bit_count())
    assert (bits==data['n_ok' if panel else 'completed']).all()
    data['count']=bits
    n=4*len(data.success_bits.iloc[0])
    assert all(data.success_bits.str.len()*4==n)
    bound=max(i for i in range(n//2) if 2*J*binom.cdf(i,n,.5)<=.05)
    def limits(g):
        counts=g.set_index('ratio')['count'].sort_index()
        assert counts.index.is_unique
        fixed=counts.loc[grid]
        k=int(np.logical_and.accumulate(fixed.to_numpy()<=bound).sum())
        hi=fixed[fixed>=n-bound]
        return (counts.max()<n/2,grid[k-1] if k else 0.,hi.index.min() if len(hi) else np.inf)
    rows=[]
    for key,g in data.groupby(['a','c','V']):
        ss=limits(g[g.ell==.25]);ll=limits(g[g.ell==4.])
        rows.append((regime,*key,J,bound,ss[0],ll[0],ss[1],ll[2],ss[1]>=ll[2]))
    return pd.DataFrame(rows,columns='regime a c V J low_cutoff short_open long_open short_grid_lower long_grid_upper separated_decrease'.split())

if __name__=='__main__':
    a=tabulate('brackets_o',None,'proportional')
    b=tabulate('decisions_p','grid145_gamma0_endpoints','independent')
    t=pd.concat([a,b],ignore_index=True)
    t.to_csv(out/'scan_cross.csv',index=False,float_format='%.15g')
    print(t.groupby(['regime','J','low_cutoff','short_open','long_open']).separated_decrease.agg(['sum','size']))
