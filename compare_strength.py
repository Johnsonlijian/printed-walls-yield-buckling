"""Recalculate the two straight-wall samples and the comparisons in S25, S27 and S28."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binom,binomtest
root=Path(__file__).resolve().parent/'results'
read=lambda s:pd.read_csv(root/(s+'.csv'))
keys=['xi','c','v','ell']
group=keys[:-1]
repeat=read('length_repeat').set_index(keys).sort_index()
ind=read('onset_independent_r').set_index(keys).sort_index()
base=read('length_series').set_index(group).sort_index()
assert ind.index.equals(repeat.index) and (ind.seedE==repeat.seed).all()
assert (repeat.repeat_n==2048).all() and (ind.N==2048).all()
assert (repeat['rank']==934).all() and (ind.J==934).all()
assert np.max(abs(ind.control/repeat.again-1))<4.6e-12
assert np.allclose(repeat.again.unstack(),base[['repeat025','repeat05','repeat1','repeat2','repeat4']],rtol=1.e-10,atol=0)
out=[]
for name,n,ds,col in [('proportional initial',1024,base,None),('proportional repeat',2048,repeat,'again'),('independent',2048,ind,'median')]:
    if col is None:
        m=ds[['m025','m05','m1','m2','m4']].to_numpy()
        steps=ends=''
    else:
        m=ds[col].unstack().to_numpy()
        lo,hi=[ds[k].unstack().to_numpy() for k in ('lower','upper')]
        steps=np.sum(lo[:,:-1]>hi[:,1:])
        ends=np.sum(lo[:,0]>hi[:,-1])
    d=100*(1-m[:,-1]/m[:,0])
    out.append([name,n,len(m),np.sum(np.diff(m,axis=1)<0),d.min(),d.max(),steps,ends])
tab=pd.DataFrame(out,columns='fields draws_per_setting series decreasing_steps min_pct max_pct simultaneous_steps simultaneous_endpoints'.split())
print(tab.to_string(index=False))
tab.to_csv(root/'matched_strength.csv',index=False,lineterminator='\n')
def recount(table,label,cut):
    df=read(table)
    n='completed' if label=='main' else 'n_ok'
    df['bits']=df.success_bits.map(lambda x:int(x,16))
    assert (df.bits.map(int.bit_count)==df[n]).all()
    if 'panel' not in df:df['panel']='proportional'
    J=int(df[label].sum())
    assert 2*J*binom.cdf(cut,256,.5)<=.05<2*J*binom.cdf(cut+1,256,.5)
    rows=[]
    for key,x in df[df.ell.isin([.25,4])&~df.panel.str.startswith('benchmark')].groupby(['panel','width','a','c','V','ell']):
        t=x.sort_values('ratio')
        u=t[t[label]==1]
        assert len(u)==14 and u.ratio.is_unique
        low=u[u[n].gt(cut)].index
        first=next(iter(low),None)
        lastlow=len(u) if first is None else u.index.get_loc(first)
        L=u.iloc[lastlow-1].ratio if lastlow>0 else -np.inf
        U=u.loc[u[n]>=256-cut,'ratio'].min()
        yes=t[t[n]>=128]
        upper=yes.ratio.min() if len(yes) else np.inf
        lower=t.loc[t.ratio<upper,'ratio'].max()
        rows.append([*key,lower,upper,L,U if np.isfinite(U) else np.inf,u.loc[u.ratio==1,'bits'].iloc[0]])
    k=['panel','width','a','c','V']
    v=pd.DataFrame(rows,columns=k+['ell','lo','hi','L','U','passbits'])
    for group,y in v.groupby(k[:2]):
        a,b=[y[y.ell==j].set_index(k).sort_index() for j in (.25,4)]
        assert len(a)==145 and a.index.equals(b.index)
        finite=np.isfinite(a.hi)&np.isfinite(b.hi)
        down=a.L>=b.U;up=a.U<=b.L
        print(group,'sample down/up, resolved down (finite/open), up, touching limits',
              sum(a.lo>=b.hi),sum(a.hi<=b.lo),sum(down&finite),sum(down&~finite),sum(up),
              sum((a.L==b.U)|(a.U==b.L)))
        if group[0].startswith('grid') and group[1]==48:
            pvals=[];d=[]
            for A,B in zip(a.passbits,b.passbits):
                p=(A&~B).bit_count()
                q=(B&~A).bit_count()
                d.append(p-q)
                pvals.append(binomtest(p,p+q).pvalue if p+q else 1.)
            sig=np.array(pvals)<=.05/(3*145)
            d=np.asarray(d)
            print('Miss increases, resolved increases/decreases, mean shift (pp)',sum(d>0),sum(sig&(d>0)),sum(sig&(d<0)),100*d.mean()/256)
recount('brackets_o','main',89)
recount('decisions_p','fixed',90)
