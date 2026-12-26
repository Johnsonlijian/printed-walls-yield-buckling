"""Growth-station contrasts, a fresh full panel and simultaneous median intervals.
All strengths, material laws and correlation lengths are fixed before simulation.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.stats import binom
from plate import OUT,fields,mult,buck,critical
from concurrent.futures import ProcessPoolExecutor
ELLS=[.25,.5,1.,2.,4.]
V=[.05,.10,.15,.20,.25]
C=[.1,1.424]
N=2048
SEED=202612240
K=725
# [X_(j), X_(N+1-j)]. For a continuous distribution, lower tail error is P{Bin(n,.5) <= j-1}.
J=int(binom.ppf(.05/(2*K),N,.5))
assert binom.cdf(J-1,N,.5)<=.05/(2*K)<binom.cdf(J,N,.5)
def repeat(k):
    x=k/10
    e=np.random.default_rng(SEED+k).normal(size=(N,78,48))
    out=[]
    for ell in ELLS:
        g=fields(e,ell)
        for v in V:
            m=mult(g,v)
            b=buck(m,x,round(40+19*x-2*x*x),(5,6))
            for c in (C if k else C[:1]):
                t=np.sort(critical(b,m,x*c))
                out.append([x,c,v,ell,SEED+k,N,J,t[J-1],np.median(t),t[-J]])
    print('Station',k,flush=True)
    return out
def summarize(primary,repeat):
    assert np.allclose(primary.query('xi==0 and c==0.1').sort_values(['v','ell']).q50,
                       primary.query('xi==0 and c==1.424').sort_values(['v','ell']).q50)
    a=primary[(primary.ell>0)&((primary.xi>0)|(primary.c==C[0]))].copy()
    both=a[['xi','c','v','ell','N','q50']].merge(repeat,on=['xi','c','v','ell'],validate='1:1')
    assert len(both)==K and (both.N==1024).all()
    rows=[]
    for key,q in both.sort_values('ell').groupby(['xi','c','v']):
        assert q.ell.tolist()==ELLS
        u=q.q50.to_numpy();b=q.again.to_numpy()
        l=q.lower.to_numpy();h=q.upper.to_numpy()
        rows.append([*key,*u,*b,100*(1-u[-1]/u[0]),100*(1-b[-1]/b[0]),
            int(np.sum(np.diff(u)<0)),int(np.sum(np.diff(b)<0)),
            int(h[-1]<l[0]),int((h[1:]<l[:-1]).sum()),
            100*(1-h[-1]/l[0]),100*(1-l[-1]/h[0])])
    w=['025','05','1','2','4']
    series=pd.DataFrame(rows,columns=['xi','c','v']+['m'+i for i in w]+['repeat'+i for i in w]+
        ['decline_pct','repeat_pct','steps','repeat_steps','separated','steps_separated','min_decline','max_decline'])
    assert len(series)==145
    return series
def diagnostic(interaction,lead):
    d=interaction.loc[(interaction['N']==512)&(interaction['x']==.1)&(interaction.c==1.424)&
        (interaction.e==.005)&(interaction.modes==30)&(interaction.s.isin([1.9,2.22]))].copy()
    d['model']=np.where(d['field'],'F','U')
    d['tangent_count']=np.rint(d.tangent*d.N).astype(int)
    d=d.merge(lead,left_on=['model','s','e'],right_on=['model','strength','e'],validate='1:1')
    assert len(d)==4 and (d.N==d.n).all() and (d['first']*d.N==d.completed).all() and (d.early*d.N==d.lead05).all()
    d['tangent_all_pct']=100*d.tangent_count/d.N
    return d[['s','model','e','N','completed','one_course','lead05','tangent_count','tangent_all_pct']].sort_values(['s','model'],ascending=[True,False])
def report():
    load=lambda n:pd.read_csv(OUT/(n+'.csv'))
    t=summarize(load('sweep'),load('length_repeat'))
    t.to_csv(OUT/'length_series.csv',index=False,float_format='%.12g')
    diagnostic(load('interaction'),load('lead_counts')).to_csv(OUT/'stiffness_probe.csv',index=False)
    print('rank',J,'family bound',2*K*binom.cdf(J-1,N,.5))
    for _,a in t.groupby('v'):
        print(a.v.iloc[0],*(round(a[col].min(),4) for col in ['decline_pct','repeat_pct']),*(round(a[col].max(),4) for col in ['decline_pct','repeat_pct']),a.steps.sum(),a.repeat_steps.sum(),a.separated.sum(),a.steps_separated.sum())
    print(t[['steps','repeat_steps','separated','steps_separated']].sum())
    print('all steps in repeat',(t.repeat_steps==4).sum())
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows=[r for group in pool.map(repeat,range(15)) for r in group]
    t=pd.DataFrame(rows,columns='xi c v ell seed repeat_n rank lower again upper'.split())
    t.to_csv(OUT/'length_repeat.csv',index=False,float_format='%.15g')
    report()

