"""Matched resolution check of the onset/softening diagnostic. Keep the 48 material cells unchanged."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from interaction import experiment
from plate import OUT
import pandas as pd
def job(arg):
    model,s,order=arg
    trials=experiment(model=='F',.1,1.424,s,order=order,N=512)
    t=next(v for v in trials if v['e']==.005)
    a=[int(round(t[k]*t['N'])) for k in ('first','early','tangent')]
    print(model,s,order,a,flush=True)
    return [model,s,t['e'],t['N'],order[0]*order[1],*a]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        values=list(pool.map(job,[(model,s,order) for order in [(5,6),(8,9),(10,11)] for model in ['U','F'] for s in (1.90,2.22)]))
    d=pd.DataFrame(values,columns='model s e N modes before early tangent'.split())
    b=pd.read_csv(OUT/'stiffness_probe.csv')
    m=d[d.modes==30].merge(b,on=['model','s','N','e'],validate='1:1')
    assert len(m)==4 and (m.before==m.completed).all() and (m.early==m.lead05).all() and (m.tangent==m.tangent_count).all()
    d.to_csv(OUT/'tangent_order.csv',index=False)

