"""Paired dynamic endpoints at two strengths, with all 96 archived draws and the two limiting widths.
The initial 24-pair check at s=2.30 is nested in this panel.
"""
from contact_o import *
from contact_tables_o import one
from plate import fields,mult
from types import SimpleNamespace
def case(params):
    d,g,ell,k,s=params
    t=(d,g,s,k)
    if ell<0: # third time cap for the tie-sensitive course observed in the two-cap panel
        t=(8,1,1.90,k);mode='quarter'
        solve(t,dt=.00125,mode=mode)
        return
    mode='ell025' if ell<1 else 'ell4'
    if filename(t,mode).with_suffix('.csv').exists():return
    eps=np.random.default_rng(7741982+d).standard_normal((1,78,48))
    assert np.array_equal(mult(fields(eps,1.),.15)[0],inputs(d,1))
    Y=mult(fields(eps,ell),.15)[0].reshape(78,48//g,g).mean(axis=2)
    a=start(t,Y);n=a[1]
    np.savez(filename(t,mode+'_initial'),held=n,res=a[5])
    solve(t,data=a,mode=mode)
def result(tasks):
    records=[];earliest=[]
    for d,g,ell,k,s in tasks:
        t=(d,g,s,k)
        if ell<0:
            t=(8,1,1.9,k);mode='quarter'
            p=pd.read_csv(filename(t,mode).with_suffix('.csv'))
            p.to_csv(OUT/'quarter_o.csv',index=False);print('quarter',p.course.max(),p.loc[p.contact==1,'strip'].tolist(),flush=True);continue
        mode='ell025' if ell<1 else 'ell4'
        with np.load(filename(t,mode+'_initial').with_suffix('.npz')) as a:
            n=a['held'];assert a['res'].max()<2e-9
        q=pd.DataFrame(dict(strip=np.arange(len(n)),held=n))
        u=pd.read_csv(filename(t,mode).with_suffix('.csv'),float_precision='round_trip')
        v=one(t[:3],u,q,dict2record(n),mode=mode)
        records.append(dict(ell=ell,**v))
        u['ell']=ell;earliest.append(u)
    d=pd.DataFrame(records);d.to_csv(OUT/'ends_o.csv',index=False)
    pd.concat(earliest,ignore_index=True).to_csv(OUT/'ends_episodes_o.csv',index=False)
    for s,u in d.groupby("s"):
        print(s)
        show(u)
class dict2record(dict):
    def __init__(self,n):
        super().__init__(index=int(np.argmin(n)))
        self.layers=int(np.min(n))
def show(d):
    for key in ['first','contact_course']:
        b=d.pivot(index=['group','draw'],columns='ell',values=key)
        for g,q in b.groupby(level=0):
            r=q[4.]-q[.25]
            print(key,g,len(q),int((r<0).sum()),int((r==0).sum()),int((r>0).sum()),r.mean())
if __name__=='__main__':
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    jobs=[(8,1,-1,k,1.90)]+[(d,g,e,k,s) for s in [2.30,1.90] for d in range(1,97) for e in [.25,4.] for g in [1,48]]
    t0=time.time()
    def cost(j):
        d,g,e,k,s=j
        if g==1 and s<2 and e>1:return -4
        if g==1 and s<2:return -3
        if g==1:return -2
        return -1
    jobs.sort(key=cost)
    with ThreadPoolExecutor(int(os.environ.get('END_WORK','5'))) as pool:
        schedule={pool.submit(case,j):j for j in jobs}
        errors=[]
        for i,f in enumerate(as_completed(schedule)):
            try:f.result()
            except Exception as exc:
                print('Failed',schedule[f],exc,flush=True)
                errors.append(schedule[f])
                continue
            if i<3 or i%5==4:print(i+1,schedule[f][:3],time.time()-t0,flush=True)
    assert not errors,errors
    result(jobs)

