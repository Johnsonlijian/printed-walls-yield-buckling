"""First-event probabilities are evaluated at each wall's own B, not at a contact height."""
from length_series import *
from pathlib import Path
import time
WORK=Path(os.environ.get('WALL_R',str(OUT.parent.parent/'run')))/'onset'
def independent(k):
    dest=WORK/f'k{k:02d}.csv'
    if dest.exists():return k
    a=k/10
    eps=np.random.default_rng(SEED+k).normal(size=(N,78,48))
    strength=np.random.default_rng(2026122590+k).normal(size=(N,78,48))
    rows=[]
    for ell in ELLS:
        ge,gy=fields(eps,ell),fields(strength,ell)
        for v in V:
            e=mult(ge,v);y=mult(gy,v)
            B=buck(e,a,round(40+19*a-2*a*a),(5,6))
            for c in C if k else C[:1]:
                match=np.median(critical(B,e,a*c))
                t=np.sort(critical(B,y,a*c))
                rows.append([a,c,v,ell,match,t[J-1],np.median(t),t[-J],J,N,SEED+k,2026122590+k])
    pd.DataFrame(rows,columns='xi c v ell control lower median upper J N seedE seedY'.split()).to_csv(dest.with_suffix('.tmp'),index=False)
    dest.with_suffix('.tmp').replace(dest)
    return k
def collect():
    df=pd.concat(pd.read_csv(WORK/f'k{k:02d}.csv') for k in range(15))
    base=pd.read_csv(OUT/'length_series.csv')
    data=[]
    for i,row in base.iterrows():
        a,c,v=row.xi,row.c,row.v
        q=df[(df.xi==a)&(df.c==c)&(df.v==v)].sort_values('ell')
        assert list(q.ell)==ELLS
        old=row[['repeat025','repeat05','repeat1','repeat2','repeat4']].to_numpy()
        error=np.max(np.abs(q.control/old-1))
        assert error<1e-10,error
        l,m,h=[q[key].to_numpy() for key in ['lower','median','upper']]
        data.append([i,a,c,v,error,*m,(np.diff(m)<0).sum(),100*(1-m[-1]/m[0]),(h[1:]<l[:-1]).sum(),int(h[-1]<l[0]),100*(1-h[-1]/l[0])])
    t=pd.DataFrame(data,columns='series a c V relative_control_difference m025 m05 m1 m2 m4 steps decline_pct resolved_steps resolved_end min_drop_pct'.split())
    assert len(t)==145 and len(df)==725
    print('primary independent onset',N,J,t.relative_control_difference.max(),t.steps.eq(4).sum(),t.steps.sum(),t.decline_pct.min(),t.decline_pct.max(),t.resolved_end.sum(),t.resolved_steps.sum(),flush=True)
    df.to_csv(OUT/'onset_independent_r.csv',index=False)
    t.to_csv(OUT/'onset_series_r.csv',index=False)
if __name__=='__main__':
    WORK.mkdir(exist_ok=True,parents=True)
    start=time.time()
    with ProcessPoolExecutor(int(os.environ.get('R_B_WORKERS','2'))) as pool:
        for i in pool.map(independent,range(15)):print(i,round(time.time()-start,1),flush=True)
    collect()

