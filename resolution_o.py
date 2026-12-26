"""Local resolution checks: demonstration with multiple interruptions and one 8-case panel from draw 8.
The checks do not imply convergence of every trajectory in the 768-case panel.
"""
from contact_o import *
from concurrent.futures import ThreadPoolExecutor
def compare(t):
    d,g,s,k=t
    if d==0:
        z=solve(t,data=start(t),save=False)
        p=pd.DataFrame(z);q=pd.read_csv(OUT/'all_episodes.csv').query('course<=34')
        pairs=p.merge(q,on=['strip','course'],suffixes=('_new','_ref'),validate='1:1')
        assert len(p)==len(q)==len(pairs) and (pairs.contact_new==pairs.contact_ref.astype(int)).all()
        o=pairs[['strip','course','elapsed_new','elapsed_ref','tip_new','tip_ref','contact_new','contact_ref','maxerr_new','maxerr_ref','K_new','K_ref']].copy()
        o.to_csv(OUT/'solver_o.csv',index=False)
        print('Demonstration',len(p),'elapsed',abs(pairs.elapsed_new-pairs.elapsed_ref).max(),'max change in tip',abs(pairs.tip_new-pairs.tip_ref).max(),flush=True)
        return None
    q=pd.read_csv(filename(t).with_suffix('.csv'))
    u=pd.DataFrame(solve(t,dt=.0025,save=False))
    def info(m):
        a=m[m.contact==1]
        return [m.course.max(),len(m),len(a),'+'.join(map(str,sorted(a.strip))),a.elapsed.min(),m.maxerr.max(),m.maxres.max()]
    print(d,g,s,info(q)[:4],info(u)[:4],flush=True)
    return [d,g,s,*info(q),*info(u)]
if __name__=='__main__':
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    tasks=[(0,1,1.9,k)]+[(8,g,s,k) for s in [1.9,2.3] for g in [1,6,0,48]]
    with ThreadPoolExecutor(4) as pool:t=list(pool.map(compare,tasks))
    cols='course episodes n winners earliest error residual'.split()
    a=pd.DataFrame(t[1:],columns=['draw','g','s']+cols+['half_'+u for u in cols])
    a.to_csv(OUT/'resolution_o.csv',index=False)
    print(a[['g','s','course','n','half_course','half_n']].to_string(index=False))

