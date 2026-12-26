"""Crossed restart of strip 45 at course 52. Hold each complete history fixed while changing only the next cap."""
from dynamic_r import *
from run_r import location
profiles=('legacy','h','q','eighth')
def at51(source):
    E,Y,kw=fields_r(144,0,4,1)
    e=E[:,44:45].copy();y=Y[:,44:45].copy()
    config=PROFILES[source]
    n,hit,res,status,q,u,v,im,it=growth(e,y,kw['a'],kw['c'],kw['s'],K,.005,78,config[4],config[5])
    assert n==38
    last=Wall(e[:n],y[:n],**kw),q[:2*n].copy(),(u[:n],v[:n])
    with np.load(location((144,0,4,1,source))) as z:
        a=pd.DataFrame(z['episodes'],columns=z['names']).query("strip==44").set_index('course')
    for c in range(n+1,52):
        last,d,_=episode(last,e,y,kw,c==n+1,config)
        assert last is not None and np.isclose(d['tip'],a.loc[c,'tip'],rtol=1e-9,atol=1e-10)
    tip=d['tip'];w,x,H=last
    num=w.points(x)[0][-1]/w.r
    rows=[]
    for step in profiles:
        after,d,_=episode(last,e,y,kw,False,PROFILES[step])
        if step==source:
            for name in ('contact','gap','U','elapsed','plastic','tip'):
                assert np.isclose(d[name],a.loc[52,name],rtol=2e-9,atol=1.e-10),(name,source,d[name],a.loc[52,name])
        rows.append(dict(series=144,li=4,strip=45,course=52,previous=source,new=step,previous_cap=config[0],
               pre_projection_tip51=tip,start_tip=num,peak_previous=max(np.max(v) for v in H),
               cap=PROFILES[step][0],contact=int(after is None),elapsed=d['elapsed'],tip=d['tip'],gap=d['gap'],
               work_error=d['maxerr'],K=d['K'],plastic=d['plastic'],fraction=d['fill']))
    return rows
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        df=pd.DataFrame([s for rows in pool.map(at51,profiles) for s in rows])
    print(df.pivot(index='previous',columns='new',values='contact'))
    df.to_csv(OUT/'restart_matrix_r.csv',index=False)

