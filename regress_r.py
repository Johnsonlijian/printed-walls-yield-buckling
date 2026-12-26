"""Independent controls for heterogeneity and reduction to an effective column."""
from dynamic_r import *
from paths import inputs
from asynchronous_p import held_hetero
from discrete import assemble as single
from motion_r import assemble,setup,commit
from plate import buck
import itertools
work=Path(__file__).resolve().parent.parent/'checks';work.mkdir(exist_ok=True)
def regress(p):
    a=inputs(8,1)
    sr,rs,st,marks=path((12,8,2,1,p),(a,a,dict(s=1.9,a=.1,c=1.424,k=K)))
    print('old',p,sr,flush=True)
    goal=pd.read_csv(OUT/'contact_sets.csv',dtype={'I_one_based':str,'J_one_based':str})
    goal=goal[(goal.group==1)&(goal.s==1.9)&(goal.dt==PROFILES[p][0])].iloc[0]
    assert (sr['first'],sr['course'],sr['I'],sr['J'])==(goal['first'],goal.course,goal.I_one_based,goal.J_one_based)
    return sr
def identical():
    e=inputs(8,48);f=np.broadcast_to(e,(78,48)).copy();kw=dict(s=1.9,a=.1,c=1.424,k=K)
    w=path((12,8,2,48,'legacy'),(f,f,kw))[0]
    z=pd.read_csv(OUT/'contact_o.csv')
    v=z[(z.draw==8)&(z.group==48)&(z.s==1.9)].iloc[0]
    print('48 repeated',w, 'old',v['first'],v.contact_course, v.earliest_time_local,flush=True)
    assert w['first']==v['first'] and w['course']==v.contact_course and abs(w['firsttime']-v.earliest_time_local)<.03
    return w
def brute(p):
    a=(12,0,4,48,p)
    u,rs,_,h=path(a,force=True);v,rv,_,z=path(a)
    print('direct vs cached',p,u['first'],v['first'],u['course'],v['course'],u['firsttime'],v['firsttime'],flush=True)
    assert (u['first'],u['course'],u['J'])==(v['first'],v['course'],v['J'])
    assert abs(u['firsttime']-v['firsttime'])<.03
    return dict(profile=p,direct=u['firsttime'],cached=v['firsttime'],course=v['course'],defect1=u['maxerr'],defect2=v['maxerr'])
def checks():
    rng=np.random.default_rng(173)
    records=[]
    for j in range(25):
        ix=(j*29+j//5)%145
        for g in (1,6,48):
            e,y,kw=fields_r(ix,j,j%5,g)
            e=e[:,:g].copy();y=y[:,:g].copy()
            r=growth(e,y,kw['a'],kw['c'],kw['s'],K,.005,78,30,2.e-9)
            ref=held_hetero(e,y,kw['a'],kw['c'],kw['s'],K,.005,78)
            assert r[:4]==ref,(r[:4],ref)
            n=r[0];w=Wall(e[:n],y[:n],**kw)
            q=r[4][:2*n];u,v=r[5][:n],r[6][:n]
            # Explicit comparison of the static residual after growth is recorded with the saved histories.
            err=np.max(abs(w.state(q,(u,v))[0]))
            assert err<2.01e-9,(err,j,g)
            F,W=setup(w.E,w.Y,u,v,w.ten,K,w.tail)
            P=np.zeros(n*6);vel=rng.standard_normal((3,n))*.01
            P[4::6]=rng.normal(size=n);P[5::6]=w.d
            P[::6]=rng.normal(size=n)*(.0005 if j%3 else .05)
            P[1::6]=rng.normal(size=n)*(.0001 if j%3 else .03)
            args=(P,q,u,v,vel,.005,.15,w.h,w.r,w.delta,w.mass,w.I,w.E,w.Y,w.y,w.ten,K,1,w.tail,w.lock,w.hard)
            def part(gd):
                return assemble(*args,F,W,np.any((u+v)>0.,axis=(1,2)),gd,np.empty(n*6),np.empty((21,n*6)),np.empty(n))
            A,B=part(False),part(True)
            delta=[np.max(np.abs(v1-v2)) for v1,v2 in zip(A,B)]
            assert max(delta)<2e-10,delta
            if g==1:
                T=single(*args)
                assert all(np.allclose(aa,bb,rtol=2e-12,atol=2e-12) for aa,bb in zip(A,T[:2]+T[4:]))
            def update(gd):
                x=u.copy();y=v.copy()
                commit(P,q,w.E,w.Y,x,y,w.ten,K,w.tail,w.lock,w.hard,w.h,w.r,w.y,F.copy(),W.copy(),gd)
                return x,y
            dd=max(np.max(np.abs(x-y)) for x,y in zip(update(True),update(False)))
            assert dd<1.e-12
            records.append([ix,j,g,n,err,*delta,dd])
    pd.DataFrame(records,columns='series draw width n static residual jacobian plastic stored omega inc history'.split()).to_csv(work/'regress.csv',index=False)
    print('75 component checks',np.max(np.array(records)[:,4:],axis=0),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:
        f=[pool.submit(regress,p) for p in ('legacy','h','q')]
        f.append(pool.submit(identical));b=pool.submit(brute,'legacy')
        checks()
        pd.DataFrame([i.result() for i in f]).to_csv(work/'regression_paths.csv',index=False)
        pd.DataFrame([b.result()]).to_csv(work/'explicit.csv',index=False)

