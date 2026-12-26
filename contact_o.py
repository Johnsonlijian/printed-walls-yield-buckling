"""Search every candidate strip up to and including the first detected contact course of a wall.
Times restart at deposition and do not rank previously arrested strips within a course.
"""
from starts_o import *
from march_o import advance,NAMES
from fibre import Wall,eq
from budget import potential
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv,sys,traceback,hashlib
def state(t,j,data):
    M,ns,q,H,W,_,_=data;n=int(ns[j]);M=M[:,j,None].copy();kw=dict(s=t[2],k=t[3])
    w=Wall(M[:n],M[:n],**kw)
    return M,kw,(w,q[j,:2*n].copy(),[x[:n,None,:].copy() for x in H[j]],W[j])
def drift(last,M,kw,first,dt=.005,output=True,force=False):
    base,q,H,work=last;n=base.n+1
    w=Wall(M[:n],M[:n],**kw)
    initial=np.r_[q,0.,q[-1]]
    J=w.empty
    for b,a in zip(J,H):b[:-1]=a
    e0=potential(base,q,H);G0=base.height_energy(q)
    w.mass[:-1]=base.mass;w.mass[-1]=0.;w.d[:-1]=base.d;w.d[-1]=0.
    Uage=potential(w,initial,J)
    sol=eq(w,initial,J)
    if sol is None:raise ValueError(('age',n))
    x,I,preD,U0,err=sol;Gp=w.height_energy(x);Pr=G0-Gp+Uage-U0-preD
    for length in ([165.,245.,405.] if first or force else [95.,165.,245.,405.]):
        q,u,v,vel,marks,values=advance(x.copy(),I[0].copy(),I[1].copy(),w.E,w.Y,w.delta,w.y,w.h,w.r,w.ten,w.k,w.tail,w.lock,w.hard,
                        U0,dt,.15,.005,length,length>140.,output)
        d=dict(zip(NAMES,values));f=d['fill']
        w.mass[-2:]=w.h*.5*np.array([1+f,f]);w.I[-1]=w.h*w.r**2/12*f
        w.d[:-1]=base.d+w.h*f;w.d[-1]=w.h*.5*f
        end=d['gap']<=0
        if end:break
        if d['horizontal']>0 and f<1:raise ValueError(('arrested partial fill',n,f))
        a=eq(w,q,[u,v])
        if a and d['K']<=1.e-7:break
    else:raise ValueError(('unresolved',n,d['elapsed'],d['K'],d['tip']))
    Ge=w.height_energy(q);Ue=potential(w,q,[u,v]);kin=w.kinetic(vel)
    assert abs(Ue-d['U'])<2.e-11 and abs(kin-d['K'])<2.e-11
    pos=w.position(q);gap=np.min(pos[1]-w.r/2*abs(np.sin(q[1::2])))
    assert abs(gap-d['gap'])<1.e-10 and abs(pos[0,-1]/w.r-d['tip'])<1.e-10
    assert d['maxerr']<1.e-8 and d['maxres']<2.e-10 and d['maxcompat']<2.e-14
    Qe=postD=settle=0.;nxt=None
    if not end:
        q2,H2,postD,U2,_=a;Qe=Ge-w.height_energy(q2)+Ue+kin-U2-postD
        settle=abs(w.points(q2)[0][-1]/w.r-d['tip'])
        nxt=w,q2,H2,work+preD+d['plastic']+postD
    d.update(course=n,contact=int(end),Uold=e0,Gold=G0,age=Uage-e0,relax=Pr,pre_plastic=preD,initial_G=Gp,initial_U=U0,
       G_added=Ge-Gp+d['gravity'],Gend=Ge,projection=Qe,post_plastic=postD,settle=settle,cap=dt,hold=length,plastic_max=max(u.max(),v.max()))
    return nxt,d,marks
def read(t):
    with np.load(name(t)) as f:return [f['arr_'+str(j)] for j in range(7)]
def filename(t,mode='base'):
    return WORK/(mode+'_%d_%d_%d'%(t[0],t[1],round(t[2]*100)))
def solve(t,data=None,dt=.005,mode='base',save=True):
    if save and filename(t,mode).with_suffix('.csv').exists():return
    a=read(t) if data is None else data
    rows=[];history={};cont={};ns=a[1]
    for n in range(int(ns.min())+1,len(a[0])+1):
        active=sorted(set(np.flatnonzero(ns==n-1))|set(cont))
        contact=[]
        for j in active:
            fresh=j not in cont
            M,kw,last=state(t,j,a) if fresh else cont[j]
            assert last[0].n==n-1
            nxt,d,marks=drift(last,M,kw,fresh and t[1]==1,dt)
            d=dict(draw=t[0],group=t[1],s=t[2],strip=j,first=int(ns[j]+1),**d);rows.append(d)
            history['j%d_n%d'%(j,n)]=marks
            if nxt is None:contact.append(j)
            else:cont[j]=(M,kw,nxt)
        if contact:break
    else:raise ValueError(('no contact',t))
    if save:
        path=filename(t,mode)
        np.savez(path,**history)
        with path.with_suffix('.tmp').open('w',newline='') as file:
            w=csv.DictWriter(file,list(rows[0]));w.writeheader();w.writerows(rows)
        path.with_suffix('.tmp').replace(path.with_suffix('.csv'))
    return rows
def test():
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    t=(0,1,1.9,k)
    a=start(t)
    for j in [13,13,0]:
        u=time.time();nx,d,m=drift(state(t,j,a)[2],a[0][:,j,None].copy(),dict(s=t[2],k=k),True)
        print('test',j,time.time()-u,[d[i] for i in ['course','gap','elapsed','maxres','maxerr','steps','tip','K','cuts']],flush=True)
        if j==13:assert d['contact'] and d['course']==34 and abs(d['elapsed']-33.93632)<.01
def bulk():
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0];t0=time.time()
    jobs=[(i,g,s,k) for i in range(1,97) for g in (1,6,48,0) for s in [1.90,2.30]]
    jobs=[t for t in jobs if not filename(t).with_suffix('.csv').exists()]
    jobs.sort(key=lambda t:(t[0]%8,t[0],t[1],t[2]))
    errs=0
    if not jobs:return
    with ThreadPoolExecutor(int(os.environ.get('WALL_WORKERS','14'))) as pool:
        jobs={pool.submit(solve,j):j for j in jobs}
        for i,key in enumerate(as_completed(jobs)):
            try:
                z=key.result()
                if i<6 or (i+1)%16==0:print(i+1,jobs[key][:3],len(z),z[-1]['course'],round(time.time()-t0,2),'sec, errors',errs,flush=True)
            except Exception:
                errs+=1;print('ERROR',jobs[key],flush=True);traceback.print_exc()
    print('complete',len(jobs),errs,time.time()-t0)
    assert not errs
if __name__=='__main__':
    if 'test' in sys.argv:test()
    else:
        if 'checkrun' in sys.argv:test()
        bulk()

