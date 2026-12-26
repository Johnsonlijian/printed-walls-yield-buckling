"""Simulated paired paths. The reference s_r is unchanged over lengths and widths."""
import os,sys,time,io,csv,traceback,json,hashlib,threading
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from fibre import Wall
from age_r import recover
from plate import fields,mult,OUT
from budget import potential
from motion_r import growth,advance,NAMES
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import pandas as pd
K=float(pd.read_csv(OUT/'material.csv').slope.iloc[0])
SET=list(pd.read_csv(OUT/'length_series.csv').itertuples())
LEVELS=(.25,.5,1.,2.,4.)
# settings give time cap, after-ramp cap, dynamic iterations, tolerance factor, static iterations and static tolerance
PROFILES={'legacy':(.005,.00125,18,1.,30,2.e-9),'h':(.0025,.00125,18,1.,30,2.e-9),'q':(.00125,.00125,18,1.,30,2.e-9),
          'a':(.08,.08,18,1.,30,2.e-9),'b':(.04,.04,18,1.,30,2.e-9),'c':(.02,.02,18,1.,30,2.e-9),'d':(.01,.01,18,1.,30,2.e-9)}
PROFILES.update({'eighth':(.000625,.000625,18,1.,30,2.e-9),'iter':(.005,.00125,36,1.,60,2.e-9),'tol':(.005,.00125,36,.25,60,5.e-10),
                 'tight':(.0025,.00125,36,.25,60,5.e-10),'dynamic':(.005,.00125,36,1.,30,2.e-9),
                 'loose':(.01,.00125,18,1.,30,2.e-9),'guard':(.005,.00125,36,.25,30,2.e-9)})
@lru_cache(maxsize=160)
def noise(k,draw):
    # Advance the unaltered numpy generator in blocks. draw=0 is the first random wall.
    def nxt(seed):
        g=np.random.default_rng(seed+k)
        for _ in range(draw):g.standard_normal((78,48))
        return g.standard_normal((1,78,48))
    return nxt(2026122450),nxt(2026122490)
def fields_r(series,draw,li,g):
    z=SET[series]; k=round(z.xi*10);ell=LEVELS[li]
    E,Y=(mult(fields(a,ell),z.v)[0] for a in noise(k,draw))
    return E,Y,dict(a=z.xi,c=z.c,s=z.m1,k=K)
def equil(w,q,H,ni,tol):
    q=q.copy()
    for it in range(ni):
        R,A,_,H2,d,U=w.state(q,H)
        er=np.max(abs(R))
        if er<tol:
            try:np.linalg.cholesky(A)
            except np.linalg.LinAlgError:return
            return q,H2,d,U,er,it+1
        try:v=np.linalg.solve(A,-R)
        except np.linalg.LinAlgError:return
        if not np.isfinite(v).all() or np.max(abs(v))>3:return
        q+=v
def episode(last,E,Y,kw,first,config,trace=True,force=False):
    dt,post,ni,tolf,ns,stol=config
    base,q,H=last;n=base.n+1
    w=Wall(E[:n],Y[:n],**kw)
    initial=np.r_[q,0.,q[-1]]
    J=w.empty
    for b,a in zip(J,H):b[:-1]=a
    e0=potential(base,q,H);G0=base.height_energy(q)
    w.mass[:-1]=base.mass;w.mass[-1]=0.;w.d[:-1]=base.d;w.d[-1]=0.
    Uage=potential(w,initial,J)
    sol=equil(w,initial,J,ns,stol)
    agesteps=0;preimb=0.
    if sol is None:sol,agesteps,preimb=recover(w,initial,J,ns,stol)
    x,I,preD,U0,err,it=sol;Gp=w.height_energy(x);Pr=G0-Gp+Uage-U0-preD
    attempts=0
    for length in ([165.,245.,405.,805.,1605.,2405.] if first else [95.,165.,245.,405.,805.,1605.,2405.]):
        attempts+=1
        q,u,v,vel,marks,values=advance(x.copy(),I[0].copy(),I[1].copy(),w.E,w.Y,w.delta,w.y,w.h,w.r,w.ten,w.k,w.tail,w.lock,w.hard,
                        U0,dt,.15,.005,length,length>140.,trace,ni,2.e-10*tolf,2.e-14*tolf,post,force)
        d=dict(zip(NAMES,values));f=d['fill']
        w.mass[-2:]=w.h*.5*np.array([1+f,f]);w.I[-1]=w.h*w.r**2/12*f
        w.d[:-1]=base.d+w.h*f;w.d[-1]=w.h*.5*f
        end=d['gap']<=0
        if end:break
        if d['horizontal']>0 and f<1:raise ValueError(('arrested partial fill',n,f))
        a=equil(w,q,[u,v],ns,stol)
        if a and d['K']<=1.e-7:break
        # A persistent residual after the 2405-unit observation requires finer time integration.
        # Recompute the entire episode from the same incoming state and enforce the same arrest test.
        # Report the actual cap in the episode. Discarded attempts are not accepted physical steps.
        if length>=405. and d['K']>1.e-7 and dt>post:
            return episode(last,E,Y,kw,first,(post,post,ni,tolf,ns,stol),trace,force)
    else:raise ValueError(('unresolved',n,d['elapsed'],d['K'],d['tip']))
    Ge=w.height_energy(q);Ue=potential(w,q,[u,v]);kin=w.kinetic(vel)
    pos=w.position(q);gap=np.min(pos[1]-w.r/2*abs(np.sin(q[1::2])))
    assert abs(Ue-d['U'])<2.e-11 and abs(kin-d['K'])<2.e-11,(Ue,d['U'],kin,d['K'])
    assert abs(gap-d['gap'])<1.e-10 and abs(pos[0,-1]/w.r-d['tip'])<1.e-10
    assert d['maxerr']<1.e-8 and d['maxres']<2.e-10*tolf and d['maxcompat']<2.e-14*tolf,(d['maxerr'],d['maxres'],d['maxcompat'])
    assert d['gap']>=-1.01e-4 and d['plastic']>=-1.e-12 and d['damping']>=0.
    Qe=postD=settle=er2=it2=0.;nxt=None
    if not end:
        q2,H2,postD,U2,er2,it2=a;Qe=Ge-w.height_energy(q2)+Ue+kin-U2-postD
        settle=abs(w.points(q2)[0][-1]/w.r-d['tip'])
        nxt=w,q2,H2
    d.update(course=n,contact=int(end),Uold=e0,Gold=G0,age=Uage-e0,relax=Pr,pre_plastic=preD,initial_G=Gp,initial_U=U0,
       G_added=Ge-Gp+d['gravity'],Gend=Ge,projection=Qe,post_plastic=postD,settle=settle,cap=dt,hold=length,plastic_max=max(u.max(),v.max()),
       age_recovery=agesteps,age_unbalance=preimb,repeat=attempts,preiter=it,postiter=it2,eqerr=max(err,er2))
    return nxt,d,marks
def path(job,alternate=None,trace=True,force=False):
    series,draw,li,g,profile=job
    config=PROFILES[profile]
    E,Y,kw=fields_r(series,draw,li,g) if alternate is None else alternate
    ns=[];starts=[];meta=[]
    for j in range(48//g):
        e=E[:,j*g:(j+1)*g].copy();y=Y[:,j*g:(j+1)*g].copy()
        n,yld,res,status,q,dp,dn,im,its=growth(e,y,kw['a'],kw['c'],kw['s'],kw['k'],.005,78,config[4],config[5])
        ns.append(n);meta.append((j,n,yld,res,status,im,its))
        starts.append((e,y,q[:2*n].copy(),(dp[:n],dn[:n])))
    ns=np.array(ns);first=ns.min()+1
    rows=[];history={};cont={}
    for n in range(first,79):
        active=sorted(set(np.flatnonzero(ns==n-1))|set(cont))
        contact=[]
        for j in active:
            e,y,q,H=starts[j]
            fresh=j not in cont
            if fresh:
                base=Wall(e[:n-1],y[:n-1],**kw)
                last=base,q,H
            else:last=cont[j]
            assert last[0].n==n-1
            nxt,d,marks=episode(last,e,y,kw,fresh and g==1,config,trace,force)
            rows.append(dict(strip=int(j),first=int(ns[j]+1),**d))
            if trace:history['j%d_n%d'%(j,n)]=marks
            if nxt is None:contact.append(int(j))
            else:cont[j]=nxt
        if contact:break
    else:raise ValueError(('no contact',job))
    I=set(np.flatnonzero(ns==ns.min()));J=set(contact)
    assert len(rows)==sum(max(n-v,0) for v in ns)
    key=lambda z:'+'.join(str(int(j)+1) for j in sorted(z))
    sr=dict(series=series,draw=draw,li=li,width=g,profile=profile,a=kw['a'],c=kw['c'],s_ref=kw['s'],V=SET[series].v,ell=LEVELS[li],
        first=int(first),course=int(n),lag=int(n-first),I=key(I),J=key(J),disjoint=int(I.isdisjoint(J)),episodes=len(rows),
        steps=int(sum(d['steps'] for d in rows)),maxerr=max(d['maxerr'] for d in rows),maxres=max(d['maxres'] for d in rows),maxit=max(d['maxit']+1 for d in rows),
        eqmax=max(z[3] for z in meta),eqit=max(z[5] for z in meta),bad=int(sum(d['bad'] for d in rows)),cuts=int(sum(d['cuts'] for d in rows)),
        age_recovered=sum(d['age_recovery']>0 for d in rows),age_release=sum(d['age_recovery']<0 for d in rows),firsttime=min(d['elapsed'] for d in rows if d['contact']),fill=min(d['fill'] for d in rows if d['contact']))
    return sr,rows,np.array(meta),history

def trial(job):
    t=time.perf_counter()
    try:
        s,rows,m,h=path(job)
        print(job, *[round(s[a],7) for a in ['first','course','episodes','steps','bad','maxit','firsttime']],s['maxerr'],round(time.perf_counter()-t,3),flush=True)
        return s
    except Exception:
        print('FAIL',job,traceback.format_exc(),flush=True)
if __name__=='__main__':
    print('trial: job first course episodes steps bad maxit firsttime maxerr duration',flush=True)
    tasks=[(s,0,l,g,p) for s in [12,0,144,64,134] for l in [0,4] for g in (1,48) for p in ['a','c']]
    with ThreadPoolExecutor(14) as pool:
        list(pool.map(trial,tasks))

