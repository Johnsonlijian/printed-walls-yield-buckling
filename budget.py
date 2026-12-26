"""Account for changes in reference configuration between motion episodes.
Reassemble elastic and gravitational energies from the restart states, separately
from the work residual in discrete.py. Dimensionless. One complete history.
"""
from paths import *
def potential(w,q,H):
    e=w.S@q;c=w.C@q
    b=w.y[None,None,:]
    eps=e[:,None,None]+c[:,None,None]*b
    D=w.E[:,:,None]
    return (.5*D*((eps-H[0]+H[1])**2+w.hard*np.maximum(0,eps-w.lock)**2)).mean(axis=(1,2)).sum()*w.h
def run():
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    kw=dict(k=k)
    n,j,g,last,M=controlling(0,1,kw)
    a,q,H,work=last
    Ubegin=potential(a,q,H);Gbegin=a.height_energy(q)
    rows=[]
    for episode in range(22):
        a,q,H,work=last
        Uold=potential(a,q,H);Gold=a.height_energy(q)
        # Reconstruct the zero-mass state of the new course at new ages.
        b=Wall(M[:a.n+1],M[:a.n+1],**kw)
        J=b.empty
        for new,old in zip(J,H):new[:-1]=old
        initial=np.r_[q,0.,q[-1]]
        b.mass[:-1]=a.mass;b.mass[-1]=0.;b.d[:-1]=a.d;b.d[-1]=0.
        Uage=potential(b,initial,J)
        assert abs(Gold-b.height_energy(initial))<1e-12
        qs,Hs,preD,U0,_=eq(b,initial,J)
        G0=b.height_energy(qs)
        Pr=Gold-G0+Uage-U0-preD
        rr,_,(w,x,V,total)=continue_course(last,M,M,kw,duration=165 if episode==0 else 95)
        r=rr[-1]
        assert abs(r['initial_U']-U0)<1.e-10
        Ge=w.height_energy(x);Ue=potential(w,x,V)
        assert abs(Ue-r['elastic'])<1e-11
        K=r['kinetic'];Qe=0.;postD=0.
        if r['gap']>0:
            q2,H2,postD,U2,_=eq(w,x,V)
            G2=w.height_energy(q2);Qe=Ge-G2+Ue+K-U2-postD
            last=w,q2,H2,total+postD
            assert K<=1e-7
        # Insertion potential = change in gravitational potential plus work of gravity.
        Gin=Ge-G0+r['gravity']
        rows.append(dict(course=w.n,Uold=Uold,Gold=Gold,age=Uage-Uold,relax=Pr,pre_plastic=preD,
             initial_G=G0,initial_U=U0,gravity=r['gravity'],G_added=Gin,kinetic_in=r['incoming'],
             plastic=r['plastic_increment'],damping=r['dissipation'],Uend=Ue,Gend=Ge,K=K,
             step_error=r['error'],projection=Qe,post_plastic=postD,endgap=r['gap']))
        print(w.n,Pr,Qe,flush=True)
        if r['gap']<=0:break
    d=pd.DataFrame(rows)
    assert r['gap']<=0
    s=d.sum()
    A=Ubegin+Gbegin+s.age+s.G_added+s.kinetic_in
    B=Ue+Ge+K+s.pre_plastic+s.plastic+s.post_plastic+s.damping
    residual=A-B
    err=residual-s.relax-s.projection
    assert abs(err)<1.e-8 and abs(err-s.step_error)<1.e-11
    d.to_csv(OUT/'budget.csv',index=False)
    print(s,'total before reset terms',residual,'after',err,flush=True)
if __name__=='__main__':run()
