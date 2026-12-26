"""Discrete work for a finite-rotation stripe.
The strain is linear in the nodal variables. The constitutive stress used for
work is integrated over the increment, including yield and compaction crossings.
The mixed solve uses velocity and the running inertial resultant as additional
unknowns. The endpoint stress and two plastic histories remain physical states.
"""
from fibre import *
from scipy.linalg import solve_banded

@njit
def secant(x,de,D,Y,p,n,rt,k,band,tail,lock,hard):
    # x is the old strain; p,n are positive in the two loading directions
    a=D*(x-p+n)
    trial=a+D*de
    sg=1. if trial>=0 else -1.
    cap=Y if sg>0 else Y*rt
    bot=cap*tail if sg>0 else 0.
    H=cap/(1./k+cap/D)/band if k>0 else 0.
    past=p if sg>0 else n
    start=max(bot,cap-H*past)
    excess=abs(trial)-start
    dp=0.;wp=0.;b=trial
    sbar=.5*(a+b); tbar=.5*D
    if excess>0:
        dp=min(excess/(D-H),(abs(trial)-bot)/D)
        if sg>0:p+=dp
        else:n+=dp
        end=max(bot,cap-H*(past+dp))
        b=sg*end
        down=min(dp,(start-bot)/H) if H>0 else dp
        wp=.5*(start+end)*down+bot*(dp-down)
        # Avoid subtracting nearly equal large stored energies
        if abs(de)>1.e-13:
            sbar=(.5*(a+b)*(de-sg*dp)+wp)/de
            tbar=(b-sbar)/de
        else:
            sbar=.5*(a+b)
            tbar=-.5*D*H/(D-H) if end>bot else 0.
    el=.5*b*b/D
    x0=x-lock;x1=x0+de;K=hard*D
    if x0>0 and x1>0:
        sbar+=.5*K*(x0+x1);tbar+=.5*K
    elif x1>0:
        v=x1/de
        sbar+=.5*K*x1*v;tbar+=K*v*(1-.5*v)
    elif x0>0:
        v=-x0/de
        sbar+=.5*K*x0*v;tbar+=.5*K*v*v
    el+=.5*K*max(0.,x1)**2
    return sbar,tbar,p,n,wp,el

@njit
def assemble(P,q,u,v,vel,dt,eta,h,r,delta,mass,I,E,Y,y,rt,k,band,tail,lock,hard):
    n=len(mass)
    R=np.zeros(6*n);A=np.zeros((21,n*6))
    U=u.copy();V=v.copy()
    omega=np.zeros(n)
    diss=0.;we=0.;inc=0.
    beta=2/dt+eta
    for j in range(n):
        i=6*j
        e0=q[j*2]; a0=q[2*j-1] if j>0 else 0.
        t0=.5*(q[j*2+1]+a0)
        de=P[i]; dleft=P[i-5] if j>0 else 0.
        dteta=.5*(P[i+1]+dleft)
        omega[j]=dteta/dt
        ebar=e0+.5*de
        mid=t0+.5*dteta;u0=.5*dteta
        sm=np.sin(mid);cm=np.cos(mid)
        cs=np.cos(u0)
        if abs(u0)<1e-4:
            sinc=1-u0*u0/6+u0**4/120
            ds=-u0/3+u0**3/30
        else:
            sinc=np.sin(u0)/u0;ds=(cs-sinc)/u0
        xx=(1-ebar)*sm+delta[j]*cm;zz=(1-ebar)*cm-delta[j]*sm
        gxe=-sm*cs;gze=-cm*cs;gxt=zz*sinc;gzt=-xx*sinc
        sf=np.sin(t0+dteta);cf=np.cos(t0+dteta)
        zf=(1-e0-de)*cf-delta[j]*sf;xf=(1-e0-de)*sf+delta[j]*cf
        Fx=P[i+4];Fz=P[i+5]
        # Increment compatibility, two Cartesian components, then nodal momentum
        for c in range(2):
            g=gxe if c==0 else gze
            b=gxt if c==0 else gzt
            vb=P[i+2+c]
            L=i+2+c;J=i+4+c
            R[L]=dt*(vb-(P[L-6] if j>0 else 0.))-h*(g*de+b*dteta)
            A[10,L]=dt
            A[10+L-i,i]=h*(sf if c==0 else cf)
            ang=-.5*h*(zf if c==0 else -xf)
            A[10+L-i-1,i+1]=ang
            if j>0:
                A[16,L-6]=-dt
                A[10+L-i+5,i-5]=ang
            R[J]=P[J]-(P[J+6] if j+1<n else 0.)-mass[j]*(beta*vb-2*vel[c,j]/dt+c)
            A[10,J]=1.
            A[12,L]=-mass[j]*beta
            if j+1<n:A[4,J+6]=-1.
        N=0.;M=0.;T=0.;B=0.;G=0.
        for l in range(len(y)):
            arm=r*y[l]/h
            x=e0+arm*(q[2*j+1]-a0)
            d=de+arm*(P[i+1]-dleft)
            s,t,pu,pv,wp,el=secant(x,d,E[j,0],Y[j,0],u[j,0,l],v[j,0,l],rt,k,band,tail,lock,hard)
            U[j,0,l]=pu;V[j,0,l]=pv
            diss+=wp;we+=el;inc=max(inc,abs(d))
            N+=s;M+=s*arm;T+=t;B+=t*arm;G+=t*arm*arm
        scale=h/len(y)
        R[i]=scale*N+h*(gxe*Fx+gze*Fz)
        A[10,i]=scale*T
        A[6,i+4]=h*gxe;A[5,i+5]=h*gze
        dEt=.5*h*(-cf*Fx+sf*Fz)
        dTe=.5*h*sinc*(-cm*Fx+sm*Fz)
        Tr=h*(gxt*Fx+gzt*Fz)+I[j]*(beta*omega[j]-2*vel[2,j]/dt)
        dTt=.5*h*((-xx*sinc+zz*ds)*Fx+(-zz*sinc-xx*ds)*Fz)+I[j]*beta/dt
        for b in range(2):
            if b==1 and j==0:continue
            idx=i+1-6*b;sg=1-2*b
            R[idx]+=sg*scale*M+.5*Tr
            A[10+i-idx,idx]+=sg*scale*B+.5*dEt
            A[10+idx-i,i]+=sg*scale*B+.5*dTe
            A[10+idx-i-4,i+4]+=.5*h*gxt
            A[10+idx-i-5,i+5]+=.5*h*gzt
            for c in range(2):
                if c==1 and j==0:continue
                col=i+1-6*c
                A[10+idx-col,col]+=sg*(1-2*c)*scale*G+.25*dTt
    return R,A,U,V,diss*h/len(y),we*h/len(y),omega,inc

def solve_step(w,q,H,vel,dt,eta,pred=None):
    if w.E.shape[1]!=1:raise ValueError('Use one effective multiplier per constrained segment')
    P=np.zeros(6*w.n)
    P[2::6]=vel[0];P[3::6]=vel[1]
    if pred is not None:
        P[::6]=pred[0::2]*dt
        P[1::6]=pred[1::2]*dt
    P[5::6]=w.d
    for it in range(18):
        z=assemble(P,q,*H,vel,dt,eta,w.h,w.r,w.delta,w.mass,w.I,w.E,w.Y,w.y,w.ten,w.k,w.band,w.tail,w.lock,w.hard)
        R,A,U,V,d,W,omega,inc=z
        err=abs(R).max()
        comp=max(abs(R[2::6]).max(),abs(R[3::6]).max())
        if err<2.e-10 and comp<2.e-14:
            vhalf=np.array([P[2::6],P[3::6],omega])
            dq=P.reshape((-1,6))[:,:2].flatten()
            return q+dq,(U,V),d,W,err,2*vhalf-vel,vhalf,dq/dt,inc,it,comp
        try:delta=solve_banded((10,10),A,-R,check_finite=False)
        except np.linalg.LinAlgError:return
        if not np.all(np.isfinite(delta)):return
        P+=delta

def continue_course(last,M,Y,kw,dt=.005,damp=.15,duration=95,ramp=40.,sample=.2,window=None,limit=.005):
    base,q,H,work=last;m=int(kw.get("band",1));n=base.n+m
    w=Wall(M[:n],Y[:n],**kw)
    initial=np.r_[q,np.tile([0.,q[-1]],m)]
    J=w.empty
    for new,old in zip(J,H):new[:-m]=old
    d0=w.d.copy();m0=w.mass.copy();i0=w.I.copy()
    mm=np.zeros(n);mm[-m:]=m0[-m:];mm[-m-1]=w.h/2
    def fill(f):
        w.d[:-m]=d0[:-m]-(1-f)*w.h*m;w.d[-m:]=f*d0[-m:]
        w.mass=m0-(1-f)*mm
        w.I[-m:]=i0[-m:]*f
    fill(0.)
    sol=eq(w,initial,J)
    if sol is None:raise ValueError('age update')
    q,H,d,U0,res=sol
    work+=d;pts=w.position(q);v=np.zeros_like(pts)
    rows=[];tr=[];time=0.;prev=0.;A=0.;W=work;loss=0.;flux=0.;out=0.
    feed=1.;step=dt;crossed=False;pred=None;count=0
    maxerr=maxres=maxkin=0.;small=dt;maxit=0;worstcomp=0.
    maxduration=duration+160 if duration>ramp+100 else duration
    while time<duration-1.e-8:
        cap=window if window and 18<=time<24 else dt
        if time>=ramp and duration>ramp+100:cap=min(cap,.00125)
        step=min(cap,step*1.2,duration-time)
        if time<ramp-1.e-8 and time+step>ramp:step=ramp-time
        while True:
            f=min(feed,(time+step)/ramp)
            fill(f)
            sol=solve_step(w,q,H,v,step,damp,pred)
            if sol is not None and sol[8]<=limit:
                gap=w.points(sol[0])[1]-w.r/2*abs(np.sin(sol[0][1::2]))
                if gap.min()>=-1.e-4 or step<1.e-5:break
            step/=2
            if step<1.e-9:raise ValueError(('step',time,dt,n))
        time+=step;small=min(small,step);count+=1
        q,H,d,U,res,vnew,vbar,pred,inc,it,co=sol
        now=w.position(q)
        flux+=(f-prev)*.5*(mm@(v[0]**2+v[1]**2)+i0[-m:]@(v[2,-m:]**2))
        prev=f;v=vnew
        A+=w.mass@(pts[1]-now[1])
        pts=now
        kin=w.kinetic(v);loss+=2*step*damp*w.kinetic(vbar);work+=d
        discrepancy=A+flux-(U-U0+kin+work-W+loss)
        maxerr=max(maxerr,abs(discrepancy));maxres=max(maxres,res);maxit=max(maxit,it);maxkin=max(maxkin,kin);worstcomp=max(worstcomp,co)
        horizontal=not crossed and np.max(abs(q[1::2]))>=np.pi/2
        if horizontal:feed=f;crossed=True
        done=gap.min()<=0.
        if time>=out or done or time>=duration-1.e-8 or horizontal or abs(q[1::2]).max()>.25 and time>=out-sample+.025:
            out=time+sample
            row=describe(w,q,H,'dynamic',1.,res,work,U,time)
            row.update(fill=f,kinetic=kin,gravity=A,dissipation=loss,plastic_increment=work-W,incoming=flux,error=discrepancy,
                       maxrot=np.max(abs(q[1::2])),minimum_z=np.min(pts[1]),gap=gap.min(),touch_node=1+gap.argmin(),horizontal=int(horizontal),
                       maxerr=maxerr,maxres=maxres,worstcomp=worstcomp,steps=count,small=small,maxit=maxit,maxkin=maxkin,initial_U=U0)
            rows.append(row);tr.append((q.copy(),pts.copy(),(H[0]+H[1]).mean(axis=(1,2))))
        if done:break
        if time>=duration-1.e-8 and kin>1.e-7 and duration<maxduration:duration+=40
    return rows,tr,(w,q,H,work)

