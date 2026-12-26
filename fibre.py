"""Finite rotation, extensible fibre column. Positive strain in compression.
x and z lengths in l*, stresses in rho g l*, time in sqrt(l*/g).
All fibres through the plan length share section motion. No lateral mode.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.linalg import solve
from numba import njit

@njit
def sections(e,chi,E,Y,u,v,y,rten,k,band,tail,lock,hard):
    nz,nx=E.shape;ny=len(y)
    A=np.zeros((nz,7));pu=u.copy();pv=v.copy()
    for i in range(nz):
        for j in range(nx):
            D=E[i,j]
            for l in range(ny):
                b=y[l]
                st=D*(e[i]+b*chi[i]-u[i,j,l]+v[i,j,l])
                t=D
                sign=1 if st>=0 else -1
                cap=Y[i,j]*(1 if sign==1 else rten)
                floor=tail if sign==1 else 0.
                soft=cap/(1/k+cap/D)/band if k>0 else 0.
                if soft>=D:raise ValueError('inelastic modulus exceeds elastic modulus')
                past=u[i,j,l] if sign==1 else v[i,j,l]
                start=max(cap*floor,cap-soft*past)
                exceed=abs(st)-start
                if exceed>0:
                    dg=min(exceed/(D-soft),(abs(st)-cap*floor)/D)
                    if sign==1:pu[i,j,l]+=dg
                    else:pv[i,j,l]+=dg
                    end=max(cap*floor,cap-soft*(past+dg))
                    st=end*sign
                    t=-D*soft/(D-soft) if end>cap*floor else 0.
                    # Exact area under the linear and residual parts
                    work=dg*cap*floor
                    if soft>0:work+=.5*((start-cap*floor)**2-(end-cap*floor)**2)/soft
                    else:work=dg*cap
                    A[i,5]+=work
                A[i,6]+=st*st/(2*D)
                # Reversible contact proxy once compressive strain reaches lock.
                compression=e[i]+b*chi[i]-lock
                if compression>0:
                    st+=D*hard*compression
                    t+=D*hard
                    A[i,6]+=.5*hard*D*compression**2
                A[i,0]+=st; A[i,1]+=b*st; A[i,2]+=t
                A[i,3]+=t*b; A[i,4]+=t*b*b
    return A/(ny*nx),pu,pv

class Wall:
    def __init__(self,M,Y,h=.05,r=.5,a=.1,c=1.424,s=1.9,e0=.005,ny=16,k=1.7,ten=.2,tail=.15,band=1,offset=None,lock=.25,hard=5.):
        self.n,nx=M.shape;n=self.n
        self.h=h;self.r=r;self.k=k;self.ten=ten;self.band=band;self.tail=tail;self.lock=lock;self.hard=hard
        self.y=(np.arange(ny)+.5)/ny-.5
        d=h*(n-.5-np.arange(n))
        self.E=12/r**2*M*(1+a*d[:,None])
        self.Y=s*Y*(1+a*c*d[:,None])
        self.delta=np.diff(e0*r*(np.arange(n+1)*h/2)**2 if offset is None else offset)/h
        self.S=np.eye(2*n)[::2]
        b=np.eye(2*n)[1::2];self.T=(b+np.vstack((np.zeros(2*n),b[:-1])))/2
        self.C=2*r/h*(b-self.T)
        self.L=np.tril(np.full((n,n),h))
        self.mass=np.full(n,h);self.mass[-1]=h/2
        self.I=np.full(n,r*r*h/12)
        self.d=d
        self.empty=(np.zeros((n,nx,ny)),np.zeros((n,nx,ny)))
    def points(self,q):
        t=self.T@q;c=np.cos(t);s=np.sin(t);u=1-self.S@q
        x=u*s+self.delta*c;z=u*c-self.delta*s
        return self.L@x,self.L@z
    def state(self,q,H,lam=1.,dyn=None):
        S,T,C,h=self.S,self.T,self.C,self.h
        e=S@q;t=T@q;s=np.sin(t);c=np.cos(t)
        x=(1-e)*s+self.delta*c;z=(1-e)*c-self.delta*s
        A,u,v=sections(e,C@q,self.E,self.Y,*H,self.y,self.ten,self.k,self.band,self.tail,self.lock,self.hard)
        N,M,Et,B,D,wp,we=A.T
        Q=self.d*lam;X=0.;extra=0.;dextra=0.
        load=h*(-S.T@(self.d*c)-T.T@(self.d*x))
        if dyn is not None:
            old,vel,dt,damp=dyn
            accel=1/dt**2+damp/dt
            U=accel*(self.L@x-old[0])-vel[0]/dt
            V=accel*(self.L@z-old[1])-vel[1]/dt
            X=self.L.T@(self.mass*U)/h
            Q=Q+self.L.T@(self.mass*V)/h
            Jx=self.L@(-s[:,None]*S+z[:,None]*T)
            Jz=self.L@(-c[:,None]*S-x[:,None]*T)
            extra=T.T@(self.I*(accel*(t-old[2])-vel[2]/dt))
            dextra=accel*(Jx.T@(self.mass[:,None]*Jx)+Jz.T@(self.mass[:,None]*Jz)+T.T@(self.I[:,None]*T))
        R=h*(S.T@(N-Q*c-X*s)+C.T@M+T.T@(-x*Q+z*X))+extra
        K=h*(S.T@(Et[:,None]*S+B[:,None]*C)+C.T@(B[:,None]*S+D[:,None]*C))
        mix=S.T@((Q*s-X*c)[:,None]*T)
        K+=h*(mix+mix.T-T.T@((z*Q+x*X)[:,None]*T))+dextra
        return R,K,load,(u,v),h*wp.sum(),h*we.sum()
    def position(self,q):
        return np.array([*self.points(q),self.T@q])
    def height_energy(self,q):return self.mass@self.points(q)[1]
    def kinetic(self,V):return .5*(self.mass@(V[0]**2+V[1]**2)+self.I@(V[2]**2))
def eq(w,q,H,lam=1.,dyn=None,strict=True,tol=2.e-9):
    q=q.copy()
    for step in range(30):
        R,K,g,h,d,a=w.state(q,H,lam,dyn)
        err=np.max(abs(R))
        if err<tol:
            if strict:
                try: np.linalg.cholesky(K)
                except np.linalg.LinAlgError:return
            return q,h,d,a,err
        try: v=np.linalg.solve(K,-R)
        except np.linalg.LinAlgError:return
        if np.max(abs(v))>3:return
        q+=v

def describe(w,q,H,stage,lam,err,work,energy,step):
    pos=w.position(q)
    return dict(stage=stage,step=step,n=w.n,lam=lam,height=w.n*w.h,tip=pos[0,-1]/w.r,
                rise=pos[1,-1],rotation=q[-1],max_e=np.max(q[::2]),fibre=np.max(q[::2]+abs(w.C@q)*.5),
                plast=max(H[0].max(),H[1].max()),area=np.mean(H[0]+H[1]>1.e-10),
                work=work,elastic=energy,balance=err)

def grow(M,Y,kw,end=74):
    rows=[];work=0;last=None
    for i in range(1,end+1):
        w=Wall(M[:i],Y[:i],**kw)
        q=np.zeros(2*i);H=w.empty
        if last is not None:
            q[:-2]=last[1];q[-1]=q[-3]
            for new,old in zip(H,last[2]):new[:-1]=old
        r=eq(w,q,H)
        if r is None:
            if not last:raise ValueError('no initial equilibrium')
            return rows,last
        q,H,d,U,res=r
        work+=d
        last=(w,q,H,work)
        rows.append(describe(w,q,H,'grow',1.,res,work,U,i))
    raise ValueError('increase layer window')

def follow(last,ds=.02,limit=.5,lam0=1.,target=1.e5):
    # Normal-plane arc control of the load factor on the last stable geometry
    w,q,H,work=last;lam=lam0;rows=[];n=2*w.n
    t0=np.zeros(n+1);t0[-1]=1.;ds0=ds;peak=lam0;path=[]
    for step in range(1800):
        if ds<1.e-7:break
        old=q.copy();L=lam
        # Oriented secant predictor avoids using elastic unloading tangent as a loading direction.
        if step==0:
            _,K,g,*_=w.state(q,H,lam)
            t0=np.r_[np.linalg.solve(K,-g),1.]
            t0/=np.linalg.norm(t0)
        X=np.r_[q,lam]+ds*t0
        ok=False
        for j in range(20):
            R,K,g,h,d,U=w.state(X[:n],H,X[n])
            err=np.max(np.abs(R))
            if err<2.e-9:ok=True;break
            J=np.empty((n+1,n+1))
            J[:n,:n]=K;J[:n,n]=g;J[n]=t0
            try:v=np.linalg.solve(J,np.r_[-R,0.])
            except np.linalg.LinAlgError:break
            if np.linalg.norm(v)>2*ds:break
            X+=v
        if not ok or np.linalg.norm(X-np.r_[q,lam])>1.6*ds:
            ds*=.5; continue
        q=X[:n];lam=X[n];H=h;work+=d
        t0=np.r_[q-old,lam-L];t0/=np.linalg.norm(t0)
        rows.append(describe(w,q,H,'arc',lam,err,work,U,step))
        path.append((q,H))
        peak=max(peak,lam)
        if lam>=target or lam<=limit*peak or rows[-1]["fibre"]>=.245:break
        if max(abs(q[1::2]))>1.5 or max(q[::2])>.65:break
        ds=min(ds0,ds*1.25)
    return rows,path

def release(last,M,Y,kw,dt=.005,damp=.15,duration=110,ramp=40.,sample=.2):
    # Gravity stays at one. The last course of the growth experiment is added over ramp.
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
    if sol is None:raise ValueError('re-ageing not equilibrated')
    q,H,d,U0,res=sol
    work+=d;pts=w.position(q);v=np.zeros_like(pts)
    rows=[];tr=[];time=0.;prev=0.;A=0.;W=work;loss=0.;flux=0.;out=0.
    feed=1.;step=dt;crossed=False
    while time<duration:
        step=min(dt,step*1.1)
        while True:
            f=min(feed,(time+step)/ramp)
            fill(f)
            sol=eq(w,q,H,1,(pts,v,step,damp),strict=False,tol=2.e-8)
            if sol is not None and np.max(np.abs(sol[0][::2]-q[::2]))<=(.0005 if time<ramp and abs(q[1::2]).max()<.05 else .0015):
                gap=w.points(sol[0])[1]-w.r/2*abs(np.sin(sol[0][1::2]))
                if gap.min()>=-3.e-4 or step<=.00012:break
            step/=2
            if step<dt/2048:raise ValueError(('transient',time))
        time+=step
        q,H,d,U,res=sol
        now=w.position(q)
        flux+=(f-prev)*.5*(mm@(v[0]**2+v[1]**2)+i0[-m:]@(v[2,-m:]**2))
        prev=f;v=(now-pts)/step
        A+=w.mass@(pts[1]-now[1])
        pts=now
        kin=w.kinetic(v);loss+=2*step*damp*kin;work+=d
        horizontal=not crossed and np.max(abs(q[1::2]))>=np.pi/2
        if horizontal:feed=f;crossed=True
        done=gap.min()<=0.
        if time>=out or done or time>=duration or horizontal or abs(q[1::2]).max()>.25 and time>=out-sample+.04:
            out=time+sample
            row=describe(w,q,H,'dynamic',1.,res,work,U,time)
            row.update(fill=f,kinetic=kin,gravity=A,dissipation=loss,plastic_increment=work-W,
                       incoming=flux,error=A+flux-(U-U0+kin+work-W+loss),
                       maxrot=np.max(abs(q[1::2])),minimum_z=np.min(pts[1]),gap=gap.min(),touch_node=1+gap.argmin(),horizontal=int(horizontal))
            rows.append(row)
            tr.append((q.copy(),pts.copy(),(H[0]+H[1]).mean(axis=(1,2))))
        if done:break
    return rows,tr,(w,q,H,work)

def driven(last,ds=.0006):
    """Increase strain at the most compressed fibre to pass a sharp change of direction."""
    w,q,H,work=last
    n=len(q);lam=1.;rows=[]
    for i in range(1300):
        v=w.C@q
        j=(q[::2]+abs(v)*w.y[-1]).argmax()
        control=w.S[j]+np.sign(v[j])*w.y[-1]*w.C[j]
        if i==0:
            # Use a small positive displacement at the controlling fibre.
            tangent=control/(control@control)
        else:
            den=control@tangent
            if den<1.e-7:break
            tangent=tangent/den
        X=np.r_[q+ds*tangent,lam]
        for it in range(18):
            R,K,g,h,d,U=w.state(X[:n],H,X[n])
            err=abs(R).max()
            if err<2.e-9:break
            J=np.empty((n+1,n+1));J[:n,:n]=K;J[:n,n]=g;J[n,:n]=control;J[n,n]=0.
            try:X+=np.linalg.solve(J,np.r_[-R,0.])
            except np.linalg.LinAlgError:return rows
        if err>=2.e-9:break
        tangent=X[:n]-q
        q=X[:n];lam=X[n];H=h;work+=d
        rows.append(describe(w,q,H,'arc',lam,err,work,U,i))
        if rows[-1]['fibre']>=.245:break
    return rows

