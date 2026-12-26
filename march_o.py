"""Compiled loop for the discrete-work integrator in discrete.py. Same constitutive and mixed residual.
Use local band elimination for the predictor corrections. Every accepted step is checked with
the original mixed residual and compatibility equation. No force, material or shape recalibration.
"""
from discrete import assemble
from numba import njit
import numpy as np
from math import sin,cos,sqrt
@njit
def band(A,b):
    n=len(b)
    for i in range(n):
        x=A[10,i]
        if abs(x)<1.e-28 or not np.isfinite(x):return False
        inv=1./x
        m=min(11,n-i)
        for j in range(1,m):
            t=A[10+j,i]
            if t==0.:continue
            q=t*inv
            b[i+j]-=q*b[i]
            for k in range(1,m):
                A[10+j-k,i+k]-=q*A[10-k,i+k]
    for i in range(n-1,-1,-1):
        t=b[i]
        for j in range(1,min(n-i,11)):
            t-=A[10-j,i+j]*b[i+j]
        b[i]=t/A[10,i]
    return True
@njit
def pivot(A,b):
    # Elimination with partial row pivoting in a moving 21-column window.
    # A yielded section may have a zero material diagonal but nonsingular mixed system.
    n=len(b)
    top=np.zeros((n,21))
    for j in range(n):
        for i in range(max(0,j-10),min(n,j+11)):
            top[i,10+j-i]=A[10+i-j,j]
    # Each active row starts at the same column after rolling in on the left.
    M=np.zeros((n,21))
    for i in range(n):
        for j in range(max(0,i-10),min(n,i+11)):
            M[i,j-max(0,i-10)]=top[i,10+j-i]
    for i in range(n):
        u=i
        for j in range(i+1,min(i+11,n)):
            if abs(M[j,0])>abs(M[u,0]):u=j
        if abs(M[u,0])<1.e-28:return False
        if u!=i:
            for l in range(21):M[i,l],M[u,l]=M[u,l],M[i,l]
            b[u],b[i]=b[i],b[u]
        inv=1./M[i,0]
        for j in range(i+1,min(i+11,n)):
            t=M[j,0]*inv
            b[j]-=t*b[i]
            for l in range(20):M[j,l]=M[j,l+1]-t*M[i,l+1]
            M[j,20]=0.
    for i in range(n-1,-1,-1):
        for j in range(1,min(21,n-i)):b[i]-=b[i+j]*M[i,j]
        b[i]/=M[i,0]
    return True

@njit(nogil=True,cache=True)
def advance(q,u,v,E,Y,dx,y,h,r,ten,k,tail,lock,hard,U0,dt,eta,limit,holdtime,refine,output):
    n=len(E);nm=n-1
    mass=np.full(n,h);inertia=np.full(n,r*r*h/12)
    vel=np.zeros((3,n));pred=np.zeros(2*n);P=np.zeros(6*n)
    oldz=np.empty(n)
    z=0.
    for j in range(n):
        theta=.5*(q[2*j+1]+(0. if not j else q[2*j-1]))
        z+=h*((1-q[2*j])*cos(theta)-dx[j]*sin(theta))
        oldz[j]=z
    time=0.;step=dt;small=dt;prev=0.;F=1.;cross=0.;maxit=0;peak=0.
    flux=0.;D=0.;A=0.;damp=0.;worst=0.;worstres=0.;worstco=0.;count=0;touch=0
    duration=holdtime;resets=0
    maxduration=holdtime+(2000. if holdtime>=405. else 160.)
    marks=np.zeros((int(2.1*maxduration)+40,12));sample=0.;printed=0
    while time<duration-1.e-8:
        cap=min(dt,.00125) if time>=40 and refine else dt
        step=min(cap,step*1.2,duration-time)
        if time<40.-1.e-8 and time+step>40:step=40-time
        while True:
            f=min(F,(time+step)/40)
            mass[n-2]=.5*h*(1+f);mass[n-1]=h/2*f;inertia[n-1]=r*r*h/12*f
            for j in range(n):
                i=6*j
                P[i]=pred[j*2]*step
                P[i+1]=pred[j*2+1]*step
                P[i+2]=vel[0,j];P[i+3]=vel[1,j];P[i+4]=0.
                P[i+5]=h*(n-1.5-j+f) if j<n-1 else f*h/2
            done=False
            for a in range(18):
                R,B,U,V,d,We,omega,inc=assemble(P,q,u,v,vel,step,eta,h,r,dx,mass,inertia,E,Y,y,ten,k,1,tail,lock,hard)
                err=0.;co=0.
                for j in range(n):
                    i=6*j
                    co=max(co,abs(R[i+2]),abs(R[i+3]))
                    for i2 in range(i,i+6):
                        if not np.isfinite(R[i2]):err=1.e99
                        err=max(err,abs(R[i2]))
                if err<2.e-10 and co<2.e-14:
                    done=True
                    break
                if not band(B,R):
                    R,B=assemble(P,q,u,v,vel,step,eta,h,r,dx,mass,inertia,E,Y,y,ten,k,1,tail,lock,hard)[:2]
                    if not pivot(B,R):break
                for i in range(6*n):P[i]-=R[i]
            if done and inc<=limit:
                gap=1.e30;x=0.;z=0.;rot=0.
                gz=np.empty(n)
                for j in range(n):
                    i=6*j;ang=q[j*2+1]+P[i+1]
                    ang0=q[j*2-1]+P[i-5] if j else 0.
                    ct=cos(.5*(ang+ang0));st=sin(.5*(ang+ang0));ax=1-q[j*2]-P[i]
                    z+=h*(ax*ct-dx[j]*st)
                    x+=h*(ax*st+dx[j]*ct)
                    gz[j]=z
                    gapj=z-r*.5*abs(sin(ang))
                    if gapj<gap:gap=gapj;touch=j+1
                    rot=max(rot,abs(ang))
                if gap>=-1.e-4 or step<1.e-5:break
            step*=.5;resets+=1
            if step<1.e-9:raise ValueError('unresolved Newton or contact cut',time,err,co,inc,a,count)
        time+=step;small=min(step,small);count+=1
        u=U;v=V
        inke=0.
        for j in range(n-2,n):
            inke+=h*.5*(vel[0,j]**2+vel[1,j]**2)
        flux+=.5*(f-prev)*(inke+r*r*h/12*vel[2,-1]**2)
        prev=f
        kin=0.;half=0.;grav=0.
        for j in range(n):
            i=6*j;ii=2*j
            q[ii]+=P[i];q[ii+1]+=P[i+1]
            pred[ii]=P[i]/step;pred[ii+1]=P[i+1]/step
            grav+=mass[j]*(oldz[j]-gz[j])
            oldz[j]=gz[j]
            vx=P[i+2];vz=P[i+3];va=omega[j]
            half+=mass[j]*(vx**2+vz**2)+inertia[j]*va**2
            vx=2*vx-vel[0,j];vz=2*vz-vel[1,j];va=2*va-vel[2,j]
            vel[0,j]=vx;vel[1,j]=vz;vel[2,j]=va
            kin+=mass[j]*(vx**2+vz**2)+inertia[j]*va**2
        A+=grav;kin*=.5;damp+=step*eta*half;D+=d
        balance=A+flux-(We-U0+kin+D+damp)
        worst=max(worst,abs(balance));worstres=max(worstres,err);worstco=max(worstco,co)
        maxit=max(maxit,a);peak=max(peak,kin)
        now=cross==0. and rot>=np.pi/2
        if now:cross=time;F=f
        if time>=duration-1e-8 and kin>1.e-7 and duration<maxduration-.1 and refine:duration+=40.
        if output and (gap<=0 or now or time>=sample or time>=duration-1e-8):
            marks[printed]=np.array([time,f,x/r,z,rot,gap,kin,A,flux,We,D,damp])
            printed+=1;sample=time+.5
        if gap<=0:break
    return (q,u,v,vel,marks[:printed].copy(),np.array([time,f,x/r,z,rot,gap,kin,A,flux,We,D,damp,balance,worst,worstres,worstco,
          float(maxit),float(count),small,peak,cross,float(touch),float(resets)]))
NAMES='elapsed fill tip z rotation gap K gravity incoming U plastic damping error maxerr maxres maxcompat maxit steps dt_min peak_K horizontal node cuts'.split()

