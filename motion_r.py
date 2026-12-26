"""Independent stiffness and strength, finite rotations, mixed Newton system.
The elastic window is the intersection of the admissible intervals of ALL cells at one fibre.
An interval exit recomputes stresses, energy and positive/negative plastic histories separately.
No plastic state is shared across adjacent cells. Section work and inertia are per unit width.
"""
from discrete import secant
from numba import njit
from math import cos,sin
import numpy as np

@njit
def limits(j,l,E,Y,u,v,rt,k,tail,F):
    nd=E.shape[1]
    lo=-1.e60;hi=1.e60; m=0.;b=0.
    for g in range(nd):
        D=E[j,g];C=Y[j,g];p=u[j,g,l];z=v[j,g,l]
        hp=C/(1./k+C/D); hn=(C*rt)/(1./k+C*rt/D)
        off=p-z
        hi=min(hi,off+max(C*tail,C-hp*p)/D)
        lo=max(lo,off-max(0.,C*rt-hn*z)/D)
        m+=D*off;b+=D*off*off
    F[j,l,0]=lo; F[j,l,1]=hi; F[j,l,2]=m/nd; F[j,l,3]=b/nd

@njit
def setup(E,Y,u,v,rt,k,tail):
    n,ng,ny=u.shape
    F=np.empty((n,ny,4))
    W=np.zeros((n,3))
    for j in range(n):
        W[j,0]=np.sum(E[j])/ng
        for l in range(ny):
            limits(j,l,E,Y,u,v,rt,k,tail,F)
        W[j,1]=np.max(F[j,:,0]);W[j,2]=np.min(F[j,:,1])
    return F,W

@njit
def commit(P,q,E,Y,u,v,rt,k,tail,lock,hard,h,r,y,F,W,force):
    ny=len(y);ng=E.shape[1]
    for j in range(len(E)):
        i=j*6
        e=q[2*j]; de=P[i]
        phi=q[2*j+1]-(q[2*j-1] if j else 0.)
        dphi=P[i+1]-(P[i-5] if j else 0.)
        ds=r*y[-1]/h*abs(phi+dphi)
        if (not force) and e+de+ds<W[j,2] and e+de-ds>W[j,1]:continue
        for l in range(ny):
            arm=r*y[l]/h
            x=e+arm*phi; d=de+arm*dphi
            if not force and F[j,l,0]<x+d<F[j,l,1]:continue
            for g in range(ng):
                _,_,pu,pv,_,_=secant(x,d,E[j,g],Y[j,g],u[j,g,l],v[j,g,l],rt,k,1,tail,lock,hard)
                u[j,g,l]=pu;v[j,g,l]=pv
            limits(j,l,E,Y,u,v,rt,k,tail,F)
        W[j,1]=np.max(F[j,:,0]);W[j,2]=np.min(F[j,:,1])

@njit
def assemble(P,q,u,v,vel,dt,eta,h,r,delta,mass,I,E,Y,y,rt,k,band,tail,lock,hard,F,W,used,force,R,A,omega):
    n=len(mass)
    R[:]=0.;A[:,:]=0.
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
        phi=q[2*j+1]-a0; dphi=P[i+1]-dleft
        Ebar=W[j,0];ny=len(y);ng=E.shape[1]
        inc=max(inc,abs(de)+abs(dphi)*(r*y[ny-1]/h))
        phix=r*y[ny-1]/h*abs(phi+dphi)
        if not force and W[j,1]<e0+de-phix and e0+de+phix<min(lock,W[j,2]) and e0+abs(phi)*r*y[ny-1]/h<lock and not used[j]:
            # Virgin section, 16 equally spaced fibres. The second moment is discrete.
            e2=e0+de
            d2=(r/h)**2*(1.-1./(ny*ny))/12.
            N=ny*Ebar*(e0+de*.5);M=ny*Ebar*d2*(phi+.5*dphi)
            T=.5*ny*Ebar;G=T*d2
            we+=.5*ny*Ebar*(e2*e2+d2*(phi+dphi)**2)
        else:
            used[j]=True
            for l in range(ny):
                arm=r*y[l]/h
                x=e0+arm*phi; d=de+arm*dphi
                if not force and F[j,l,0]<x+d<F[j,l,1] and max(x,x+d)<lock:
                    m=F[j,l,2]
                    s=Ebar*(x+d*.5)-m
                    t=Ebar*.5
                    we+=.5*(Ebar*(x+d)**2-2*(x+d)*m+F[j,l,3])
                else:
                    s=0.;t=0.;wl=0.;dl=0.
                    for g in range(ng):
                        sb,tb,_,_,wp,el=secant(x,d,E[j,g],Y[j,g],u[j,g,l],v[j,g,l],rt,k,1,tail,lock,hard)
                        s+=sb;t+=tb;wl+=el;dl+=wp
                    s/=ng;t/=ng
                    diss+=dl/ng;we+=wl/ng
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
    return R,A,diss*h/len(y),we*h/len(y),omega,inc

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
def advance(q,u,v,E,Y,dx,y,h,r,ten,k,tail,lock,hard,U0,dt,eta,limit,holdtime,refine,output,niter=18,rtol=2.e-10,ctol=2.e-14,postcap=.00125,force=False):
    n=len(E);nm=n-1
    Fm,Wm=setup(E,Y,u,v,ten,k,tail)
    used=np.zeros(n,np.bool_)
    for j in range(n):
        used[j]=np.max(u[j])>0 or np.max(v[j])>0
    AA=np.zeros((21,6*n));RR=np.zeros(6*n);ome=np.zeros(n);gz=np.empty(n)
    totalits=0;bad=0;ncut=0;gcut=0;pf=0;ct=0
    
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
        cap=min(dt,postcap) if time>=40 and refine else dt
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
            for a in range(niter):
                totalits+=1
                R,B,d,We,omega,inc=assemble(P,q,u,v,vel,step,eta,h,r,dx,mass,inertia,E,Y,y,ten,k,1,tail,lock,hard,Fm,Wm,used,force,RR,AA,ome)
                err=0.;co=0.
                for j in range(n):
                    i=6*j
                    co=max(co,abs(R[i+2]),abs(R[i+3]))
                    for i2 in range(i,i+6):
                        if not np.isfinite(R[i2]):err=1.e99
                        err=max(err,abs(R[i2]))
                if err<rtol and co<ctol:
                    done=True
                    break
                if not band(B,R):
                    R,B=assemble(P,q,u,v,vel,step,eta,h,r,dx,mass,inertia,E,Y,y,ten,k,1,tail,lock,hard,Fm,Wm,used,force,RR,AA,ome)[:2]
                    pf+=1
                    if not pivot(B,R):break
                for i in range(6*n):P[i]-=R[i]
            if done and inc<=limit:
                gap=1.e30;x=0.;z=0.;rot=0.
    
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
            if not done:bad+=1
            elif inc>limit:ncut+=1
            else:gcut+=1
            step*=.5;resets+=1
            if step<1.e-9:raise ValueError('unresolved Newton or contact cut',time,err,co,inc,a,count)
        time+=step;small=min(step,small);count+=1
        commit(P,q,E,Y,u,v,ten,k,tail,lock,hard,h,r,y,Fm,Wm,force)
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
          float(maxit),float(count),small,peak,cross,float(touch),float(resets),float(totalits),float(bad),float(ncut),float(gcut),float(pf)]))
NAMES='elapsed fill tip z rotation gap K gravity incoming U plastic damping error maxerr maxres maxcompat maxit steps dt_min peak_K horizontal node cuts totalits bad ncut gcut pivot'.split()


@njit(nogil=True, cache=True)
def growth(mE, mY, a, c, s, k, offset, cap, itlim, tolerance):
    # mE, mY: shape (78, ns)
    ns = mE.shape[1]
    inv_f = 1.0 / (16.0 * ns)
    dp = np.zeros((78, ns, 16))
    dn = np.zeros_like(dp)
    prev = np.zeros_like(dp)
    neg = np.zeros_like(dp)
    used = np.zeros(78, np.int64)
    hit = 0
    theta = np.zeros(79)
    eps = np.zeros(78)
    ax = np.empty(78); iv = np.empty(78); lc = np.empty(78); rc = np.empty(78)
    diag = np.empty(79); b = np.empty(79); upper = np.empty(79); slope = np.empty(79); b0 = np.empty(79)
    bound = 0.0
    mE_bar = np.empty(78)
    max_ratio = np.empty(78)
    for i in range(cap):
        s_me = 0.0
        mr = 0.0
        for g in range(ns):
            s_me += mE[i, g]
            r_g = mE[i, g] / mY[i, g]
            if r_g > mr:
                mr = r_g
        mE_bar[i] = s_me / ns
        max_ratio[i] = mr

    qsafe=np.zeros(156); peak=0; nit=0
    for n in range(1, cap + 1):
        theta[n] = theta[n - 1]
        for it in range(itlim):
            nit+=1
            diag[0] = b[0] = 0.0
            err = 0.0
            ok = True
            stable = True
            for i in range(n):
                d = (n - 0.5 - i) * 0.05
                E_base = 48.0 * (1.0 + a * d)
                Y_base = s * (1.0 + a * c * d)
                e = eps[i]
                curv = theta[i + 1] - theta[i]
                t = 0.5 * (theta[i + 1] + theta[i])
                cs = cos(t); sn = sin(t)
                slope0 = offset * 0.5 * 0.05 * (2 * i + 1) * 0.25
                x = (1.0 - e) * sn + slope0 * cs
                z = (1.0 - e) * cs - slope0 * sn
                r = 0.5 * d * sn
                K = -0.25 * d * z
                hi_q = e + 4.6875 * abs(curv)
                lo_q = e - 4.6875 * abs(curv)
                if (used[i] == 0 and hi_q <= 0.25 and
                    E_base * max_ratio[i] * hi_q <= Y_base and
                    E_base * max_ratio[i] * lo_q >= -0.2 * Y_base):
                    A = E_base * mE_bar[i]
                    B = 0.0
                    D = A * 8.30078125
                    N_sec = A * e
                    M_sec = D * curv
                else:
                    A = B = D = N_sec = M_sec = 0.0
                    used[i] = 1
                    for g in range(ns):
                        Eg = E_base * mE[i, g]
                        Yg = Y_base * mY[i, g]
                        for j in range(16):
                            y = (j - 7.5) * 0.625
                            q = e + y * curv
                            p = dp[i, g, j]
                            v = dn[i, g, j]
                            stress = Eg * (q - p + v)
                            T = Eg
                            pos = stress >= 0.0
                            C = Yg if pos else 0.2 * Yg
                            floor = 0.15 * C if pos else 0.0
                            h_soft = C / (1.0 / k + C / Eg)
                            past = p if pos else v
                            ini = max(floor, C - h_soft * past)
                            over = abs(stress) - ini
                            if over > 0.0:
                                dg = min(over / (Eg - h_soft), (abs(stress) - floor) / Eg)
                                if pos:
                                    p += dg
                                else:
                                    v += dg
                                lim = max(floor, C - h_soft * (past + dg))
                                stress = lim if pos else -lim
                                T = -Eg * h_soft / (Eg - h_soft) if lim > floor else 0.0
                            prev[i, g, j] = p
                            neg[i, g, j] = v
                            if q > 0.25:
                                stress += Eg * 5.0 * (q - 0.25)
                                T += Eg * 5.0
                            A += T
                            B += T * y
                            D += T * y * y
                            N_sec += stress
                            M_sec += stress * y
                    A *= inv_f; B *= inv_f; D *= inv_f; N_sec *= inv_f; M_sec *= inv_f
                rx = N_sec - d * cs
                rl = -M_sec - 0.5 * d * x
                rr = M_sec - 0.5 * d * x
                err = max(err, abs(rx))
                if i > 0:
                    err = max(err, abs(b0[i] + rl))
                b0[i + 1] = rr
                if abs(A) < 1.0e-13:
                    return n - 1, hit, bound, 2, qsafe, dp, dn, peak, nit
                if A <= 0.0:
                    stable = False
                u = 1.0 / A
                L_c = r - B; R_c = r + B
                ax[i] = rx; iv[i] = u; lc[i] = L_c; rc[i] = R_c
                diag[i] += D + K - L_c * L_c * u
                diag[i + 1] = D + K - R_c * R_c * u
                upper[i] = -D + K - L_c * R_c * u
                b[i] += L_c * rx * u - rl
                b[i + 1] = R_c * rx * u - rr
            err = max(err, abs(b0[n])) * 0.05
            for i in range(1, n + 1):
                if i > 1:
                    factor = upper[i - 1] / diag[i - 1]
                    diag[i] -= factor * upper[i - 1]
                    b[i] -= factor * b[i - 1]
                if diag[i] <= 0.0:
                    stable = False
                if abs(diag[i]) < 1.0e-16 or not np.isfinite(diag[i]):
                    ok = False
                    break
            if not ok:
                return n - 1, hit, bound, 3, qsafe, dp, dn, peak, nit
            if err < tolerance:
                if not stable:
                    return n - 1, hit, bound, 1, qsafe, dp, dn, peak, nit
                bound = max(bound, err)
                qsafe[:2*n:2]=eps[:n];qsafe[1:2*n+1:2]=theta[1:n+1]
                peak=max(peak,it+1)
                for i in range(n):
                    if used[i]:
                        for g in range(ns):
                            for j in range(16):
                                dp[i, g, j] = prev[i, g, j]
                                dn[i, g, j] = neg[i, g, j]
                                if hit == 0 and max(dp[i, g, j], dn[i, g, j]) > 1.0e-9:
                                    hit = n
                break
            slope[n] = b[n] / diag[n]
            slope[0] = 0.0
            for j in range(n - 1, 0, -1):
                slope[j] = (b[j] - upper[j] * slope[j + 1]) / diag[j]
            for i in range(n):
                de = -(ax[i] + lc[i] * slope[i] + rc[i] * slope[i + 1]) * iv[i]
                if max(abs(de), abs(slope[i + 1])) > 3.0:
                    return n - 1, hit, bound, 4, qsafe, dp, dn, peak, nit
                eps[i] += de
                theta[i + 1] += slope[i + 1]
        else:
            return n - 1, hit, bound, 5, qsafe, dp, dn, peak, nit
    return cap, hit, bound, 0, qsafe, dp, dn, peak, nit

