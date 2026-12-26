"""Gravity increments for one course. Material age is frozen at its end-of-course value.
Same tridiagonal equations as growth_o. Test the one-step limit before changing the load path."""
from growth_o import *
@njit(cache=True)
def held_sub(m,a,c,s,k,offset,cap,ns):
    dp=np.zeros((78,16));dn=np.zeros_like(dp)
    prev=np.zeros_like(dp);neg=np.zeros_like(dp)
    used=np.zeros(78,np.int64);hit=0
    theta=np.zeros(79);eps=np.zeros(78)
    ax=np.empty(78);iv=np.empty(78);lc=np.empty(78);rc=np.empty(78)
    diag=np.empty(79);b=np.empty(79);upper=np.empty(79);slope=np.empty(79);b0=np.empty(79)
    bound=0.;reason=0
    for n in range(1,cap+1):
        theta[n]=theta[n-1]
        for part in range(1,ns+1):
            fraction=part/ns
            for it in range(30):
                diag[0]=b[0]=0.;err=0.;ok=True;stable=True
                for i in range(n):
                    age=(n-.5-i)*.05
                    d=(age-(1.-fraction)*.05) if i<n-1 else .025*fraction
                    E=48.*m[i]*(1.+a*age)
                    Y=s*m[i]*(1.+a*c*age)
                    e=eps[i];curv=theta[i+1]-theta[i]
                    t=.5*(theta[i+1]+theta[i]);cs=cos(t);sn=sin(t)
                    slope0=offset*.5*.05*(2*i+1)*.25
                    x=(1-e)*sn+slope0*cs;z=(1-e)*cs-slope0*sn
                    r=.5*d*sn;K=-.25*d*z
                    if used[i]==0 and E*(e+4.6875*abs(curv))<=Y and E*(e-4.6875*abs(curv))>=-.2*Y and e+4.6875*abs(curv)<=.25:
                        A=E;B=0.;D=E*8.30078125
                        N=E*e;M=D*curv
                    else:
                        A=B=D=N=M=0.
                        used[i]=1
                        for j in range(16):
                            y=(j-7.5)*.625
                            q=e+y*curv
                            p=dp[i,j];v=dn[i,j]
                            stress=E*(q-p+v)
                            T=E;pos=stress>=0
                            C=Y if pos else .2*Y
                            floor=.15*C if pos else 0.
                            h=C/(1./k+C/E)
                            past=p if pos else v
                            ini=max(floor,C-h*past)
                            over=abs(stress)-ini
                            if over>0.:
                                dg=min(over/(E-h),(abs(stress)-floor)/E)
                                if pos:p+=dg
                                else:v+=dg
                                lim=max(floor,C-h*(past+dg))
                                stress=lim if pos else -lim
                                T=-E*h/(E-h) if lim>floor else 0.
                            prev[i,j]=p;neg[i,j]=v
                            if q>.25:
                                stress+=E*5.*(q-.25);T+=E*5.
                            A+=T;B+=T*y;D+=T*y*y;N+=stress;M+=stress*y
                        A*=.0625;B*=.0625;D*=.0625;N*=.0625;M*=.0625
                    rx=N-d*cs;rl=-M-.5*d*x;rr=M-.5*d*x
                    err=max(err,abs(rx))
                    if i>0:err=max(err,abs(b0[i]+rl))
                    b0[i+1]=rr
                    if abs(A)<1.e-13:return n-1,hit,bound,2
                    if A<=0.:stable=False
                    u=1./A;L=r-B;R=r+B
                    ax[i]=rx;iv[i]=u;lc[i]=L;rc[i]=R
                    diag[i]+=D+K-L*L*u;diag[i+1]=D+K-R*R*u
                    upper[i]=-D+K-L*R*u
                    b[i]+=L*rx*u-rl;b[i+1]=R*rx*u-rr
                err=max(err,abs(b0[n]))*.05
                for i in range(1,n+1):
                    if i>1:
                        factor=upper[i-1]/diag[i-1]
                        diag[i]-=factor*upper[i-1];b[i]-=factor*b[i-1]
                    if diag[i]<=0:stable=False
                    if abs(diag[i])<1.e-16 or not np.isfinite(diag[i]):ok=False;break
                if not ok:return n-1,hit,bound,3
                if err<2.e-9:
                    if not stable:return n-1,hit,bound,1
                    bound=max(bound,err)
                    for i in range(n):
                        if used[i]:
                            for j in range(16):
                                dp[i,j]=prev[i,j];dn[i,j]=neg[i,j]
                                if hit==0 and max(dp[i,j],dn[i,j])>1.e-9:hit=n
                    break
                slope[n]=b[n]/diag[n];slope[0]=0.
                for j in range(n-1,0,-1):slope[j]=(b[j]-upper[j]*slope[j+1])/diag[j]
                for i in range(n):
                    de=-(ax[i]+lc[i]*slope[i]+rc[i]*slope[i+1])*iv[i]
                    if max(abs(de),abs(slope[i+1]))>3:return n-1,hit,bound,4
                    eps[i]+=de;theta[i+1]+=slope[i+1]
            else:return n-1,hit,bound,5
    return cap,hit,bound,0

@njit(nogil=True,cache=True)
def solve_sub(m,a,c,s,k,e,allstrips,ns):
    nw,nx,ny=m.shape
    rec=np.zeros((nw,6))
    for i in range(nw):
        low=ny;first=0;idx=0;status=0;res=0.;ties=0
        for j in range(nx):
            cap=ny if allstrips else min(ny,low+1)
            n,p,r,z=held_sub(m[i,j],a,c,s,k,e,cap,ns)
            if n<low:low=n;idx=j;ties=1;status=z
            elif n==low:ties+=1
            if p>0 and (not first or p<first):first=p
            res=max(r,res)
        rec[i,0]=low;rec[i,1]=idx;rec[i,2]=first if first<=low else 0
        rec[i,3]=res;rec[i,4]=status;rec[i,5]=ties
    return rec

