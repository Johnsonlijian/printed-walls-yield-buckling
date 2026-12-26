"""Exploratory continuation of the same plate draws.
An eligibility bracket for reaching a completed course before interruption.
This is not the analytical first-event threshold. Never infer contact from this test.
"""
from growth_o import *
from math import cos,sin
import sys
LEVELS=np.array([.30,.40,.50,.60,.70,.80,.90,.95,1.,1.05,1.10,1.20,1.40,1.60])
@njit(cache=True)
def screen(m,a,cap):
    # Upper bound on all trial stresses during every *elastic* Newton solve up to target.
    # If all are elastic, the identical Newton sequence is obtained with the fibre law.
    # If not, run the full solver: a trial stress cannot prove loss of equilibrium.
    theta=np.zeros(79);eps=np.zeros(78)
    rx=np.empty(78);iv=np.empty(78);mix=np.empty(78)
    diag=np.empty(79);b=np.empty(79);upper=np.empty(79);slope=np.empty(79);b0=np.empty(79)
    y1=y2=0.
    for n in range(1,cap+1):
        theta[n]=theta[n-1]
        for it in range(30):
            diag[0]=b[0]=0.;err=0.;stable=True
            for i in range(n):
                d=(n-.5-i)*.05;u=m[i];A=48.*u*(1+a*d)
                e=eps[i];cv=theta[i+1]-theta[i];zeta=abs(cv)*4.6875
                if e+zeta>=.25:return 1.e20,1.e20
                sig=max(e+zeta,5.*(zeta-e))*A/u
                y1=max(y1,sig/(1.+.1*a*d))
                y2=max(y2,sig/(1.+1.424*a*d))
                t=.5*(theta[i+1]+theta[i]);cs=cos(t);sn=sin(t)
                offset=.005*.5*.05*(2*i+1)*.25
                x=(1-e)*sn+offset*cs;z=(1-e)*cs-offset*sn
                D=A*8.30078125;M=D*cv
                K=-.25*d*z;r=.5*d*sn
                R=A*e-d*cs;rl=-M-.5*d*x;rr=M-.5*d*x
                err=max(err,abs(R))
                if i>0:err=max(err,abs(b0[i]+rl))
                b0[i+1]=rr
                v=1./A;rx[i]=R;iv[i]=v;mix[i]=r
                diag[i]+=D+K-r*r*v;diag[i+1]=D+K-r*r*v
                upper[i]=-D+K-r*r*v
                b[i]+=r*R*v-rl;b[i+1]=r*R*v-rr
            err=max(err,abs(b0[n]))*.05
            for i in range(1,n+1):
                if i>1:
                    f=upper[i-1]/diag[i-1]
                    diag[i]-=f*upper[i-1];b[i]-=f*b[i-1]
                if diag[i]<=0:stable=False
                if abs(diag[i])<1.e-16 or not np.isfinite(diag[i]):return 1.e20,1.e20
            if err<2.e-9:
                if not stable:return 1.e20,1.e20
                break
            slope[n]=b[n]/diag[n];slope[0]=0.
            for i in range(n-1,0,-1):slope[i]=(b[i]-upper[i]*slope[i+1])/diag[i]
            for i in range(n):
                de=-(rx[i]+mix[i]*slope[i]+mix[i]*slope[i+1])*iv[i]
                if max(abs(de),abs(slope[i+1]))>3:return 1.e20,1.e20
                eps[i]+=de;theta[i+1]+=slope[i+1]
        else:return 1.e20,1.e20
    return y1,y2
@njit(nogil=True,cache=True)
def possible(M,a,cap):
    q=np.empty((2,M.shape[0],M.shape[1]))
    for i in range(len(M)):
        for j in range(M.shape[1]):
            q[0,i,j],q[1,i,j]=screen(M[i,j],a,cap[i])
    return q
@njit(nogil=True,cache=True)
def assess(M,a,c,s,k,cap,ix,lim):
    o=np.ones(len(M),np.uint8)
    for i in range(len(M)):
        for j in ix[i]:
            if lim[i,j]<s*(1-1.e-9):break
            if held(M[i,j],a,c,s,k,.005,cap[i])[0]<cap[i]:
                o[i]=0;break
    return o
def station(M,k,a,c,s,cap,lim,levels=LEVELS):
    ix=np.argsort(-lim,axis=1)
    def evaluate(t):return assess(M,a,c,t*s,k,cap,ix,lim)
    grid={t:evaluate(t) for t in levels}
    for rep in range(10):
        xx=sorted(grid)
        i=next((j for j,t in enumerate(xx) if grid[t].sum()>=N//2),None)
        if i is None or i==0:break
        u=xx[i-1];v=xx[i]
        if v-u<=.0031250001:break
        grid[.5*(u+v)]=evaluate(.5*(u+v))
    x=sorted(grid);d=np.stack([grid[u] for u in x])
    return np.array(x),np.packbits(d,axis=1)
def panel(pair):
    job,k=pair;path=file(job,'target')
    if path.exists():return
    while not file(job,'plate').exists():time.sleep(2)
    with np.load(file(job,'plate')) as p:
        target=np.floor(.95*p['B']/.05).astype(np.int64)
        ref=p['ref']
    a=job[0]/10;M=field(job);data={}
    for g in (1,6,48):
        Y=M if g==1 else M.reshape(N,78,48//g,g).mean(3)
        u=Y.transpose(0,2,1).copy()
        lim=possible(u,a,target)
        for j,c in enumerate(C if a else C[:1]):
            pre='g%d_c%d'%(g,j)
            xx,v=station(u,k,a,c,ref[j],target,lim[j])
            data[pre+'_x']=xx;data[pre+'_y']=v
    np.savez(path,**data)
if __name__=='__main__':
    t=time.time()
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    jobs=params()
    if 'pilot' in sys.argv:jobs=[jobs[i] for i in [2,27,77,101,143,194]]
    with ThreadPoolExecutor(int(os.environ.get('CAP_WORK','4'))) as pool:
        order={pool.submit(panel,(job,k)):job for job in jobs}
        for i,f in enumerate(as_completed(order)):
            f.result()
            if i<8 or i%10==9:print(i+1,order[f],round(time.time()-t,2),flush=True)

