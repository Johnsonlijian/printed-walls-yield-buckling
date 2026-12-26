"""Mechanism checks without inverse fitting. One layer of lead, a five-percent lead and the last precritical course are separate."""
from plates_o import *
from scipy.stats import binom
from common_o import homogeneous
import itertools
def cv(g,v,e):
    return np.sqrt((g*v**2+2*sum((g-i)*np.expm1(np.log1p(v*v)*np.exp(-i/(12*e))) for i in range(1,g)))/g**2)
def run():
    h=['continuous','offset','oneback','offset95']
    rank=int(binom.ppf(.05/(2*725*len(h)),N,.5))
    print('Rank',rank,1-2*725*len(h)*binom.cdf(rank-1,N,.5))
    items=[];zone=[];checks=[]
    for job in params():
        k,iv,ie=job
        v=V[iv];e=E[ie];a=k/10
        with np.load(file(job,'plate')) as q:
            B=q['B'];frac=B/H-np.floor(B/H)
            target=np.floor(.95*B/H)
            full=np.floor(.95*homogeneous(k)/H)
            for j,c in enumerate(C if k else C[:1]):
                A=q['offset'][j];L=q['oneback'][j];D=q['offset95'][j]
                assert (A>=L).all() and (L>=D).all()
                for lab,mask in [('first_quarter',frac<=.25),('last_quarter',frac>=.75),('all',frac>=0)]:
                    if not mask.any():continue
                    checks.append(dict(a=a,c=c,V=v,ell=e,phase=lab,n=mask.sum(),last_controls=((A>L)&mask).sum(),
                      median_amplification=np.median(A[mask]/L[mask]),median95=np.median(D[mask]),median_full=np.median(A[mask])))
                for name in h:
                    z=np.sort(q[name][j])
                    items.append(dict(a=a,c=c,V=v,ell=e,metric=name,median=np.median(z),low=z[rank-1],high=z[-rank],rank=rank))
        if ie in (0,4):
            M=field(job)
            for g in [1,6,48]:
                z=M.reshape(N,78,48//g,g).mean(3).min(2)
                for j,c in enumerate(C if k else C[:1]):
                    for setting,n in [('own',target[:,None]),('common',full)]:
                        d=np.maximum(0,n-.5-np.arange(78))*.05
                        t=(d/(z*(1+c*a*d))).max(1)
                        zone.append(dict(a=a,c=c,V=v,ell=e,width=g,target=setting,cv=cv(g,v,e),axial_median=np.median(t)))
                if k==0:print('zone',g,v,e,cv(g,v,e))
    r=pd.DataFrame(checks);t=pd.DataFrame(items);z=pd.DataFrame(zone)
    for k,p in r.groupby('phase'):
        print(k,len(p),int(p.n.sum()),p.last_controls.sum()/p.n.sum(),np.median(p.median_amplification))
    for k,p in t.groupby('metric'):
        a=p[p.ell==.25];b=p[p.ell==4]
        print(k,(a.low.values>b.high.values).sum(),(a.high.values<b.low.values).sum())
    for (w,mode),p in z.groupby(['width','target']):
        m=p.pivot(index=['a','c','V'],columns='ell',values='axial_median')
        print('axial',w,mode,int((m[.25]>m[4.]).sum()),int((m[.25]<m[4.]).sum()))
    for f,x in [('phase',r),('interval',t),('zone',z)]:
        x.to_csv(OUT/(f+'_o.csv'),index=False,float_format='%.15g')
if __name__=='__main__':run()

