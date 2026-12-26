"""Independent checks across the new parameter range. Use the dense growth code on a fixed sample.
For every station recompute four complete layer scans by direct Gaussian integration of the plate.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from plates_o import *
from order_replay import integ,stiffness
from fibre import grow
def test(job):
    k,iv,ie=job;a=k/10
    while not file(job,'coupled').exists():time.sleep(.5)
    with np.load(file(job,'coupled')) as q,np.load(file(job,'plate')) as f:
        b=dict(f);vals=dict(q)
    soft=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    # Independent recursion, alternating index and multiplier
    rows=[];u=np.random.default_rng(SEED+k).normal(size=(4,78*48))
    beta=np.exp(-1/(12*E[ie]));u[:,1:]*=np.sqrt(1-beta**2)
    for i in range(1,u.shape[1]):u[:,i]+=beta*u[:,i-1]
    u=u.reshape(-1,78,48);u[:,1::2]=u[:,1::2,::-1].copy()
    sig=np.sqrt(np.log(1+V[iv]**2));m=np.exp(sig*u-.5*sig**2)
    assert np.max(abs(field(job,4)-m))<1.e-12
    B=np.full(4,np.inf);prev=B.copy()
    T=np.zeros((4,2,78))
    decline=0
    for n in range(1,79):
        ids=np.where(~np.isfinite(B))[0]
        if not len(ids):break
        h=n*.05;dep=(h-.05*(np.arange(n)+.5))[:,None];D=m[ids,:n]*(1.+dep*a)
        K=stiffness(D);lam=np.linalg.eigvalsh(K)[:,0];bad=lam<=1.
        B[ids[bad]]=.05*(n-1+np.log(prev[ids[bad]])/np.log(prev[ids[bad]]/lam[bad]))
        prev[ids]=lam
        I=ids[~bad]
        if not len(I):continue
        f=np.zeros((len(I),30,1));f[:,0,0]=h*h/(2*np.sqrt(12))
        p=np.linalg.solve(K[~bad]-np.eye(30),f).reshape(-1,5,6)
        cur=integ(n,True)[1].T@p.transpose(0,2,1)@integ(48,False)[1]
        dev=.005*6*D[~bad]*np.abs(cur)/(h*h)
        for j,c in enumerate(C if k else C[:1]):
            T[I,j,n-1]=np.max((dep+dev)/(m[I,:n]*(1+c*a*dep)),axis=(1,2))
    assert np.isfinite(B).all()
    for j,c in enumerate(C if k else C[:1]):
        h=np.arange(1,79)*.05
        early=(T[:,j]*(h<=.95*B[:,None])).max(1)
        one=(T[:,j]*(h<=B[:,None]-.05)).max(1)
        last=T[:,j].max(1)
        error=np.max(np.abs(last/b['offset'][j,:4]-1))
        r=dict(a=a,c=c,V=V[iv],ell=E[ie],n=4,max_B=max(abs(B-b['B'][:4])),relative_T=error,
               abs_T95=max(abs(early-b['offset95'][j,:4])),abs_1=max(abs(one-b['oneback'][j,:4])))
        for g in (1,6,48):
            # First observation, earliest strip in the condensed model. Check it independently under the original growth algorithm.
            y=vals['g%d_c%d'%(g,j)][0]
            jj=int(y[1]);strip=m[0,:,jj*g:(jj+1)*g].mean(1)[:,None]
            kw=dict(k=soft,s=b['ref'][j],a=a,c=c)
            w,laststate=grow(strip,strip,kw,end=78)
            r['delta_w'+str(g)]=int(len(w)-y[0])
            r['res_w'+str(g)]=max(v['balance'] for v in w)
        rows.append(r)
    return rows
if __name__=='__main__':
    out=[];t=time.time()
    with ProcessPoolExecutor(3) as pool:
        for i,q in enumerate(pool.map(test,params())):
            out+=q
            if i%25==24:print(i+1,round(time.time()-t,2),flush=True)
    v=pd.DataFrame(out);v.to_csv(OUT/'control_o.csv',index=False)
    print(v.abs().max())
    assert len(v)==725 and v.max_B.max()<1.e-11 and v.relative_T.max()<1.e-7 and v.abs_T95.max()<1.e-10 and v.abs_1.max()<1.e-10
    print(v.filter(regex='delta_w').abs().sum())

