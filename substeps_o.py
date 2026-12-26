"""Endpoint response to four gravity increments per course rather than one.
Prescribed age and properties do not change during the four substeps. No resets of internal state."""
from increment_o import *
def trial2(job,k):
    path=file(job,'sub')
    if path.exists():return
    M=field(job);a=job[0]/10
    data={}
    with np.load(file(job,'plate')) as p,np.load(file(job,'coupled')) as v:
        for g in [1,6,48]:
            Y=M if g==1 else M.reshape(N,78,48//g,g).mean(3)
            b=Y.transpose(0,2,1).copy()
            for j,c in enumerate(C if a else C[:1]):
                tag='g%d_c%d'%(g,j)
                s=p['ref'][j]
                z=solve_sub(b[:4],a,c,s,k,.005,False,1)
                assert (z[:,0]==v[tag][:4,0]).all()
                sub=solve_sub(b,a,c,s,k,.005,False,4)
                assert np.isfinite(sub).all() and sub[:,0].max()<78 and sub[:,3].max()<=2.00001e-9
                data[tag]=sub
    np.savez(path,**data)
def main():
    jobs=[t for t in params() if t[2] in (0,4)]
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0];t=time.time()
    with ThreadPoolExecutor(int(os.environ.get('SUBWORK','10'))) as pool:
        J={pool.submit(trial2,job,k):job for job in jobs}
        for i,f in enumerate(as_completed(J)):
            f.result()
            if i<2 or (i+1)%10==0:print(i+1,J[f],time.time()-t,flush=True)
    R=[]
    for job in jobs:
        K,iv,ell=job
        with np.load(file(job,'plate')) as p,np.load(file(job,'coupled')) as v,np.load(file(job,'sub')) as f:
            cap=np.floor(.95*p['B']/.05)
            for g in (1,6,48):
                for j,c in enumerate(C if K else C[:1]):
                    tag='g%d_c%d'%(g,j)
                    b=v[tag][:,0].astype(int);z=f[tag][:,0].astype(int)
                    R.append(dict(a=K/10,c=c,V=V[iv],ell=E[ell],width=g,reference=p['ref'][j],
                        avg_before=b.mean(),avg_after=z.mean(),diff=(z-b).mean(),smaller=sum(z<b),tied=sum(z==b),larger=sum(z>b),
                        early_before=sum(b<cap),early_after=sum(z<cap),changed=sum((b<cap)!=(z<cap)),
                        before=b.astype(np.uint8).tobytes().hex(),after=z.astype(np.uint8).tobytes().hex(),target=cap.astype(np.uint8).tobytes().hex()))
    q=pd.DataFrame(R);q.to_csv(OUT/'substeps_o.csv',index=False,float_format='%.15g')
    print(q.groupby('width')[['smaller','tied','larger','changed']].sum())
    for g,v in q.groupby('width'):
        for m in ('avg_before','avg_after','early_after'):
            b=v.pivot(index=['a','c','V'],columns='ell',values=m)
            x=b[4]-b[.25]
            print(g,m,b[.25].mean(),b[4].mean(),(x<0).sum(),(x==0).sum(),(x>0).sum())
if __name__=='__main__':main()

