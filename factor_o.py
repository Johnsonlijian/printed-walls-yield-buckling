"""Use binary target completion in each of four branches. The 78-course bound censors extended trajectories.
Compare the two offsets with yielding active or suppressed, on the same 256 draws."""
from growth_o import *
def job4(job,k):
    path=file(job,'modes')
    if path.exists():return
    a=job[0]/10;M=field(job);data={}
    with np.load(file(job,'plate')) as q,np.load(file(job,'coupled')) as p:
        for g in [1,6,48]:
            Y=M if g==1 else M.reshape(N,78,48//g,g).mean(3)
            R=Y.transpose(0,2,1).copy()
            for e in [0.,.005]:
                elastic=solve(R,a,.1,1.e20,k,e,False)
                assert np.isfinite(elastic).all() and elastic[:,0].max()<=78 and not (elastic[:,2]>0).any()
                for j,c in enumerate(C if a else C[:1]):
                    u='g%d_c%d'%(g,j)
                    z=solve(R,a,c,q['ref'][j],k,e,False) if not e else p[u]
                    assert np.isfinite(z).all() and z[:,0].max()<=78 and z[:,3].max()<=2.e-9
                    data[u+('_bow' if e else '_straight')]=np.stack([elastic[:,0],z[:,0],z[:,2],elastic[:,4],z[:,4]],axis=1).astype(np.uint8)
    np.savez(path,**data)
def main():
    jobs=[t for t in params() if t[2] in (0,4)]
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    t=time.time()
    with ThreadPoolExecutor(int(os.environ.get('FACTORWORK','6'))) as pool:
        JJ={pool.submit(job4,job,k):job for job in jobs}
        for i,f in enumerate(as_completed(JJ)):
            f.result()
            if i<2 or (i+1)%10==0:print(i+1,JJ[f],time.time()-t,flush=True)
    rows=[]
    for job in jobs:
        i,iv,ie=job
        with np.load(file(job,'modes')) as p,np.load(file(job,'plate')) as f:
            for g in (1,6,48):
                for j,c in enumerate(C if i else C[:1]):
                    assert int((.95*f['B']/H).max())<78
                    row=dict(a=i/10,c=c,V=V[iv],ell=E[ie],width=g,s=f['ref'][j])
                    for lab in ('straight','bow'):
                        u=p['g%d_c%d_'%(g,j)+lab]
                        for t,x in zip(('elastic','active','first','elastic_stop','active_stop'),u.T):
                            row[lab+'_'+t+'_bytes']=x.tobytes().hex()
                        row[lab+'_censored']=sum(u[:,0]==78)
                        row[lab+'_elastic_truncated']=u[:,0].mean()
                        row[lab+'_active']=u[:,1].mean()
                        row[lab+'_active_censored']=sum(u[:,1]==78)
                        row[lab+'_ahead']=sum(u[:,1]>u[:,0])
                        row[lab+'_behind']=sum(u[:,1]<u[:,0])
                        row[lab+'_prior_plastic']=sum(u[:,2]>0)
                        row[lab+'_elastic_early']=sum(u[:,0]<np.floor(.95*f['B']/H))
                        row[lab+'_active_early']=sum(u[:,1]<np.floor(.95*f['B']/H))
                    rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'factor_o.csv',index=False,float_format='%.15g')
    for g,q in d.groupby('width'):
        print('g',g)
        for m in ['straight_elastic_truncated','straight_active','bow_elastic_truncated','bow_active','straight_elastic_early','straight_active_early','bow_censored','bow_elastic_early','bow_active_early','bow_prior_plastic']:
            b=q.pivot(index=['a','c','V'],columns='ell',values=m)
            z=b[4]-b[.25]
            print(m,round(b[.25].mean(),5),round(b[4].mean(),5),round(z.mean(),5),sum(z<0),sum(z==0),sum(z>0))
        print(q[['straight_ahead','bow_ahead','straight_behind','bow_behind']].sum().to_dict())
if __name__=='__main__':main()

