"""Remove wall-specific differences in the height target. All other choices match capacity_o."""
from capacity_o import *
from functools import lru_cache
@lru_cache(None)
def homogeneous(k):
    return buck(np.ones((1,78,48)),k/10,round(40+19*k/10-2*(k/10)**2),(5,6),check=True)[0]
def common(job):
    job,k=job
    path=file(job,'common')
    if path.exists():return
    a=job[0]/10;M=field(job)
    target=np.full(N,int(.95*homogeneous(job[0])/H),dtype=np.int64)
    refs=references();data={}
    for g in (1,6,48):
        Y=M if g==1 else M.reshape(N,78,48//g,g).mean(3)
        u=Y.transpose(0,2,1).copy()
        lim=possible(u,a,target)
        for j,c in enumerate(C if a else C[:1]):
            s=refs[job[0],job[1],c]
            pre='g%d_c%d'%(g,j)
            xx,v=station(u,k,a,c,s,target,lim[j])
            data[pre+'_x']=xx;data[pre+'_y']=v
    np.savez(path,**data)
def calculate():
    t=time.time()
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    jobs=[j for j in params() if j[2] in [0,4]]
    with ThreadPoolExecutor(int(os.environ.get('COMMON_WORK','6'))) as pool:
        order={pool.submit(common,(job,k)):job for job in jobs}
        for i,f in enumerate(as_completed(order)):
            f.result()
            if i<2 or i%10==9:print(i+1,order[f],round(time.time()-t,2),flush=True)
def evaluate():
    from capacity_tables_o import bracket
    from scipy.stats import binom
    fixed=len(LEVELS)*145*2*3
    z=int(binom.ppf(.05/(2*fixed),N,.5))
    rows=[];bits=[];ref=references()
    for k in range(15):
        for iv in range(5):
            for g in [1,6,48]:
                for j,c in enumerate(C if k else C[:1]):
                    s=ref[k,iv,c]
                    R=dict(a=k/10,V=V[iv],c=c,width=g,ref=s,B0=homogeneous(k),target=int(.95*homogeneous(k)/H),rank=z)
                    for ie,t in [(0,'S'),(4,'L')]:
                        with np.load(file((k,iv,ie),'common')) as f:
                            u='g%d_c%d'%(g,j)
                            x=f[u+'_x'];y=np.unpackbits(f[u+'_y'],axis=1)
                        assert set(LEVELS)<=set(x)
                        for q,ys in zip(x,y):
                            bits.append((k/10,c,V[iv],g,E[ie],R['target'],q,s*q,ys.sum(),np.packbits(ys).tobytes().hex()))
                        for h,b in [('',y),('A',y[:,:128]),('B',y[:,128:])]:
                            lo,hi=bracket(x,b)
                            R[h+t+'lo']=lo*s;R[h+t+'hi']=hi*s
                        R[t+'unreached']=int(np.isinf(R[t+'hi']))
                        R[t+'recross']=int(np.sum((y.sum(1)[:-1]>=N//2)&(y.sum(1)[1:]<N//2)))
                        R[t+'reversals']=int((np.diff(y.astype(int),axis=0)<0).any(0).sum())
                        m=y[np.isin(x,LEVELS)].sum(1)
                        low=int(np.cumprod(m<z).sum())
                        R['ci'+t+'lo']=s*LEVELS[low-1] if low else 0.
                        R['ci'+t+'hi']=s*LEVELS[np.where(m>N-z)[0][0]] if any(m>N-z) else np.inf
                    for h in ('','A','B','ci'):
                        R[h+'dn']=int(R[h+'Lhi']<=R[h+'Slo'])
                        R[h+'up']=int(R[h+'Shi']<=R[h+'Llo'])
                    rows.append(R)
    d=pd.DataFrame(rows);assert len(d)==435
    print(d.groupby('width')[['dn','up','cidn','ciup','Sunreached','Lunreached','Srecross','Lrecross','Sreversals','Lreversals']].sum().to_string())
    d.to_csv(OUT/'common_o.csv',index=False,float_format='%.14g')
    pd.DataFrame(bits,columns='a c V width ell target ratio strength completed success_bits'.split()).to_csv(OUT/'common_bits_o.csv',index=False,float_format='%.14g')
if __name__=='__main__':
    calculate()
    evaluate()

