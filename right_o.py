"""Resolve apparent right-censoring as far as the model permits. Preserve the original declared grid.
Additional strengths and yield-suppressed limit are diagnostics; no retuning or extrapolated fit.
"""
from capacity_o import *
@njit(nogil=True,cache=True)
def direct(Y,k,a,c,s,cap):
    z=np.ones(len(Y),np.uint8);codes=np.zeros(len(Y),np.uint8)
    for i in range(len(Y)):
        for j in range(Y.shape[1]):
            n,p,r,reason=held(Y[i,j],a,c,s,k,.005,cap[i])
            if s>1.e10 and p:raise ValueError('unexpected yield')
            if n<cap[i]:
                z[i]=0;codes[i]=reason;break
    return z,codes
def test(q):
    i,j,a,c,v,ell,s,g,r,k=q
    key=(round(10*a),round(20*v)-1,E.index(ell))
    x=field(key)
    Y=x.reshape(N,78,48//g,g).mean(3).transpose(0,2,1).copy()
    with np.load(file(key,'plate')) as p:cap=np.floor(.95*p['B']/H).astype(np.int64)
    out=[]
    for u in (1.6,2.,4.,8.,16.,np.inf):
        y,z=direct(Y,k,a,c,1.e20 if np.isinf(u) else s*u,cap)
        if u==1.6:assert int(y.sum())==r
        out.append(dict(a=a,c=c,V=v,ell=ell,width=g,ratio=u,success=y.sum(),count=N,code1=sum(z==1),code2=sum(z==2),code3=sum(z==3),code4=sum(z==4),code5=sum(z==5),success_bits=np.packbits(y).tobytes().hex()))
    return out
if __name__=='__main__':
    d=pd.read_csv(OUT/'capacity_o.csv')
    y=pd.read_csv(OUT/'brackets_o.csv')
    q=d.query('unreached==1').merge(y.query('ratio==1.6'),on=['a','c','V','width','ell'],validate='1:1')
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    data=[(i,0,row.a,row.c,row.V,row.ell,row.ref_x,int(row.width),int(row.completed),k) for i,row in enumerate(q.itertuples())]
    t=time.time()
    with ThreadPoolExecutor(3) as pool:
        a=[]
        for i,x in enumerate(pool.map(test,data)):
            a+=x
            if i%10==9:print(i+1,time.time()-t,flush=True)
    d=pd.DataFrame(a);d.to_csv(OUT/'right_o.csv',index=False)
    print(d.groupby('ratio').success.agg(['min','max',lambda v:(v>=128).sum()]))

