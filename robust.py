"""Hold-out checks, including accelerated stiffness build-up."""
from plate import *
import pandas as pd
def acceleration(M,x,beta):
    base=buck(M,x,42,(5,6))
    if beta==0:return base
    out=np.full(len(M),np.nan); prev=np.full(len(M),np.nan)
    for n in range(25,70):
        ii=np.flatnonzero(~np.isfinite(out))
        if not len(ii):break
        d=(n-.5-np.arange(n))[:,None]*H
        K=matrices(M[ii,:n]*(1+x*d+beta*(x*d)**2),order=(5,6))
        q=np.log(np.linalg.eigvalsh(K)[:,0])
        rc=q<=0
        if n==25: assert not rc.any()
        jj=ii[rc];out[jj]=H*(n-1+prev[jj]/(prev[jj]-q[rc]))
        prev[ii]=q
    assert np.isfinite(out).all()
    return out
def run():
    rng=np.random.default_rng(884144)
    items=[(.5,.1,.05,.25),(.9,1.424,.25,4.),(.1,1.424,.05,4.),(.1,1.424,.15,1.)]
    rows=[];heat=[]
    for x,c,v,ell in items:
        target=np.quantile(constant(x,v,131072)[0],.05)
        for j in range(16):
            E=rng.normal(size=(512,78,48));M=mult(fields(E,ell),v)
            B=buck(M,x,round(40+16*x),(5,6))
            A=critical(B,M,x*c);T=critical(np.full_like(B,target),M,x*c);T[B<target]=np.inf
            rows.extend(zip([x]*512,[c]*512,[v]*512,[ell]*512,A,T))
            if v==.15 and j<4:
                uni=np.broadcast_to(mult(E[:,0:1,0:1],v),M.shape)
                for key,mat in [('U',uni),('F',M)]:
                    for beta in [0,2.5]:
                        b=acceleration(mat,x,beta)
                        t=critical(b,mat,x*c)
                        heat.extend(zip([key]*512,[beta]*512,b,t))
    df=pd.DataFrame(rows,columns='xi c v ell A T'.split())
    out=[]
    for tags,frame in df.groupby(['xi','c','v','ell']):
        a=frame.A.to_numpy();t=frame['T'].to_numpy()
        bs=[]
        for _ in range(25):
            i=rng.integers(len(a),size=(80,len(a)))
            bs.extend(100*(np.quantile(t[i],.95,axis=1)/np.median(a[i],axis=1)-1))
        out.append([*tags,np.median(a),np.quantile(t,.95),100*(np.quantile(t,.95)/np.median(a)-1),*np.quantile(bs,[.025,.975])])
    pd.DataFrame(out,columns='xi c v ell med eq pct lo hi'.split()).to_csv(OUT/'extremes.csv',index=False)
    pd.DataFrame(heat,columns='key beta B T'.split()).groupby(['key','beta']).agg(meanB=('B','mean'),s50=('T','median'),p19=('T',lambda x:(x>1.9).mean())).to_csv(OUT/'heat.csv')
if __name__=='__main__':run()
