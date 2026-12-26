"""Summarize tested strength brackets. Never interpolate or force a monotone response."""
from plates_o import *
import sys
def bracket(x,y):
    assert y.shape[1]>0
    ids=np.where(y.sum(1)*2>=y.shape[1])[0]
    if not len(ids):return x[-1],np.inf
    j=ids[0]
    return (0. if j==0 else x[j-1]),x[j]
def contrasts(d):
    rec=[]
    for (a,c,v,g),q in d.groupby(['a','c','V','width']):
        q=q.sort_values('ell')
        if len(q)<5:continue
        assert q.ell.tolist()==E and q.ref.nunique()==1
        r=dict(a=a,c=c,V=v,width=g)
        for tag in ['','A','B','ci']:
            low=q[tag+'lo'].to_numpy();high=q[tag+'hi'].to_numpy()
            r[tag+'dn']=int(high[-1]<=low[0])
            r[tag+'up']=int(low[-1]>=high[0])
            r[tag+'steps_dn']=int(np.sum(high[1:]<=low[:-1]))
            r[tag+'steps_up']=int(np.sum(high[:-1]<=low[1:]))
            r[tag+'all_dn']=int(r[tag+'steps_dn']==4)
            r[tag+'all_up']=int(r[tag+'steps_up']==4)
            assert r[tag+'dn']+r[tag+'up']<2
        r.update(lo_short=q.lo.iloc[0],hi_short=q.hi.iloc[0],lo_long=q.lo.iloc[-1],hi_long=q.hi.iloc[-1],
                 min_drop=100*(1-q.hi.iloc[-1]/q.lo.iloc[0]) if q.lo.iloc[0]>0 else -np.inf,
                 max_drop=100*(1-q.lo.iloc[-1]/q.hi.iloc[0]),both_dn=r['Adn']*r['Bdn'],both_up=r['Aup']*r['Bup'])
        rec.append(r)
    return pd.DataFrame(rec)
def summarize(full=True):
    from scipy.stats import binom
    # Simultaneous bounds on grid success frequencies via binomial tails. 
    # Test only the 14 preassigned levels. Include the whole family even for crossing checks.
    ntest=725*3*14
    j=int(binom.ppf(.05/(2*ntest),N,.5))
    assert binom.cdf(j-1,N,.5)*2*ntest<=.05
    levels=np.array([.3,.4,.5,.6,.7,.8,.9,.95,1.,1.05,1.10,1.20,1.40,1.60])
    table=[];grid=[]
    for job in params():
        k,iv,ie=job
        if not full and not (file(job,'coupled').exists() and file(job,'target').exists()):continue
        with np.load(file(job,'plate')) as p,np.load(file(job,'coupled')) as q,np.load(file(job,'target')) as z:
            cap=np.floor(.95*p['B']/.05).astype(int)
            for g in [1,6,48]:
                for jc,c in enumerate(C if k else C[:1]):
                    ref=p['ref'][jc]
                    tag='g%d_c%d'%(g,jc)
                    x=z[tag+'_x'];y=np.unpackbits(z[tag+'_y'],axis=1)
                    assert y.shape==(len(x),N) and set(levels)<=set(x) and (np.diff(x)>0).all()
                    u=(q[tag][:,0]>=cap)
                    direct=y[x==1.][0]
                    diffs=np.sum(direct!=u)
                    lo,hi=bracket(x,y);loA,hiA=bracket(x,y[:,:128]);loB,hiB=bracket(x,y[:,128:])
                    if lo>0 and np.isfinite(hi):assert hi-lo<=.003125001
                    vals=y.sum(1).astype(int);dv=np.diff(y.astype(int),axis=0)
                    low=vals[np.isin(x,levels)]<j
                    high=vals[np.isin(x,levels)]>N-j
                    # Lower bound on a first crossing on the prescribed grid: all points up to it are below half.
                    ln=int(np.cumprod(low).sum())
                    lower=levels[ln-1] if ln else 0.
                    upper=levels[np.where(high)[0][0]] if high.any() else np.inf
                    t=dict(a=k/10,c=c,V=V[iv],width=g,ell=E[ie],ref=ref)
                    for a,n,yr in zip(x,vals,y):
                        grid.append(dict(**t,ratio=a,strength=a*ref,main=int(a in levels),completed=n,N=N,
                            success_bits=np.packbits(yr).tobytes().hex()))
                    table.append(dict(**t,lo=lo*ref,hi=hi*ref,Alo=loA*ref,Ahi=hiA*ref,Blo=loB*ref,Bhi=hiB*ref,
                        cilo=lower*ref,cihi=upper*ref,tail_rank=j,lower_bound=lo==0,unreached=int(np.isinf(hi)),evaluations=len(x),
                        reference_n=int(direct.sum()),mismatch=int(diffs),individual_reversals=int((dv<0).any(0).sum()),
                        aggregate_reversals=int((np.diff(vals)<0).sum()),recross=int(((vals[:-1]>=N/2)&(vals[1:]<N/2)).sum())))
    d=pd.DataFrame(table)
    if not len(d):return
    c=contrasts(d)
    print('station problems',len(d),'wall evaluations',sum(d.evaluations)*N,'fixed grid rank',j,'coverage',1-2*ntest*binom.cdf(j-1,N,.5))
    print(d.groupby('width')[['lower_bound','unreached','individual_reversals','aggregate_reversals','recross','mismatch']].sum().to_string())
    if not c.empty:
        print(c.groupby('width')[['steps_dn','steps_up','all_dn','all_up','dn','up','both_dn','both_up','cidn','ciup']].sum().to_string())
        print(c.groupby('width')[['min_drop','max_drop']].median())
    if full:
        assert len(c)==435 and len(d)==2175
        for key,val in [('capacity_o',d),('contrast_o',c),('brackets_o',pd.DataFrame(grid))]:
            val.to_csv(OUT/(key+'.csv'),index=False,float_format='%.14g')
    return d,c
if __name__=='__main__':summarize('preview' not in sys.argv)

