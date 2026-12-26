from plate import *
from study import summary
import pandas as pd
def ref_test():
    df=pd.read_csv(ROOT/'data/plate_reference.csv')
    assert len(df)==1920 and not df.duplicated(['k','i']).any()
    vals=[]
    for k,r in df.groupby('k'):
        x=k/10
        assert np.all(r.i.values==np.arange(128)) and r.l_cont.notna().all()
        eps=np.stack([np.random.default_rng((k+1)*1000000+i).standard_normal((70,48)) for i in r.i])
        M=mult(fields(eps,1),.15)
        B=buck(M,x,round(40+16*x),(5,6),check=True)
        C=buck(M,x,round(40+16*x),(8,9))
        for c in [.1,1.424]:
            xp=x*c; bb=r.l_cont.to_numpy()
            t=critical(bb,M,xp); u=critical(B,M,xp); w=critical(C,M,xp)
            for s in np.linspace(1.4,3.3,20):
                assert np.array_equal(t>s,plastic(M,s,xp)<bb)
            for i in range(len(t)):
                vals.append((k,c,i,bb[i],B[i],C[i],t[i],u[i],w[i]))
    pd.DataFrame(vals,columns='k c i Bref B Bhi Tref T Thi'.split()).to_csv(OUT/'match.csv',index=False)
def controls():
    out=[]; res=[]; sam=[]; dem=[]
    for k in (0,1,5,10,14):
        x=k/10; guess=round(40+16*x)
        M=np.ones((1,82,48)); bc=buck(M,x,guess,(5,6))[0]
        dem.append([x,bc,buck(M,x,guess,(8,9))[0],np.ceil(bc/.05)])
        rng=np.random.default_rng(52610+k)
        N=1024; E=rng.standard_normal((N,78,48))
        G=fields(E,1); V=fields(rng.standard_normal(E.shape),1); Y=mult(G,.15)
        B=buck(Y,x,guess,(5,6))
        for age,rho in [(False,1.),(False,.5),(False,0.),(False,-.5),(True,1.)]:
            y=mult(rho*G+np.sqrt(1-rho**2)*V,.15)
            Ht=buck(Y,x,guess,(5,6),age=True) if age else B
            for c in [.1,1.424]:
                xp=c*x; U=critical(Ht,y,xp,age=age)
                for s in [1.9,2.4,2.7]:
                    assert np.all((U>s)==(plastic(y,s,xp,age=age)<Ht))
                out.append(dict(xi=x,c=c,age=age,rho=rho,p19=(U>1.9).mean(),p24=(U>2.4).mean(),**summary(Ht,U)))
        for ell in [.25,1.,4.]:
            # Nested odd refinement keeps the same cell-centre process values.
            for batch in range(4):
                fine=fields(rng.standard_normal((64,78,432)),ell)
                for r in (9,3,1):
                    m=mult(fine[:,:,r//2::r],.15)
                    heights=buck(m,x,guess,(5,6))
                    for c in [.1,1.424]:
                        t=critical(heights,m,c*x)
                        res.extend((x,c,ell,m.shape[2],64*batch+j,H,T) for j,(H,T) in enumerate(zip(heights,t)))
        if k in (1,5,14):
            for rep in range(4):
                y=mult(fields(np.random.default_rng(871000+100*k+rep).standard_normal(E.shape),1),.15)
                h=buck(y,x,guess,(5,6))
                for c in [.1,1.424]:
                    t=critical(h,y,c*x)
                    sam.extend((x,c,rep,i,b,s) for i,(b,s) in enumerate(zip(h,t)))
    for f,a,names in [('controls',out,''),('sampling',res,'xi c ell nx i B T'),('repeat',sam,'xi c rep i B T'),('uniform',dem,'xi B Bhi layer')]:
        pd.DataFrame(a,columns=names.split() if names else None).to_csv(OUT/(f+'.csv'),index=False)
if __name__=='__main__':
    ref_test()
    controls()
