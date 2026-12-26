"""Paired endpoint comparisons by draw. The two-sided exact sign checks omit course ties."""
import pandas as pd,numpy as np
from scipy.stats import binomtest
from pathlib import Path
out=Path(__file__).resolve().parent/'results'
def run():
    x=pd.read_csv(out/'ends_o.csv')
    assert len(x)==768 and len(x.drop_duplicates(['s','draw','ell','group']))==768
    results=[]
    for s in [1.9,2.3]:
        for g in [1,48]:
            z=x[(x.s==s)&(x.group==g)]
            for key in ['first','contact_course','lag']:
                b=z.pivot(index='draw',columns='ell',values=key)
                assert b.shape==(96,2) and b.index.tolist()==list(range(1,97))
                d=b[4]-b[.25];earlier=int((d<0).sum());later=int((d>0).sum())
                p=binomtest(later,later+earlier,.5).pvalue if later+earlier else 1.
                results.append(dict(s=s,width=g,measure=key,short=b[.25].mean(),long=b[4].mean(),earlier=earlier,same=int((d==0).sum()),later=later,mean=d.mean(),mcse=d.std(ddof=1)/np.sqrt(len(d)),sign_p=p,contact_p4=min(1.,4*p) if key=='contact_course' else np.nan))
    for r in results:
        u=x[(x.draw>24)&(x.s==r['s'])&(x.group==r['width'])].pivot(index='draw',columns='ell',values=r['measure'])
        d=u[4.]-u[.25]
        assert len(d)==72
        p=binomtest(int((d>0).sum()),int((d!=0).sum()),.5).pvalue if (d!=0).any() else 1.
        r.update(remaining_earlier=(d<0).sum(),remaining_same=(d==0).sum(),remaining_later=(d>0).sum(),remaining_mean=d.mean(),
                 remaining_contact_p4=min(1.,4*p) if r['measure']=='contact_course' else np.nan)
    y=pd.DataFrame(results)
    print(y.round(6).to_string(index=False))
    y.to_csv(out/'endpoint_o.csv',index=False)
if __name__=='__main__':run()

