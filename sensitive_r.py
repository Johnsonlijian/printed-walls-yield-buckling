"""Inspect every course mismatch, and every originally selected reversal. Use one strip set per course."""
from audit_r import *
def compare(ds):
    d=ds[ds.draw==0].copy()
    z=d[d.profile=='legacy'].merge(d[d.profile=='tight'],on=['series','li','width'],suffixes=('0','1'))
    changes=z[(z.course0!=z.course1)&z.li.isin([0,4])]
    cases=set((a.series,a.li,a.width) for a in changes.itertuples())
    keys=cases|{(144,4,1),(144,2,1),(47,3,48)}
    for i in (14,36,39,44,72):
        for l in (0,4):keys.add((i,l,1))
    rec=[]
    for i,l,g in sorted(keys):
        x=d[(d.series==i)&(d.li==l)&(d.width==g)].set_index('profile')
        for p in ('legacy','h','q'):assert p in x.index,(i,l,g)
        if l in (0,4):assert 'tight' in x.index
        if (i,l,g)==(144,4,1):assert 'eighth' in x.index
        a=x.loc['legacy']
        w=dict(series=i,li=l,width=g,ell=a.ell,a=a.a,c=a.c,V=a.V,exception=int((i,l,g) in cases))
        for p in ['legacy','h','q','iter','tol','tight','eighth']:
            if p in x.index:
                for col in ('first','course','I','J','firsttime','lag','age_release'):
                    w[p+'_'+col]=x.loc[p,col]
        rec.append(w)
    t=pd.DataFrame(rec)
    t.to_csv(OUT/'sensitive_paths_r.csv',index=False)
    print(t[['series','li','width','legacy_course','h_course','q_course','iter_course','tol_course','tight_course','eighth_course']].to_string(index=False))
    ix=t[t.exception==1]
    print('half and quarter agree',sum(ix.h_course==ix.q_course),len(ix))
    print('half matches joint',sum(ix.h_course==ix.tight_course))
    for i in [14,36,39,44,72]:
        r=t[(t.series==i)&(t.width==1)].sort_values('li')
        assert len(r)==2
        print('signs',i,[(p,int(r[p+'_first'].diff().iloc[1]),int(r[p+'_course'].diff().iloc[1])) for p in ['legacy','h','q','iter','tol','tight']])
if __name__=='__main__':compare(audit())

