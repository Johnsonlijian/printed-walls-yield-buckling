"""Paired endpoint checks, including unchanged and tied directions. Requires a complete strict block."""
from audit_r import *
def pairs(ds):
    a=ds[(ds.profile=='legacy')&(ds.draw==0)].copy()
    b=ds[(ds.profile=='tight')&(ds.draw==0)].copy()
    key=['series','draw','li','width','a','c','V','ell','s_ref']
    m=a.merge(b,on=key,suffixes=('0','1'),validate='one_to_one')
    assert len(b)==len(m)==583
    assert (m.maxres1<5.e-11).all() and (m.maxcompat1<5.e-15).all() and (m.max_static_projection1<5.e-10).all()
    m['common']=(m.J0==m.J1)&(m.end_ties0==1)&(m.course0==m.course1)
    m['time_diff']=(m.firsttime0-m.firsttime1).abs().where(m.common)
    v=m[m.li.isin([0,4])]
    assert len(v)==580
    rows=[]
    for (s,g),z in v.groupby(['series','width']):
        zz=z.sort_values('li')
        assert len(zz)==2
        u,w=zz.iloc[0],zz.iloc[1]
        assert u.li==0 and w.li==4
        r=dict(series=s,width=g,a=u.a,c=u.c,V=u.V)
        for j in ['0','1']:
            for var in ['first','course','lag']:
                r['d_'+var+j]=w[var+j]-u[var+j]
            r['reversed'+j]=int(r['d_first'+j]*r['d_course'+j]<0)
        for col in ['first','course','lag']:
            r['changed_'+col]=int(np.sign(r['d_'+col+'0'])!=np.sign(r['d_'+col+'1']))
        rows.append(r)
    p=pd.DataFrame(rows)
    summaries=[]
    for g,t in v.groupby('width'):
        d=p[p.width==g]
        r=dict(width=g,n=len(t))
        for q in ['first','course','I','J','disjoint']:
            r['changed_'+q]=int((t[q+'0']!=t[q+'1']).sum())
        r.update(direction_changes=int(d.changed_course.sum()),max_shift=max(abs(t.course0-t.course1)),
                 reversals=int(d.reversed1.sum()),release=int(t.age_release1.sum()),n_common=int(t.common.sum()),
                 median_time=t.time_diff.median(),max_time=t.time_diff.max())
        for j in ['0','1']:
            h=d['d_course'+j]
            r.update({k+j:v for k,v in zip(['earlier','tied','later','mean'],[(h<0).sum(),(h==0).sum(),(h>0).sum(),h.mean()])})
        summaries.append(r);print(r)
    assert (p[p.series==44].query('width==1').reversed1==1).all()
    p.to_csv(OUT/'strict_pairs_r.csv',index=False)
    m.sort_values(key).to_csv(OUT/'strict_cases_r.csv',index=False)
    pd.DataFrame(summaries).to_csv(OUT/'strict_totals_r.csv',index=False)
    print(m.loc[(m.course0!=m.course1)|(m.li.isin([1,2,3])),['series','width','li','first0','first1','course0','course1','firsttime0','firsttime1']].to_string(index=False))
    z=ds[ds.profile.isin(['legacy','iter','tol','q','h','tight','eighth'])&(ds.draw==0)]
    u=z.groupby('profile')
    t=u[['steps','episodes','samples','bad','cuts','age_release','age_recovered','retries']].sum()
    t['paths']=u.size()
    for k in ['maxerr','maxres','maxcompat','maxit','relative_episode','chain_raw','relative_chain','chain_error','max_settle','eqmax','max_static_projection']:
        t[k]=u[k].max()
    t.to_csv(OUT/'balance_totals_r.csv')
    return p,m
if __name__=='__main__':pairs(audit())

