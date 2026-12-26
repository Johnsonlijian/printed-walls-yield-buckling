"""Recount static controls, compare the archived decision bits, and measure matching contact shifts.
No incomplete wall is counted as a physical event. No implicit independent replications across lengths.
"""
from audit_r import ROOT,OUT,audit
import numpy as np,pandas as pd,sys,json
def controls(partial=False):
    t=pd.read_csv(OUT/'length_series.csv')
    q=pd.read_csv(OUT/'decisions_p.csv',dtype={'success_bits':str})
    q=q[(q.panel=='grid145_gamma0_endpoints')&(q.ratio==1)].set_index(['a','c','V','ell','width'])
    assert len(q)==580
    ans=[];contrast=[];blocks=[]
    for i,row in t.iterrows():
        f=ROOT/'iteration'/('%03d.npz'%i)
        if not f.is_file() and partial:continue
        with np.load(f) as z:
            for g in (1,48):
                prior=None
                for li,ell in enumerate((.25,.5,1,2,4)):
                    B=z['b%d'%li];T=z['t%d'%li]
                    A=z[f'w{g}_{li}'];goal=np.floor(.95*B/.05).astype(int)
                    assert np.isfinite(A).all() and np.isfinite(T).all() and A.shape==(256,3,8)
                    N=A[:,:,0].astype(int)
                    passed=N>=goal[:,None]
                    if li in (0,4):
                        ref=q.loc[(row.xi,row.c,row.v,ell,g),'success_bits']
                        assert ref==np.packbits(passed[:,0]).tobytes().hex(),(i,g,li)
                    x=dict(series=i,a=row.xi,c=row.c,V=row.v,width=g,li=li,ell=ell,s_ref=row.m1,
                           n=256,draw0=int(N[0,0]),draw0t=goal[0],draw0T=T[0],medianT=np.median(T),pr_yield=(T>row.m1).mean())
                    for j,p in enumerate(['base','iter','tol']):
                        x['mean_'+p]=N[:,j].mean()
                        x['miss_'+p]=sum(~passed[:,j])
                        x['cap_'+p]=sum(A[:,j,1]==5)
                        x['stripcap_'+p]=int(A[:,j,6].sum())
                        x['res_'+p]=A[:,j,4].max()
                        x['top_'+p]=int((N[:,j]>=78).sum())
                        if j:
                            base=j-1
                            x['hold_change_'+p]=sum(N[:,j]!=N[:,base])
                            x['max_change_'+p]=abs(N[:,j]-N[:,base]).max()
                            x['target_change_'+p]=sum(passed[:,j]!=passed[:,base])
                            x['index_or_tie_change_'+p]=np.any(A[:,j,2:4]!=A[:,base,2:4],axis=1).sum()
                    if li==0:short=N.copy();fail0=~passed[:,0]
                    else:
                        x['step_delta']=np.mean(N[:,0]-prior)
                    if li==4:
                        d=N-short
                        blocks.append((row.xi,g,d[:,0].copy()))
                        contrast.append(dict(series=i,a=row.xi,c=row.c,V=row.v,width=g,
                            mean_shift=d[:,0].mean(),mcse=d[:,0].std(ddof=1)/16,
                            losses=(d[:,0]<0).sum(),ties=(d[:,0]==0).sum(),gains=(d[:,0]>0).sum(),
                            miss_delta_pct=100*((~passed[:,0]).mean()-fail0.mean()),
                            shift_iter=d[:,1].mean(),shift_tol=d[:,2].mean()))
                    prior=N[:,0].copy()
                    ans.append(x)
    v=pd.DataFrame(ans);w=pd.DataFrame(contrast)
    print('static finished pairs',len(w),'and endpoints cross-checked against bit vectors',len(w)*2)
    if partial and len(v)!=1450:return v,w
    assert len(v)==1450 and len(w)==290
    assert v.filter(regex='^top_').values.sum()==0
    assert (v.hold_change_iter>=v.target_change_iter).all()
    desc=[]
    for g in (1,48):
        u=v[v.width==g];z=w[w.width==g]
        grouped={}
        for a,k,x in blocks:
            if g==k:grouped.setdefault(a,[]).append(x)
        se=(sum(np.var(np.sum(x,axis=0),ddof=1) for x in grouped.values())/256)**.5/145
        b=u.pivot(index='series',columns='li',values='mean_base').to_numpy()
        stats=dict(width=g,mean=z.mean_shift.mean(),block_mcse=se,positive=(z.mean_shift>0).sum(),zero=(z.mean_shift==0).sum(),
           negative=(z.mean_shift<0).sum(),all_up=(np.diff(b)>0).all(axis=1).sum(),all_down=(np.diff(b)<0).all(axis=1).sum(),
           changed_iter=(np.sign(z.shift_iter)!=np.sign(z.mean_shift)).sum(),changed_tol=(np.sign(z.shift_tol)!=np.sign(z.shift_iter)).sum())
        for c in ['cap_base','stripcap_base','cap_iter','hold_change_iter','target_change_iter','hold_change_tol','target_change_tol']:
            stats[c]=u[c].sum()
        desc.append(stats);print(stats)
    pd.DataFrame(desc).to_csv(OUT/'iteration_totals_r.csv',index=False)
    v.to_csv(OUT/'iteration_grid_r.csv',index=False)
    w.to_csv(OUT/'iteration_pairs_r.csv',index=False)
    return v,w
def dynamic(dataset,draw=0,verify=True):
    z=dataset[dataset.draw==draw].copy()
    q=z[z.profile=='legacy'].sort_values(['series','li','width']).reset_index(drop=True)
    assert len(q)==1450 and not q.duplicated(['series','li','width']).any()
    if verify:
        v=pd.read_csv(OUT/'iteration_grid_r.csv')
        m=q.merge(v,on=['series','li','width','a','c','V','ell','s_ref'],validate='one_to_one')
        assert len(m)==1450
        if draw==0:assert (m.draw0+1==m['first']).all()
    comparisons=[]
    for (i,g),t in q.groupby(['series','width']):
        t=t.sort_values('li')
        assert t.li.to_list()==[0,1,2,3,4]
        d=dict(series=i,a=t.a.iloc[0],c=t.c.iloc[0],V=t.V.iloc[0],width=g)
        for k in ('first','course','lag'):
            vec=t[k].to_numpy()
            diff=np.diff(vec)
            for j,x in enumerate(vec):d[k+str(j)]=x
            d['d_'+k]=vec[-1]-vec[0]
            d['ups_'+k]=(diff>0).sum()
            d['downs_'+k]=(diff<0).sum()
            d['level_'+k]=(diff==0).sum()
        d['recovery_ends']=int(t.allow_age.iloc[[0,-1]].sum()>0)
        d['release_ends']=int(t.age_release.iloc[[0,-1]].sum()>0)
        d['recovery_any']=int(t.allow_age.sum()>0)
        d['release_any']=int(t.age_release.sum()>0)
        d['sign_change']=int(np.sign(d['d_first'])!=np.sign(d['d_course']))
        d['opposite']=int(d['d_first']*d['d_course']<0)
        assert d['d_course']==d['d_first']+d['d_lag']
        comparisons.append(d)
    w=pd.DataFrame(comparisons)
    for g,x in w.groupby('width'):
        print('width',g)
        for selection in (x,x[x.recovery_ends==0],x[x.release_ends==0]):
            print('N',len(selection),'excluding any recovery or releases where applicable')
            for col in ['first','course']:
                u=selection['d_'+col]
                print('    ',col,'earlier/tie/later',(u<0).sum(),(u==0).sum(),(u>0).sum(),'mean',u.mean(),'all later',(selection['ups_'+col]==4).sum(),'all earlier',(selection['downs_'+col]==4).sum())
        print(x[['sign_change','opposite']].sum())
    print(q.groupby('width')[['lag','steps','episodes','samples','bad','age_release','age_recovered','disjoint']].sum().to_string())
    print('delayed',sum(q.lag>0),'max lag',q.lag.max())
    q.to_csv(OUT/'dynamic_grid_r.csv',index=False)
    w.to_csv(OUT/'dynamic_pairs_r.csv',index=False)
    return q,w
def refinement(t):
    t=t.copy()
    adverse={14,36,39,44,72}
    t['selection']=np.where(t.series.isin(adverse),'reversal','benchmark')
    t.loc[((t.series==144)&(t.li==2)&(t.width==1))|((t.series==47)&(t.li==3)&(t.width==48)), 'selection']='long'
    mask=t.series.isin([0,12,57,64,97,134,144]) | t.selection.isin(['reversal','long'])
    selected=t[t.profile.isin(['legacy','h','q','iter','tol']) & (t.draw==0) & mask]
    rows=[];counts=[]
    for (i,d,l,g),z in selected.groupby(['series','draw','li','width']):
        if len(z)==1:continue
        assert set(z.profile)=={'legacy','h','q','iter','tol'}, (i,l,g,z.profile.values)
        z=z.set_index('profile')
        for before,after in [('legacy','h'),('h','q'),('legacy','q'),('legacy','iter'),('iter','tol')]:
            a,b=z.loc[before],z.loc[after]
            same=(a.J==b.J)
            rows.append(dict(series=i,draw=d,li=l,width=g,before=before,after=after,selection=a.selection,
               first0=a['first'],first1=b['first'],contact0=a.course,contact1=b.course,
               I0=a.I,I1=b.I,J0=a.J,J1=b.J,delay0=a.lag,delay1=b.lag,first_changed=int(a['first']!=b['first']),
               contact_changed=int(a.course!=b.course),I_changed=int(a.I!=b.I),J_changed=int(not same),disjoint_changed=int(a.disjoint!=b.disjoint),
               time0=a.firsttime,time1=b.firsttime,fill0=a['fill'],fill1=b['fill'],
               same_single=int(same and ('+' not in a.J) and a.course==b.course),local_diff=abs(a.firsttime-b.firsttime)))
    q=pd.DataFrame(rows)
    assert len(q)==46*5
    for (selection,a,b),v in q.groupby(['selection','before','after']):
        r=v[v.same_single==1].local_diff
        s=dict(selection=selection,before=a,after=b,n=len(v),same_single=len(r),median_time_difference=r.median(),max_time_difference=r.max())
        for key in ('first_changed','contact_changed','I_changed','J_changed','disjoint_changed'):s[key]=v[key].sum()
        counts.append(s);print(s)
    q.to_csv(OUT/'refinement_pairs_r.csv',index=False)
    selected[selected.profile!='legacy'].sort_values(['series','draw','li','width','profile']).to_csv(OUT/'refinement_cases_r.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'refinement_totals_r.csv',index=False)
    return q
if __name__=='__main__':
    if '--static' in sys.argv or '--all' in sys.argv:controls()
    if '--paths' in sys.argv or '--all' in sys.argv:
        t=audit();dynamic(t);refinement(t)

