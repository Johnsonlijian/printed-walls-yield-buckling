"""Independent episode audit on the sampled time histories and their exact endpoint scalars."""
from starts_o import *
from contact_o import filename
from collections import Counter
import sys,json
marknames='elapsed fill tip z rotation gap K gravity incoming U plastic damping'.split()
def one(tag,rows,grow,baseline,mode='base',trace=True):
    d,g,s=tag
    ns=grow.held.to_numpy(int)
    assert grow.strip.tolist()==list(range(len(ns))) and len(ns)=={0:1,1:48,6:8,48:1}[g]
    assert ns.min()==baseline.layers and ns.argmin()==baseline['index']
    assert np.all(rows['draw']==d) and np.all(rows.group==g) and np.all(rows.s==s)
    stop=rows.course.max();contact=rows[rows.contact==1]
    assert len(contact) and contact.course.min()==stop
    controlling=list(contact.strip.astype(int))
    assert np.all(rows['first']==ns[rows.strip]+1)
    assert np.all(rows.contact==(rows.gap<=0)) and np.all(rows.contact==(rows.horizontal>0))
    assert rows.gap.min()>=-1.000001e-4
    assert (rows.loc[rows.contact==0,'K']<=1.000001e-7).all()
    assert (rows.loc[rows.contact==0,'fill']>=1-1.e-7).all()
    assert rows.maxres.max()<=2.000001e-10 and rows.maxcompat.max()<=2.000001e-14
    assert rows.maxerr.max()<1e-8
    assert rows.plastic.min()>=-1e-12 and rows.damping.min()>=-1.e-14
    expected={(j,h) for j,q in enumerate(ns) for h in range(int(q)+1,stop+1)}
    assert len(rows)==len(expected) and set(zip(rows.strip,rows.course))==expected
    assert np.all(np.isfinite(rows.to_numpy(float)))
    peak=max(abs(rows.gravity)+rows.incoming);sampled=0.;times=0;settled=0.;ratio=0.
    if trace:
        with np.load(filename(tag,mode).with_suffix('.npz')) as archive:
            assert len(archive.files)==len(rows)
            for r in rows.itertuples():
                m=archive['j%d_n%d'%(r.strip,r.course)]
                assert len(m)>0 and m.shape[1]==12 and np.isfinite(m).all()
                assert np.allclose(m[-1],[getattr(r,k) for k in marknames],rtol=2.e-11,atol=1.e-12)
                assert np.diff(m[:,0]).min()>0. and np.diff(m[:,1]).min()>-1.e-10
                assert m[:-1,5].min()>0 and m[:,6].min()>=0.
                assert np.min(np.diff(m[:,10:],axis=0))>-1e-10
                residual=m[:,7]+m[:,8]+r.initial_U-(m[:,9]+m[:,6]+m[:,10]+m[:,11])
                assert abs(residual).max()<=r.maxerr+1.e-12
                sampled=max(sampled,abs(residual).max());times+=len(m)
    worst=0.;chain=0.;raw=0.;adj=0.;closure=0.
    for strip,q in rows.groupby('strip'):
        assert np.all(np.diff(q.course)==1)
        # Project only where another course actually uses the post-arrest state.
        z=q.iloc[0];b=q.iloc[-1]
        lhs=z.Uold+z.Gold+q.age.sum()+q.G_added.sum()+q.incoming.sum()
        rhs=b.U+b.Gend+b.K+q.pre_plastic.sum()+q.plastic.sum()+q.damping.sum()+q.post_plastic.iloc[:-1].sum()
        corrections=q.relax.sum()+q.projection.iloc[:-1].sum()
        gap=lhs-rhs
        err=gap-corrections
        chain=max(chain,abs(err))
        net=(abs(q.gravity)+q.incoming).sum()
        assert net>0
        raw=max(raw,abs(gap));adj=max(adj,abs(corrections))
        ratio=max(ratio,abs(err)/net)
        closure=max(closure,abs(err-q.error.sum()))
        assert abs(err-q.error.sum())<2e-10
        if len(q)>1:
            pre=q.Uold.to_numpy()[1:]+q.Gold.to_numpy()[1:]
            post=(q.U+q.Gend+q.K-q.projection-q.post_plastic).to_numpy()[:-1]
            assert np.max(abs(pre-post))<2.e-10
    term=rows.gravity+rows.incoming+rows.initial_U-rows.U-rows.K-rows.plastic-rows.damping
    assert abs(term-rows.error).max()<2.e-11
    winning=contact[contact.strip==min(controlling)].iloc[0]
    return dict(draw=d,group=g,s=s,control=int(ns.argmin()),first=int(ns.min()+1),tied_at_start=int((ns==ns.min()).sum()),
       contact_course=stop,lag=stop-ns.min()-1,changed=int(ns.argmin() not in controlling),
       disjoint=int(all(ns[j]>ns.min() for j in controlling)),tied_at_contact=len(controlling),
       winner_ids=' '.join(map(str,sorted(controlling))),episodes=len(rows),arrest=len(rows)-len(contact),prefixes=len(set(rows.strip)),
       earliest_time_local=contact.elapsed.min(),latest_time_local=contact.elapsed.max(),first_id_tip=winning.tip,
       maxabs_projection=max(abs(rows.projection)),maxabs_relax=max(abs(rows.relax)),max_settle=max(abs(rows.settle)),
       max_work_defect=rows.maxerr.max(),worst_residual=rows.maxres.max(),max_compat=rows.maxcompat.max(),min_gap=rows.gap.min(),
       chain_raw=raw,chain_corrections=adj,chain_residual=chain,chain_scaled=ratio,chain_crosscheck=closure,
       sampled_error=sampled,samples=times,steps=int(rows.steps.sum()),min_step=rows.dt_min.min(),max_kinetic=rows.peak_K.max())
def collect(partial=False,trace=True):
    q=pd.read_csv(OUT/'growth_o.csv')
    r=pd.read_csv(OUT/'sharing.csv')
    assert len(q)==11136 and len(r)==768
    alls=[];summary=[]
    for tag,a in q.groupby(['draw','group','s']):
        f=filename(tag).with_suffix('.csv')
        if not f.exists() and partial:continue
        v=pd.read_csv(f, float_precision='round_trip')
        d,g,s=tag
        t=r[(r.draw==d)&(r.group==g)&(r.s==s)].iloc[0]
        info=one(tag,v,a,t,trace=trace);summary.append(info);alls.append(v)
    b=pd.DataFrame(summary);v=pd.concat(alls,ignore_index=True)
    print('histories',len(b),'episodes',len(v),'steps',b.steps.sum(),'samples',b.samples.sum(),flush=True)
    print(b.groupby(['s','group']).agg({'first':'median','contact_course':'median','lag':['max','mean',lambda x:sum(x>0)],'changed':'sum','disjoint':'sum','episodes':'sum','arrest':'sum'}).round(3).to_string())
    print('maxima',b[['max_work_defect','worst_residual','max_compat','maxabs_relax','maxabs_projection','chain_raw','chain_residual','chain_scaled','chain_crosscheck','max_settle']].max().to_dict(),flush=True)
    if not partial:
        assert len(b)==768
        b.to_csv(OUT/'contact_o.csv',index=False)
        v.to_csv(OUT/'episodes_o.csv',index=False)
        assert np.all(b.lag>=0)
    return b,v
if __name__=='__main__':collect('preview' in sys.argv,'quick' not in sys.argv)

