"""Station-level and paired checks. Resample units are the 256 innovation arrays within each growth block.
All group medians and count directions are descriptive. The MC standard error propagates the shared inputs.
"""
from plates_o import *
from collections import defaultdict
def stats(g):
    a=np.asarray(g)
    inc=np.diff(a,axis=1);end=a[:,-1]-a[:,0]
    return dict(n=len(end),down=int((inc<0).sum()),up=int((inc>0).sum()),tie=int((inc==0).sum()),
            monotone_down=int((inc<0).all(1).sum()),monotone_up=int((inc>0).all(1).sum()),
            ends_down=int((end<0).sum()),ends_up=int((end>0).sum()),ends_equal=int((end==0).sum()),
            first_avg=a[:,0].mean(),last_avg=a[:,-1].mean(),mean_change=end.mean(),min_change=end.min(),max_change=end.max())
def evalgrid(full=True):
    summaries=[];panels=[];shapes=[];draws=[];detailed=[]
    sets=defaultdict(list);blocks=defaultdict(dict)
    pred='continuous axial small offset large oneback axial95 offset95'.split()
    for k in range(15):
        for iv in range(5):
            jobs=[(k,iv,i) for i in range(5)]
            if not all(file(j,'coupled').exists() for j in jobs):
                if full:raise ValueError(('missing',k,iv))
                continue
            P=[];F=[]
            for job in jobs:
                with np.load(file(job,'plate')) as z:P.append(dict(z))
                with np.load(file(job,'coupled')) as z:F.append(dict(z))
            for j,c in enumerate(C if k else C[:1]):
                label=dict(a=k/10,c=c,V=V[iv])
                B=np.stack([b['B'] for b in P])
                base=P[0]['ref'][j];assert all(b['ref'][j]==base for b in P)
                raw={u:np.array([b[u][j] for b in P]) for u in pred+['first','ratio','tangent']}
                assert np.all(raw['oneback']<=raw['offset']) and np.all(raw['axial95']<=raw['offset95'])
                assert np.all(raw['small']<=raw['offset']) and np.all(raw['offset']<=raw['large'])
                seq={u:raw[u] for u in pred}
                hits=raw['first']>0
                seq.update(B=B,hit=hits*1.,lead=(raw['offset95']>=base)*1.,tangent=(hits&(raw['tangent']<=1))*1.,
                        nolead=(hits&(raw['first']*.05>.95*B))*1.,changed_area=raw['ratio'])
                cg={}
                for g in [1,6,48]:
                    x=np.stack([b['g%d_c%d'%(g,j)] for b in F])
                    assert np.isfinite(x).all() and x[:,:,3].max()<2e-9
                    n=x[:,:,0];th=np.floor(.95*B/.05)
                    assert (n<78).all(),(k,c,iv,g,int((n==78).sum()))
                    pre='w'+str(g)+'_'
                    seq[pre+'completed']=n
                    seq[pre+'median']=n
                    seq[pre+'low']=n
                    seq[pre+'early']=(n<th)*1.
                    seq[pre+'yielded']=(x[:,:,2]>0)*1.
                    seq[pre+'tie']=(x[:,:,5]>1)*1.
                    seq[pre+'tangent_fail']=(x[:,:,4]==1)*1.
                    cg[g]=x
                    heights=n[-1]-n[0]
                    detailed.append(dict(**label,width=g,s=base,first=n[0].mean(),last=n[-1].mean(),mean_change=heights.mean(),
                       smaller=int((heights<0).sum()),tied=int((heights==0).sum()),larger=int((heights>0).sum()),
                       D_SE=heights.std(ddof=1)/np.sqrt(N),lower_half=heights[:128].mean(),upper_half=heights[128:].mean(),
                       early_short=seq[pre+'early'][0].mean(),early_long=seq[pre+'early'][-1].mean(),
                       code1=(x[:,:,4]==1).sum(),code2=(x[:,:,4]==2).sum(),code3=(x[:,:,4]==3).sum(),code4=(x[:,:,4]==4).sum(),code5=(x[:,:,4]==5).sum()))
                tables=[]
                for part,slice_ in enumerate([slice(None),slice(0,128),slice(128,256)]):
                    t={}
                    for key,values in seq.items():
                        y=values[:,slice_]
                        if key in pred or key.endswith('_median'):m=np.median(y,axis=1)
                        elif key.endswith('_low'):m=np.quantile(y,.05,axis=1)
                        else:m=y.mean(1)
                        t[key]=m;sets[part,key].append(m)
                        if part==0:
                            v=values[-1]-values[0]
                            if key in pred or key.endswith(('_median','_low')):continue
                            blocks[key].setdefault(k,np.zeros(N))
                            blocks[key][k]+=v
                    tables.append(t)
                for ie,ell in enumerate(E):
                    panels.append(dict(**label,ell=ell,ref=base,**{key:z[ie] for key,z in tables[0].items()}))
                for key in pred:
                    t=tables[0][key]
                    shapes.append(dict(**label,metric=key,short=t[0],long=t[-1],decline_pct=100*(1-t[-1]/t[0]),falls=int((np.diff(t)<0).sum()),
                          half_A_down=int(tables[1][key][-1]<tables[1][key][0]),half_B_down=int(tables[2][key][-1]<tables[2][key][0])))
    for (part,key),t in sets.items():
        row=dict(metric=key,half=part,**stats(t))
        if part==0 and key in blocks:
            arr=np.array(list(blocks[key].values()))
            row['paired_SE']=np.sqrt(arr.var(axis=1,ddof=1).sum()/N)/len(t)
            assert abs(row['mean_change']-arr.sum(0).mean()/len(t))<1e-10
        summaries.append(row)
    d=pd.DataFrame(summaries);w=pd.DataFrame(detailed);s=pd.DataFrame(shapes);p=pd.DataFrame(panels)
    if full:
        assert len(p)==725 and len(s)==145*len(pred) and len(w)==435
        for name,x in [('grid',p),('directions',d),('strengths',s),('widths',w)]:
            x.to_csv(OUT/(name+'_o.csv'),index=False,float_format='%.14g')
    print(d[(d.half==0)&(~d.metric.str.contains('tie|area|tangent_fail|median|_low|yielded'))][['metric','n','down','up','monotone_down','ends_down','ends_up','first_avg','last_avg','mean_change','paired_SE']].round(5).to_string(index=False))
    return p,d,s,w
if __name__=='__main__':
    import sys
    evalgrid('preview' not in sys.argv)

