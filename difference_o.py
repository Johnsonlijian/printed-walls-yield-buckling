"""Four matched branches. Estimate endpoint contrasts and the interaction on the risk-difference scale."""
import numpy as np,pandas as pd
from pathlib import Path
OUT=Path(__file__).resolve().parent/'results'
def decoded(x):return np.frombuffer(bytes.fromhex(x),dtype=np.uint8)
def summarize():
    cols=['a','c','V','width','ell']
    x=pd.read_csv(OUT/'factor_o.csv',dtype=str)
    z=pd.read_csv(OUT/'substeps_o.csv',dtype=str)
    for w in [x,z]:w[cols]=w[cols].astype(float)
    v=x.merge(z[cols+['target','before']],on=cols,validate='1:1')
    q={}
    assert len(v)==870
    names=['straight_elastic','straight_active','bow_elastic','bow_active']
    for row in v.itertuples():
        target=decoded(row.target)
        assert target.max()<78 and len(target)==256
        assert np.array_equal(decoded(row.before),decoded(row.bow_active_bytes))
        for name in names:
            hit=(decoded(getattr(row,name+'_bytes'))<target).astype(float)
            assert int(hit.sum())==int(getattr(row,name+'_early'))
            q[row.width,name,row.a,row.c,row.V,row.ell]=hit
    out=[]
    for g in [1,6,48]:
        effects={}
        for tag in names+['interaction']:
            flag=tag=='interaction'
            if flag: d=effects[names[3]]-effects[names[2]]-effects[names[1]]+effects[names[0]]
            else:
                d=np.zeros((15,2,256))
                for (width,kind,a,c,v,e),y in q.items():
                    if width==g and kind==tag:d[round(10*a),int(e==4)]+=y
                effects[tag]=d
            m=d.sum(axis=0).mean(axis=1)*100/145
            sd=np.sqrt((d[:,1]-d[:,0]).var(1,ddof=1).sum()/256)*100/145
            out.append(dict(width=g,marker=tag,short=m[0],long=m[1],difference=m[1]-m[0],mcse=sd))
    f=pd.DataFrame(out);f.to_csv(OUT/'difference_o.csv',index=False)
    print(f.round(4).to_string(index=False))
if __name__=='__main__':summarize()

