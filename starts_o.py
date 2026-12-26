"""Reconstruct all strip growth states, preserving tied candidates for dynamic continuation."""
from paths import inputs,OUT,grow
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
import time,os
from pathlib import Path
WORK=Path(os.environ.get('WALL_WORK',str(OUT.parent/'scratch_o')))
def start(tag,alternate=None):
    draw,grp,s,k=tag
    A=inputs(draw,grp) if alternate is None else alternate
    alln=[];allq=[];allh=[];allW=[];allres=[];yielded=[]
    for a in A.T:
        m=a[:,None]
        row,(w,q,H,work)=grow(m,m,dict(s=s,k=k),end=70)
        alln.append(len(row));allq.append(np.pad(q,(0,156-len(q))))
        allh.append(np.pad(np.array(H)[:,:,0,:],((0,0),(0,78-len(row)),(0,0))))
        allW.append(work);allres.append(max(y['balance'] for y in row));yielded.append(next((y['n'] for y in row if y['plast']>1e-9),0))
    return A,np.array(alln),np.asarray(allq),np.asarray(allh),np.array(allW),np.array(allres),np.array(yielded)
def name(tag):return WORK/('d%d_g%d_s%d.npz'%(tag[0],tag[1],round(tag[2]*100)))
def dump(tag):
    data=start(tag)
    np.savez(name(tag),*data)
    n=data[1]
    return [(*tag[:3],j,len(n),n[j],data[5][j],data[6][j]) for j in range(len(n))]
if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    jobs=[(d,g,s,k) for d in range(1,97) for g in [1,6,0,48] for s in [1.9,2.3]]
    table=[];t=time.time()
    with ProcessPoolExecutor(9) as pool:
        for i,z in enumerate(pool.map(dump,jobs)):
            table+=z
            if i%64==63:print(i+1,round(time.time()-t,2),flush=True)
    v=pd.DataFrame(table,columns='draw group s strip ns held residual first_plastic'.split())
    v.to_csv(OUT/'growth_o.csv',index=False)
    q=v.loc[v.groupby(['draw','group','s']).held.idxmin()]
    f=q.merge(pd.read_csv(OUT/'sharing.csv'),on=['draw','group','s'],validate='1:1')
    assert len(v)==11136 and len(f)==768 and (f.held==f.layers).all() and (f.strip==f['index']).all()
    print('all initial states checked',len(v),v.residual.max())

