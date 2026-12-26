"""Independent post-check of saved dynamic results. Does not import the growth or motion solvers."""
import numpy as np, pandas as pd, os, sys, hashlib, json, io
from pathlib import Path
OUT=Path(__file__).resolve().parent/'results'
ROOT=Path(os.environ.get('WALL_R',str(OUT.parent.parent/'run')))
CACHE=ROOT/'audit'
MARKS='elapsed fill tip z rotation gap K gravity incoming U plastic damping'.split()
def checkfile(fn):
    f=Path(fn);raw=f.read_bytes()
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        sr=json.loads(str(z['summary']))
        i,dr,l,g,p=f.stem.split('_')
        assert (int(i),int(dr),int(l),int(g),p)==tuple(sr[q] for q in ['series','draw','li','width','profile'])
        sr['sha256']=hashlib.sha256(raw).hexdigest()
        T=z['static'];n=int(sr['course'])
        assert T.shape==(48//int(g),7) and np.isfinite(T).all() and np.all(T[:,3]<2.000001e-9)
        H=T[:,1].astype(int)
        initial=set(np.where(H==H.min())[0])
        assert H.min()+1==sr['first'] and sr['lag']==n-sr['first']
        mat=z['episodes'];names=z['names'];assert np.isfinite(mat).all()
        d=[dict(zip(names,q)) for q in mat]
        actual=[(int(q['strip']),int(q['course'])) for q in d]
        expected={(j,c) for j,u in enumerate(H) for c in range(u+1,n+1)}
        assert len(expected)==len(actual)==sr['episodes'] and set(actual)==expected
        assert all(q['first']==H[int(q['strip'])]+1 for q in d)
        assert len(z.files)==len(d)+4
        winners=set();work=0.;rel=0.;total=0;worst=0.;calls=0;peak=0.
        for a,(j,c) in zip(d,actual):
            m=z[f'j{j}_n{c}'];total+=len(m)
            assert len(m)>0 and np.isfinite(m).all() and m.shape[1]==12 and np.all(np.diff(m[:,0])>0)
            assert np.allclose(m[-1],[a[s] for s in MARKS],rtol=1e-11,atol=1e-12)
            assert m[:,1].max()<=1. and m[:,1].min()>=0 and np.all(np.diff(m[:,1])>=-2e-11)
            assert (m[:-1,5]>0).all() and (m[:,6]>=0).all() and (np.diff(m[:,10:],axis=0)>=-2e-11).all()
            assert (a['gap']<=0)==bool(a['contact']) and a['gap']>=-1.01e-4
            if a['contact']:
                assert a['course']==n
                winners.add(j)
            else:
                assert a['K']<=1e-7 and abs(a['fill']-1)<1e-7 and a['postiter']>=1
            defects=m[:,7]+m[:,8]+a['initial_U']-m[:,6]-m[:,9]-m[:,10]-m[:,11]
            assert abs(defects[-1]-a['error'])<2e-11
            assert np.max(abs(defects))<a['maxerr']+2e-12
            assert a['maxerr']<1e-8 and a['maxres']<2e-10 and a['maxcompat']<2e-14
            assert a['cuts']==a['bad']+a['ncut']+a['gcut']
            assert abs(a['initial_G']+a['G_added']-a['Gend']-a['gravity'])<2e-12
            assert abs(a['age']+a['Uold']+a['Gold']-a['initial_U']-a['initial_G']-a['pre_plastic']-a['relax'])<2e-12
            scale=max(1e-24,abs(a['gravity'])+a['incoming'])
            work=max(work,abs(defects).max());rel=max(rel,a['maxerr']/scale);peak=max(peak,a['peak_K'])
            calls+=a['totalits']
        assert winners and n==max(c for j,c in actual)
        def fmt(v):return '+'.join(str(int(k)+1) for k in sorted(v))
        assert fmt(initial)==sr['I'] and fmt(winners)==sr['J'] and initial.isdisjoint(winners)==sr['disjoint']
        assert sum(a['steps'] for a in d)==sr['steps']
        assert max(a['maxerr'] for a in d)==sr['maxerr']
        assert min(a['elapsed'] for a in d if a['contact'])==sr['firsttime']
        biggest=chain=correction=rawgap=0.
        for j in set(x[0] for x in expected):
            r=[a for a in d if a['strip']==j]
            for x,y in zip(r,r[1:]):
                assert abs(x['U']+x['Gend']+x['K']-x['projection']-x['post_plastic']-y['Uold']-y['Gold'])<2e-10
            left=r[0]['Uold']+r[0]['Gold']+sum(a['age']+a['G_added']+a['incoming'] for a in r)
            right=r[-1]['U']+r[-1]['Gend']+r[-1]['K']+sum(a['pre_plastic']+a['plastic']+a['damping'] for a in r)+sum(a['post_plastic'] for a in r[:-1])
            adj=sum(a['relax'] for a in r)+sum(a['projection'] for a in r[:-1])
            defect=(left-right)-adj
            assert abs(defect-sum(a['error'] for a in r))<2e-10
            denom=sum(abs(a['gravity'])+a['incoming'] for a in r)
            assert denom>0
            biggest=max(biggest,abs(defect)/denom);chain=max(chain,abs(defect))
            correction=max(correction,abs(adj));rawgap=max(rawgap,abs(left-right))
        sr.update(min_episode_cap=min(a['cap'] for a in d),samples=total,peakK=peak,flat_calls=int(calls),peak_sample_error=work,relative_episode=rel,
            chain_error=chain,relative_chain=biggest,reset_magnitude=correction,chain_raw=rawgap,
            max_projection=max(abs(a['projection']) for a in d),max_relax=max(abs(a['relax']) for a in d),
            max_settle=max(a['settle'] for a in d),maxcompat=max(a['maxcompat'] for a in d),
            min_gap=min(a['gap'] for a in d),min_step=min(a['dt_min'] for a in d),
            first_ties=len(initial),end_ties=len(winners),static_cap=int(sum(T[:,4]==5)),
            cut_material=int(sum(a['ncut'] for a in d)),cut_gap=int(sum(a['gcut'] for a in d)),
            allow_age=int(sum(a.get('age_recovery',0)!=0 for a in d)),
            age_release=int(sum(a.get('age_recovery',0)<0 for a in d)),age_recovered=int(sum(a.get('age_recovery',0)>0 for a in d)),
            age_max=max(a.get('age_unbalance',0) for a in d),
            turn_early=int(sum(bool(a['contact']) and not a['horizontal'] for a in d)),
            plastic_max=max(a['plastic_max'] for a in d),max_static_projection=max(a['eqerr'] for a in d),
            capped_grown=int(sum(T[:,1]==78)),retries=int(sum(a['repeat']-1 for a in d)))
        return sr
def readcheck(f,reset=False):
    u=CACHE/(f.stem+'.json')
    if u.exists() and not reset:
        q=json.loads(u.read_text())
        if q['sha256']==hashlib.sha256(f.read_bytes()).hexdigest():return q
    q=checkfile(f)
    u.write_text(json.dumps(q),encoding='utf8')
    return q
def audit(reset=False):
    CACHE.mkdir(exist_ok=True)
    frames=[]
    for f in sorted(ROOT.glob('*/d*/*.npz')):
        try:frames.append(readcheck(f,reset))
        except Exception as exc:print(f,flush=True);raise
    t=pd.DataFrame(frames)
    assert not t.duplicated(['series','draw','li','width','profile']).any()
    out=ROOT/'audit_current.csv'
    t.to_csv(out,index=False)
    print(t.groupby('profile')[['episodes','steps','samples','age_release','age_recovered','turn_early','retries']].sum().to_string())
    print(t[['maxerr','maxres','maxcompat','relative_episode','chain_error','relative_chain','max_settle','static_cap','age_max']].max())
    return t
if __name__=='__main__':audit('--reset' in sys.argv)

