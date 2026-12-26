"""Independent second traversal retaining every accepted growth point on every strip.
For the controlling strip also retain the entire fixed-height resistance branch.
Nodal growth and resistance points are ordered separately from time histories."""
from starts_o import *
from fibre import follow,driven
from concurrent.futures import ProcessPoolExecutor
def curve(task):
    d,g,s,k=task
    path=WORK/('branch_%d_%d_%d.npz'%(d,g,round(s*100)))
    with np.load(name(task)) as saved:
        width=saved['arr_0']
        assert np.array_equal(width,inputs(d,g))
        n=saved['arr_1']
        ic=int(np.argmin(n))
        columns=['step','n','lam','height','tip','rise','rotation','max_e','fibre','plast','area','work','elastic','balance']
        data={'columns':np.array(columns)}
        def points(a):
            arr=np.array([[row[c] for c in columns] for row in a])
            assert np.isfinite(arr).all() and arr[:,-1].max()<2.01e-9
            assert (np.diff(arr[:,-3])>=-1.e-10).all()
            return arr
        for i,z in enumerate(width.T):
            m=z[:,None]
            b,v=grow(m,m,dict(s=s,k=k),end=70)
            assert len(b)==n[i] and np.array_equal(v[1],saved['arr_2'][i,:2*n[i]])
            assert np.array_equal(np.array(v[2])[:,:,0,:],saved['arr_3'][i,:,:n[i]])
            data['growth_%d'%i]=points(b)
            if i==ic:
                target=v
                base=b[-1]
        a,_=follow(target,ds=.005);method='arc'
        if not a or a[-1]['lam']>.91*max(b['lam'] for b in a):
            a=driven(target,ds=.0005);method='strain'
        assert a and a[-1]['lam']<.90*max([1.]+[b['lam'] for b in a])
        w=points([base]+a)
        data[method+'_'+str(ic)]=w
    np.savez(path,**data)
    im=int(w[:,2].argmax())
    return d,g,s,ic,int(sum(n)),len(n),method,len(a),w[im,2],w[-1,2]/w[im,2],im,w[:,-1].max()
if __name__=='__main__':
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    tasks=[(d,g,s,k) for d in range(1,97) for g in [0,1,6,48] for s in (1.90,2.30)]
    a=[];t=time.time()
    with ProcessPoolExecutor(int(os.environ.get('CURVEWORK','5'))) as pool:
        for i,v in enumerate(pool.map(curve,tasks)):
            a.append(v)
            if (i+1)%64==0:print(i+1,time.time()-t,flush=True)
    p=pd.DataFrame(a,columns='draw group s index growth_points strips path arc_steps peak end_ratio max_index max_resistance_res'.split())
    q=p.merge(pd.read_csv(OUT/'sharing.csv'),on=['draw','group','s','index','path','arc_steps'],validate='1:1')
    assert len(q)==768 and p.strips.sum()==11136
    for key in ('peak','end_ratio'):
        assert abs(q[key+'_x']-q[key+'_y']).max()<1e-13
    assert np.array_equal(q.max_index>0,q.peak_interior)
    print(p[['growth_points','arc_steps','strips']].sum(),p.max_resistance_res.max(),p.end_ratio.max())
    p.to_csv(OUT/'curves_o.csv',index=False)

