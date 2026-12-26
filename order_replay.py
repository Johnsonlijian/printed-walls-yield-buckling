"""Independent arithmetic and first-crossing checks. Read the generated tables. No parameter estimation."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np,pandas as pd,zipfile,io,hashlib,json,sys
from pathlib import Path
from functools import lru_cache
from numpy.polynomial.legendre import Legendre,leggauss
from scipy.special import ndtr
root=Path(__file__).resolve().parent
out=root/'results'
def data(name):
    return pd.read_csv(out/(name+'.csv'))
def write(name,x):
    pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def limits(x):return [float(np.min(x)),float(np.max(x))]
def generate(k,n,field=True):
    gen=np.random.default_rng(52610+k)
    v=np.log1p(.15**2)
    if not field:
        g=gen.normal(size=(n,1,1))
        return np.broadcast_to(np.exp(g*np.sqrt(v)-v/2),(n,78,48))
    g=gen.normal(size=(n,78*48))
    b=np.exp(-1/12)
    g[:,1:]*=np.sqrt(1-b*b)
    for j in range(1,g.shape[1]):g[:,j]+=b*g[:,j-1]
    g=g.reshape(n,78,48)
    g[:,1::2]=g[:,1::2,::-1].copy()
    return np.exp(g*np.sqrt(v)-v/2)
def check_inversion():
    t=data('thresholds');c0=data('cases')
    vals=[];z=(.5+np.arange(78))*.05
    for k in range(15):
        mm=generate(k,1024).min(axis=2)
        for c in [.1,1.424]:
            f=t[(t.k==k)&(t.c==c)].sort_values('i')
            assert len(f)==1024 and (f.i.values==np.arange(1024)).all()
            d=np.maximum(f.B.values[:,None]-z,0)
            p=c*k/10
            req=(d/(1+d*p)/mm).max(axis=1)
            row=dict(a=k/10,c=c,n=len(f),max_abs_T=float(np.max(abs(req-f['T'].values))),comparisons=0,mismatches=0,fp_diff=0.,h05_diff=0.)
            for s in [1.4,1.9,2.4,2.5,2.7,3.3]:
                den=1-mm*s*p
                P=np.min(z+np.divide(s*mm,den,where=den>0,out=np.full_like(mm,np.inf)),axis=1)
                hit=P<f.B.values
                row['comparisons']+=len(f)
                row['mismatches']+=int(np.sum(hit!=(f['T'].values>s)))
                ref=c0[(c0.xi==k/10)&(c0.c==c)&(c0.s==s)].iloc[0]
                row['fp_diff']=max(row['fp_diff'],abs(hit.mean()-ref.fp))
                row['h05_diff']=max(row['h05_diff'],abs(np.quantile(np.minimum(f.B.values,P),.05)-ref.fh05))
            vals.append(row)
    write('inversion_replay',vals)
    q=pd.DataFrame(vals)
    assert q.mismatches.sum()==0 and q.max_abs_T.max()<1e-9 and q.fp_diff.max()<1e-9 and q.h05_diff.max()<1e-9
    return dict(n=q.n.sum(),tests=q.comparisons.sum(),wrong=q.mismatches.sum(),T_err=q.max_abs_T.max(),h05_err=q.h05_diff.max())
@lru_cache(None)
def integ(n,vertical):
    # Overintegrate with an independent Gauss rule. Form the unnormalised basis and geometric mass matrix.
    x,w=leggauss(10)
    grid=(np.arange(n)[:,None]+(x+1)/2)/n
    mid=(np.arange(n)+.5)/n
    basis=[Legendre.basis(j,domain=[0.,1.])*np.sqrt(2*j+1) for j in range(6 if vertical else 5)]
    if vertical:basis=[f.integ(2,lbnd=0) for f in basis]
    A=np.asarray([[f.deriv(i)(grid) for f in basis] for i in range(3)])
    M=np.asarray([f.deriv(2 if vertical else 0)(mid) for f in basis])
    if vertical:
        W=np.einsum('inc,jnc,nc,c->ij',A[1],A[1],1-grid,w/(2*n),optimize=True)
        R=np.linalg.solve(np.linalg.cholesky(W),np.eye(6))
        M=R@M; A=np.einsum('ij,kjnm->kinm',R,A)
    X=np.einsum('kipq,kjpq,q->kpij',A,A,w/(2*n),optimize=True)
    return X,M
def stiffness(D):
    m,n,_=D.shape
    ax,_=integ(48,False);az,_=integ(n,True)
    h=.05*n
    total=np.zeros((m,25,36))
    for j,weight in enumerate([h**-3,1/(8*h),h/256]):
        total+=weight*((ax[j].reshape(48,25).T@D.transpose(0,2,1))@az[2-j].reshape(n,36))
    return total.reshape(-1,5,5,6,6).transpose(0,1,3,2,4).reshape(-1,30,30)
def replay_tangent():
    # Scan every completed layer. No call to plate.py, buck(), interaction.py, lead.py or their stored event flags.
    interaction=data('interaction');wall=data('lead_wall'); rec=[];detail=[]
    for model in ['U','F']:
        group=wall[(wall.model==model)&(wall.e==.005)].sort_values('id')
        N=512; M=generate(1,N,model=='F')
        first=np.full((2,N),np.inf); unstable=np.zeros((2,N),bool)
        B=np.full(N,np.inf); prev=np.full(N,np.inf)
        for n in range(1,79):
            ids=np.where(np.isinf(B))[0]
            if not len(ids):break
            h=n*.05;depth=(h-(np.arange(n)+.5)*.05)[:,None]
            D=(1+.1*depth)*M[ids,:n]
            K=stiffness(D);lam=np.linalg.eigvalsh(K)[:,0]
            fail=lam<=1
            if fail.any():
                rows=ids[fail];bl=np.log(prev[rows])
                B[rows]=.05*(n-1+bl/(bl-np.log(lam[fail])))
            prev[ids]=lam
            ii=ids[~fail];D=D[~fail]
            if not len(ii):continue
            # Unit curvature perturbation in the bottom-clamped beam mode
            load=np.zeros((len(ii),30,1));load[:,0,0]=h*h/(2*np.sqrt(12))
            u=np.linalg.solve(K[~fail]-np.eye(30),load).reshape(-1,5,6)
            cur=integ(n,True)[1].T@u.transpose(0,2,1)@integ(48,False)[1]
            req=(depth+.005*6*D*abs(cur)/(h*h))/(M[ii,:n]*(1+.1424*depth))
            for j,s in enumerate([1.90,2.22]):
                idx=np.isinf(first[j,ii])&(req.max(axis=(1,2))>=s)
                if not idx.any():continue
                ids1=ii[idx]
                first[j,ids1]=h
                K2=stiffness(D[idx]*np.where(req[idx]>=s,.1,1.))
                unstable[j,ids1]=np.linalg.eigvalsh(K2)[:,0]<=1
        err=max(abs(B-group.B.values))
        assert err<1e-9 and np.isfinite(B).all()
        for j,s in enumerate([1.90,2.22]):
            hit=first[j]<B;one=first[j]<=B-.05;early=first[j]<=.95*B
            assert np.array_equal(hit,group.completed.values>=s) and np.array_equal(early,group.lead05.values>=s)
            assert np.array_equal(one,group.one_course.values>=s)
            tar=interaction[(interaction.field==(model=='F'))&(interaction.x==.1)&(interaction.N==512)&(interaction.e==.005)&(interaction.s==s)&(interaction.modes==30)].iloc[0]
            assert unstable[j].sum()==tar.tangent*N
            rec.append(dict(model=model,s=s,e=.005,N=N,max_abs_B_error=err,before_B=hit.sum(),one_course=one.sum(),by_95pct=early.sum(),tangent_le_one=unstable[j].sum(),tangent_of_all_pct=100*unstable[j].mean(),tangent_of_hits_pct=100*unstable[j].sum()/hit.sum()))
            for i in range(N):detail.append(dict(model=model,s=s,id=i,B=B[i],first_below_B=first[j,i] if hit[i] else None,unstable_at_hit=int(unstable[j,i]) if hit[i] else None))
    write('tangent_replay',rec);write('tangent_wall',detail)
    return rec
if __name__=='__main__':
    print(check_inversion())
    print(replay_tangent())
