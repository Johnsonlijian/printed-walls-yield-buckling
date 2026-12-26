"""Matched completion, bending and tangent calculations on the 145 five-length series."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from plate import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,pandas as pd
from pathlib import Path
WORK=Path(os.environ.get('WALL_WORK',str(OUT.parent/'scratch_o')))
N=256;E=[.25,.5,1.,2.,4.];C=[.1,1.424];V=[.05,.10,.15,.20,.25];SEED=2026122450
def params():
    return [(k,iv,ie) for k in range(15) for iv in range(5) for ie in range(5)]
def field(job,num=N):
    k,iv,ie=job
    return mult(fields(np.random.default_rng(SEED+k).standard_normal((num,78,48)),E[ie]),V[iv])
def file(job,tag):
    return WORK/('%s_%02d_%d_%d.npz'%(tag,*job))
def references():
    return {(round(10*t.xi),round(t.v*20)-1,t.c):t.m1 for t in pd.read_csv(OUT/'length_series.csv').itertuples()}
def run(job):
    k,iv,ie=job;a=k/10
    if file(job,'plate').exists():return
    M=field(job);Z=C if k else C[:1];order=(5,6)
    B=buck(M,a,round(40+19*a-2*a*a),order)
    ref=references();S=[ref[k,iv,c] for c in Z]
    nr=len(Z);index=lambda:np.zeros((nr,N))
    values={n:index() for n in ['continuous','axial','offset','axial95','offset95','small','large','oneback','tangent','first','ratio']}
    for j,c in enumerate(Z):values['continuous'][j]=critical(B,M,c*a)
    first=values['first']
    for n in range(1,1+int(B.max()/H)):
        I=np.where(B>n*H)[0]
        if not len(I):break
        d=(n-.5-np.arange(n))*H
        D=rigidity(M[I,:n],n,a)
        K=matrices(D,L,H,order)-np.eye(30)
        np.linalg.cholesky(K)
        F=np.zeros((len(I),30,1));F[:,0,0]=2*(n*H/2)**2/np.sqrt(12)
        W=np.linalg.solve(K,F).reshape(-1,5,6)
        X=basis(48,5,False)[1][0]
        Y=basis(n,6,True)[1][2]
        bend=6*D*np.abs(Y.T@W.transpose(0,2,1)@X)/(n*H)**2
        early=n*H<=.95*B[I]
        one=n*H<=B[I]-.05
        for j,c in enumerate(Z):
            y=M[I,:n]*(1+a*c*d[:,None])
            th=(d[:,None]+.005*bend)/y
            b=th.max((1,2))
            m=(d/y.min(2)).max(1)
            for label,vec,mask in [('offset',b,None),('axial',m,None),('offset95',b,early),('axial95',m,early),('oneback',b,one),
                                    ('small',((d[:,None]+.001*bend)/y).max((1,2)),None),('large',((d[:,None]+.01*bend)/y).max((1,2)),None)]:
                ids=I if mask is None else I[mask]
                values[label][j,ids]=np.maximum(values[label][j,ids],vec if mask is None else vec[mask])
            take=(first[j,I]==0)&(b>=S[j])
            if take.any():
                ids=I[take];hit=th[take]>=S[j]
                first[j,ids]=n
                values['ratio'][j,ids]=hit.mean((1,2))
                w=matrices(D[take]*(1-.9*hit),L,H,order)
                values['tangent'][j,ids]=np.linalg.eigvalsh(w)[:,0]
    for j,c in enumerate(Z):
        P=plastic(M,S[j],c*a)
        assert np.all((P<B)==(values['continuous'][j]>S[j]))
        assert np.all((first[j]>0)==(values['offset'][j]>=S[j]))
        assert np.all((first[j]>0)&(first[j]*H<=.95*B)==(values['offset95'][j]>=S[j]))
    assert np.all(values['axial']<=values['continuous']+1.e-9)
    assert np.all(values['offset']>=values['oneback']) and np.all(values['offset']>=values['offset95'])
    np.savez(file(job,'plate'),B=B,ref=S,**values)
if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    start=time.time()
    with ProcessPoolExecutor(int(os.environ.get('PWORK','5'))) as pool:
        jobs={pool.submit(run,j):j for j in params()}
        for i,f in enumerate(as_completed(jobs)):
            f.result()
            if i<3 or i%10==9:print(i+1,jobs[f],round(time.time()-start,2),flush=True)

