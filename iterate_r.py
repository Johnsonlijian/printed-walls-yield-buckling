"""Matched growth control. Full 256 draws, two width extremes. Keep incomplete roots explicit."""
from dynamic_r import *
from plate import buck,critical
from numba import njit
from run_r import root
@njit(nogil=True,cache=True)
def replay(E,Y,a,c,s,k,ns):
    n=len(E)
    result=np.zeros((n,3,8))
    for ii in range(n):
        for j in range(48//ns):
            e=E[ii,:,ns*j:ns*(j+1)].copy();y=Y[ii,:,ns*j:ns*(j+1)].copy()
            h=hit=code=im=nit=0;res=0.
            for r in range(3):
                # With no iteration-cap stop, the same trajectory is accepted at cap 60.
                # Reuse only when this strip did not hit the old cap, irrespective of success.
                if r!=1 or code==5:
                    it=30 if r==0 else 60
                    tol=5e-10 if r==2 else 2e-9
                    h,hit,res,code,_,_,_,im,nit=growth(e,y,a,c,s,k,.005,78,it,tol)
                z=result[ii,r]
                if j==0 or h<z[0]:
                    z[0]=h;z[1]=code;z[2]=j;z[3]=1
                elif h==z[0]:z[3]+=1
                z[4]=max(z[4],res);z[5]=max(z[5],im);z[6]+=int(code==5);z[7]+=nit
    return result
def batchone(idx):
    ddir=root/'iteration';ddir.mkdir(exist_ok=True,parents=True)
    dst=ddir/('%03d.npz'%idx)
    if dst.exists():return 0
    z=SET[idx]; k=round(z.xi*10)
    eps=np.random.default_rng(2026122450+k).standard_normal((256,78,48))
    ey=np.random.default_rng(2026122490+k).standard_normal((256,78,48))
    data={}
    for li,ell in enumerate(LEVELS):
        E=mult(fields(eps,ell),z.v)
        Y=mult(fields(ey,ell),z.v)
        B=buck(E,z.xi,round(40+19*z.xi-2*z.xi**2),(5,6))
        data['b%d'%li]=B
        data['t%d'%li]=critical(B,Y,z.xi*z.c)
        for g in [1,48]:
            R=replay(E,Y,z.xi,z.c,z.m1,K,g)
            assert (R[:,0,0]<=R[:,1,0]).all()
            assert R[:,:,4].max()<2.e-9
            data[f'w{g}_{li}']=R
    with dst.with_suffix('.tmp').open('wb') as o:np.savez(o,**data)
    dst.with_suffix('.tmp').replace(dst)
    return idx
if __name__=='__main__':
    t=time.perf_counter()
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for j,f in enumerate(as_completed(pool.submit(batchone,i) for i in range(145))):
            print(j+1,f.result(),round(time.perf_counter()-t,2),flush=True)

