"""Equilibrium recovery on a course age update. Never count an iteration failure as contact.
Reduce a numerical holding force to zero, always evaluating trial states relative to
the original plastic history. If no positive-definite state is recovered, release
from the aged configuration with unchanged geometry and zero velocity.
"""
import os,numpy as np
def recover(w,x,h,iterations,tol):
    R0,K0,_,H0,d0,U0=w.state(x,h)
    err=np.max(abs(R0))
    if os.environ.get("WALL_R_AGE","recover")!='release':
        for steps in [4,16,64]:
            p=x.copy();total=0
            for j in range(1,steps+1):
                f=R0*(1-j/steps)
                ok=False
                for it in range(iterations):
                    R,K,_,H,d,U=w.state(p,h)
                    total+=1
                    e=np.max(abs(R-f))
                    if e<tol:
                        try:np.linalg.cholesky(K)
                        except np.linalg.LinAlgError:break
                        ok=True;break
                    try:v=np.linalg.solve(K,f-R)
                    except np.linalg.LinAlgError:break
                    if not np.isfinite(v).all() or np.max(abs(v))>3:break
                    p+=v
                if not ok:break
            if ok:
                return (p,H,d,U,e,total),steps,err
    return (x.copy(),H0,d0,U0,0.,0),-1,err

