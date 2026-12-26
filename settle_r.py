"""Isolated high-accuracy check on the last non-contacting strip. Keep the incoming state unchanged."""
import dynamic_r as dr
from dynamic_r import *
E,Y,kw=fields_r(144,0,4,1)
e=E[:,47:48].copy();y=Y[:,47:48].copy()
def test():
    c=PROFILES['tol']
    n,_,_,_,q,u,v,_,_=growth(e,y,kw['a'],kw['c'],kw['s'],K,.005,78,c[4],c[5])
    assert n==52
    last=Wall(e[:n],y[:n],**kw),q[:n*2].copy(),(u[:n],v[:n])
    rows=[]
    def logged(*args):
        a=advance(*args)
        p=dict(zip(NAMES,a[-1]))
        rows.append(dict(requested=dt,cap=args[15],elapsed=p['elapsed'],tip=p['tip'],gap=p['gap'],kinetic=p['K'],
                         work_error=p['maxerr'],accepted=0,stable_iterations=0))
        return a
    dr.advance=logged
    try:
        for dt in [.005,.0025,.00125,.000625]:
            nxt,d,m=episode(last,e,y,kw,True,(dt,)+c[1:])
            assert nxt is not None and d['K']<=1.e-7 and d['postiter']>=1
            rows[-1].update(accepted=1,stable_iterations=d['postiter'])
    finally:dr.advance=advance
    t=pd.DataFrame(rows)
    print(t.to_string(index=False));t.to_csv(OUT/'settle_strip_r.csv',index=False)
if __name__=='__main__':test()

