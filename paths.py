"""Paired tests under a prescribed, fully specified degree of load sharing."""
from fibre import *
from discrete import continue_course
from plate import OUT,mult,fields
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
def material(i):
    if i==0:seed=888321
    else:seed=7741982+i
    rng=np.random.default_rng(seed)
    return mult(fields(rng.standard_normal((1,78,48)),1),.15)[0],mult(rng.standard_normal(1),.15)[0]
def inputs(i,size):
    field,z=material(i)
    if size<0:return np.ones((78,1))
    if size==0:return np.full((78,1),z)
    return field.reshape(78,48//size,size).mean(axis=2)
def controlling(i,width,kw,m=1):
    panels=np.repeat(inputs(i,width),m,axis=0)
    r=[]
    for j,mat in enumerate(panels.T):
        y=mat[:,None]
        growth,last=grow(y,y,kw,end=70*m)
        r.append((len(growth),j,growth,last,y))
    return min(r,key=lambda a:(a[0],a[1]))
def trace(args,window=None,lim=.005):
    width,s,m,ny,dt,lock,ten,damp,k,hard,ramp,tag=args
    kw=dict(k=k,s=s,lock=lock,ten=ten,hard=hard,ny=ny,h=.05/m,band=m)
    n,j,g,last,M=controlling(0,width,kw,m)
    a,_=follow(last,ds=.005)
    dy=[];profiles=[];arrest=0;applied=0.;imbalance=0.;max_settle=0.
    for t in range(22):
        # Resume growth after an arrested localization. Do not infer collapse from a lost static step.
        # Resolve high frequencies after the first localized crush in the one-cell strip.
        hold=125 if width==1 and t==0 else 55
        rr,tr,nxt=continue_course(last,M,M,kw,dt=dt,damp=damp,ramp=ramp,duration=ramp+hold,window=window if t==0 else None,limit=lim)
        for row in rr:
            row.update(local_time=row['step'],step=applied+row['step'],episode=t)
        applied=rr[-1]['step']
        dy.extend(rr)
        profiles.extend(tr)
        imbalance=max(imbalance,abs(rr[-1]['error'])/max(abs(rr[-1]['gravity'])+rr[-1]['incoming'],1.e-9))
        if rr[-1]['gap']<=0.:break
        w,q,H,work=nxt;ans=eq(w,q,H)
        if ans is None or rr[-1]['kinetic']>1.e-7:
            raise ValueError(('unresolved arrest',tag,t,rr[-1]['kinetic']))
        q2,H2,d,U2,_=ans
        release_work=w.height_energy(q)-w.height_energy(q2)
        rr[-1]['projection']=release_work+rr[-1]['elastic']+rr[-1]['kinetic']-U2-d
        rr[-1]['corrected_tip']=w.points(q2)[0][-1]/w.r
        max_settle=max(max_settle,abs(w.points(q2)[0][-1]-w.points(q)[0][-1])/w.r)
        last=w,q2,H2,work+d;arrest+=1
    else:raise ValueError(('no terminal motion',tag))
    dx=pd.DataFrame(g+a+dy)
    dx['case']=tag
    arc=pd.DataFrame(a);q=pd.DataFrame(dy)
    end=dy[-1]
    err=abs(end['error'])/max(abs(end['gravity'])+end['incoming'],1e-10)
    summ=dict(case=tag,width=width,s=s,refine=m,ny=ny,dt=dt,lock=lock,ten=ten,damp=damp,k=k,hard=hard,ramp=ramp,
              index=j,courses=n/m,peak=arc.lam.max(),endload=a[-1]['lam'],
              first=next((l['step'] for l in dy if l['plast']>1.e-9),np.nan),
              at_b=next((l['step'] for l in dy if abs(l['tip'])>=1),np.nan),
              horizontal=next(l['step'] for l in dy if l['horizontal']),gap=end['gap'],node=end['touch_node'],arrest=arrest,stop_n=end["n"]/m,settle=max_settle,stop=end['step'],rot=end['maxrot'],x=end['tip'],z=end['rise'],eps=q.fibre.max(),
              projection=q.projection.abs().max() if arrest else 0.,work_error=q.maxerr.max(),peak_res=q.maxres.max(),worst=imbalance,drift=err,ground=q.minimum_z.min(),res=dx.balance.max())
    print(tag,window,n,j,summ['stop_n'],round(summ['peak'],4),round(end['step'],3),'defect',imbalance,'project',summ['projection'],flush=True)
    snapshots=[]
    for r,(x,P,eps) in zip(dy,profiles):
        if tag not in ('hom','free','shared','strong'):continue
        if tag in ('free','shared') and (round(r['step']*5)%5 and r['maxrot']<.25):continue
        snapshots.extend((tag,r['step'],i+1,*P[:,i],eps[i]) for i in range(len(eps)))
    return summ,dx,snapshots
def config():
    k=pd.read_csv(OUT/'material.csv').slope.iloc[0]
    items=[]
    def add(tag,width=-1,s=1.9,m=1,ny=16,dt=.005,lock=.25,ten=.2,damp=.15,soft=k,hard=5.,ramp=40.):
        items.append((width,s,m,ny,dt,lock,ten,damp,soft,hard,ramp,tag))
    add('hom');add('strong',s=2.3);add('free',1);add('shared',48)
    add('dt2',dt=.01);add('dt4',dt=.0025);add('ny32',ny=32);add('ny64',ny=64)
    add('h2',m=2,dt=.005);add('h3',m=3,dt=.005)
    add('lock20',lock=.2);add('lock30',lock=.3)
    add('tensile',ten=.1);add('damp',damp=.30);add('slow',ramp=80.)
    add('soft2',soft=2*k);add('weaklock',hard=1.)
    return items
def run():
    with ProcessPoolExecutor(8) as pool:r=list(pool.map(trace,config()))
    pd.DataFrame([x[0] for x in r]).to_csv(OUT/'collapse.csv',index=False)
    pd.concat([x[1] for x in r]).to_csv(OUT/'paths.csv',index=False,float_format='%.15g')
    pd.DataFrame([q for x in r for q in x[2]],columns='case time node x z angle plastic'.split()).to_csv(OUT/'shapes.csv',index=False,float_format='%.9g')
if __name__=='__main__':run()
