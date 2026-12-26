"""Reproducible dynamic study. One atomic directory entry per path with separate error reports.
Run in a fresh WALL_R directory. Ranges of --draws and --indices are zero based, right exclusive."""
from dynamic_r import *
import argparse,zipfile
from datetime import datetime
root=Path(os.environ.get('WALL_R',str(OUT.parent.parent/'run')))
def jobid(job):
    i,d,l,w,p=job
    return f'{i:03d}_{d:03d}_{l}_{w:02d}_{p}'
def location(job):
    i,d,l,w,p=job
    return root/p/f'd{d:03d}'/(jobid(job)+'.npz')
def run(job):
    dst=location(job)
    if dst.exists():return ('existing',job,0,0)
    dst.parent.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    try:
        sr,rs,st,trace=path(job)
        dt=time.perf_counter()-t
        mat=np.array([[row[k] for k in rs[0]] for row in rs])
        assert np.isfinite(mat).all() and all(np.isfinite(z).all() for z in trace.values())
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez(f,summary=json.dumps(sr),names=np.array(list(rs[0])),episodes=mat,static=st,**trace)
        tmp.replace(dst)
        return 'ok',job,dt,sr
    except Exception:
        msg=traceback.format_exc()
        dst.with_suffix('.err').write_text(msg,encoding='utf8')
        return 'error',job,time.perf_counter()-t,msg
def tasklist(args):
    for d in range(*args.draws):
        for p in args.profiles:
            for l in args.lengths:
                for i in range(*args.indices):
                    for w in args.widths:yield i,d,l,w,p
def batch(jobs,n,log):
    start=time.perf_counter()
    root.mkdir(exist_ok=True,parents=True)
    total=len(jobs)
    with (root/(log+'.log')).open('a',encoding='utf8') as out:
        def logline(*s):print(datetime.now().isoformat(timespec='seconds'),*s,file=out,flush=True)
        logline('start',total,n,sys.executable,sys.argv,PROFILES)
        with ThreadPoolExecutor(n) as pool:
            jobs=iter(jobs)
            active={pool.submit(run,job) for _ in range(n) if (job:=next(jobs,None)) is not None}
            errs=done=skips=steps=0
            while active:
                key=next(as_completed(active))
                active.remove(key)
                tag,job,dt,s=key.result();done+=1
                if tag=='ok':
                    steps+=s['steps']
                    logline(tag,jobid(job),s['first'],s['course'],s['episodes'],s['steps'],round(dt,3),s['maxerr'])
                elif tag=='existing':skips+=1
                else:errs+=1;logline(tag,jobid(job),round(dt,3),s.splitlines()[-1])
                if done%20==0 or done==total:
                    logline('status',done,total,errs,skips,steps,round(time.perf_counter()-start,2))
                j=next(jobs,None)
                if j is not None and not (root/(log+'.pause')).is_file():active.add(pool.submit(run,j))
    print('done',done,'of',total,'failures',errs,'existing',skips,steps,round(time.perf_counter()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--profiles',nargs='+',default=['legacy'],choices=list(PROFILES))
    p.add_argument('--draws',type=int,nargs=2,default=[0,1])
    p.add_argument('--lengths',type=int,nargs='+',default=[0,4,2,1,3])
    p.add_argument('--widths',type=int,nargs='+',default=[1,48])
    p.add_argument('--indices',type=int,nargs=2,default=[0,145])
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--log',default='dynamic')
    args=p.parse_args();batch(list(tasklist(args)),args.workers,args.log)

