"""If the combined check changes the contact course, isolate the role of the step cap.
Rerunning after strict_r completes adds any as-yet untested exceptions."""
from run_r import *
def selection():
    tasks=[]
    for f in sorted(root.glob("tight/d000/*.npz"),reverse=True):
        with np.load(f) as z:r=json.loads(str(z['summary']))
        i,d,l,w=[r[k] for k in ['series','draw','li','width']]
        if l not in [0,4]:continue
        with np.load(location((i,d,l,w,'legacy'))) as z:b=json.loads(str(z['summary']))
        if r['course']==b['course']:continue
        for p in ('q','h'):
            t=i,d,l,w,p
            if not location(t).exists():tasks.append(t)
    return tasks
if __name__=='__main__':
    tasks=selection()
    print('extra',tasks,flush=True)
    if tasks:batch(tasks,int(sys.argv[1]),'split')

