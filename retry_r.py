"""Only retry recorded failures. Never take a missing record to mean ground contact."""
from run_r import *
def failures():
    for f in root.glob('*/d*/*.err'):
        if f.with_suffix('.npz').exists():continue
        i,d,l,g,p=f.stem.split('_')
        yield int(i),int(d),int(l),int(g),p
if __name__=='__main__':
    tasks=list(failures())
    print(tasks[:20])
    if tasks:batch(tasks,int(sys.argv[1]) if len(sys.argv)>1 else 2,'recovery')

