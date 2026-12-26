from run_r import *
def targets():
    return [(i,0,l,g) for i in [12,57,97,0,64,134,144] for l in ([0,4,2,1,3] if i==12 else [0,4]) for g in [48,1]]
if __name__=='__main__':
    tasks=[t+(profile,) for t in targets() for profile in ('h','q','iter','tol')]
    batch(tasks,int(sys.argv[1]),'refine')

