"""Post hoc stress test of reversals observed in the first contact block. Never pool this with independent draws."""
from run_r import *
def follow():
    return [(i,0,l,1,p) for i in (44,36,39,72,14) for l in (0,4) for p in ('h','q','iter','tol')]
if __name__=='__main__':batch(follow(),int(sys.argv[1]),'adverse')

