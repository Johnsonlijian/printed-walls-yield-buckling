"""Retrospective numerical tests of the longest delay in elapsed time and in course count."""
from run_r import *
if __name__=='__main__':
    tasks=[(i,0,l,g,p) for p in ('q','h','iter','tol') for i,l,g in [(144,2,1),(47,3,48)]]
    batch(tasks,int(sys.argv[1]),'delay')
