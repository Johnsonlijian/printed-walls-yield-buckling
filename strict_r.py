"""Joint check at both lengths for every independent-field pair, plus difficult interiors."""
from run_r import *
def tests():
    ends=[(i,0,l,g,'tight') for i in reversed(range(145)) for l in [4,0] for g in [1,48]]
    return [(47,0,3,48,'tight'),(39,0,1,1,'tight'),(46,0,3,1,'tight')]+ends
if __name__=='__main__':batch(tests(),int(sys.argv[1]) if len(sys.argv)>1 else 12,'strict')

