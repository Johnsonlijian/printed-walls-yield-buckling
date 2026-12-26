"""Observed cross-setting ranges for S28.6, computed from the supplied tables."""
import csv
from pathlib import Path
from collections import defaultdict

def rows(folder, name):
    with (Path(folder)/(name+'_r.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def observed(folder):
    values=defaultdict(dict)
    inputs={}
    def add(row,mode,c):
        if c=='':return
        i,w,j=map(int,(row['series'],row['width'],row['li']))
        a=values[i,w,j]
        if mode in a and a[mode]!=int(float(c)):raise ValueError((i,w,j,mode))
        if not float(c).is_integer():raise ValueError(c)
        a[mode]=int(float(c))
    for x in rows(folder,'dynamic_grid'):
        if int(x['draw'])!=0:raise ValueError('Not matched draw zero')
        inputs[int(x['series'])]=[x[k] for k in ('a','c','V')]
        add(x,x['profile'],x['course'])
    for x in rows(folder,'strict_cases'):
        for k in '01':add(x,x['profile'+k],x['course'+k])
    for x in rows(folder,'refinement_cases'):add(x,x['profile'],x['course'])
    for x in rows(folder,'sensitive_paths'):
        for k in ('legacy','tight','h','q','tol','iter','eighth'):add(x,k,x[k+'_course'])
    if len(inputs)!=145 or sum(map(len,values.values()))!=2226:
        raise ValueError('Incomplete set of full histories')
    sign=lambda n:(n>0)-(n<0)
    for i in sorted(inputs):
        for w in [1,48]:
            a,b=values[i,w,0],values[i,w,4]
            if not all({'legacy','tight'}<=set(t) for t in (a,b)):raise ValueError((i,w))
            x,y=a.values(),b.values()
            m=b['legacy']-a['legacy']
            lo,hi=min(y)-max(x),max(y)-min(x)
            yield [i,*inputs[i],w,len(a),len(b),min(x),max(x),min(y),max(y),m,lo,hi,int(sign(m)==sign(lo)==sign(hi))]

if __name__=='__main__':
    loc=Path(__file__).resolve().parent/'results'
    data=list(observed(loc))
    with (loc/'contact_ranges.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('series a c V width n_short n_long min_short max_short min_long max_long nominal_shift min_shift max_shift consistent'.split())
        out.writerows(data)
    print('Pairs, variable contrasts, signs retained including ties:',len(data),
          sum(t[-2]!=t[-3] for t in data),sum(t[-1] for t in data))

