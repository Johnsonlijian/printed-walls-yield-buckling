"""Compare stopping codes of all initial strips in Supplement S28.
With no arguments, read the distributed table. Use --run to rebuild it
from a completed run_r calculation (WALL_R directory or history zip).
"""
import argparse,csv,io
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import numpy as np

folder=Path(__file__).resolve().parent/'results'
file=folder/'interruption_modes.csv'
def rebuild(src):
    archive=ZipFile(src) if src.is_file() else None
    rows=[]
    with (folder/'strict_cases_r.csv').open(encoding='utf-8-sig') as f:
        checked={(int(r['series']),int(r['li']),int(r['width'])) for r in csv.DictReader(f)}
    with (folder/'dynamic_grid_r.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            i,l,w=[int(r[k]) for k in ('series','li','width')]
            for p in (['legacy','tight'] if (i,l,w) in checked else ['legacy']):
                name=f'{p}/d000/{i:03d}_000_{l}_{w:02d}_{p}.npz'
                source=src/name if archive is None else io.BytesIO(archive.read('run/'+name))
                with np.load(source,allow_pickle=False) as data:
                    z=data['static']
                    e=data['episodes']
                    names=list(data['names'])
                N=int(z[:,1].min())
                initial=z[z[:,1]==N]
                first=int(e[:,names.index('course')].min())
                touch=int(e[e[:,names.index('contact')]==1,names.index('course')].min())
                if N+1!=first or first>touch:raise ValueError(name)
                if p=='legacy' and [first,touch]!=[int(r['first']),int(r['course'])]:raise ValueError(name)
                codes=initial[:,4].astype(int)
                if np.any((codes<1)|(codes>5)):raise ValueError(name)
                rows.append([i,l,w,p,first,touch,'+'.join(str(int(j)+1) for j in initial[:,0]),
                             '+'.join(map(str,codes)),*np.bincount(codes,minlength=6)[1:]])
    if archive is not None:archive.close()
    if len(rows)!=2033:raise ValueError('Check the input history set')
    with file.open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('series li width setting A C strips codes tangent axial_pivot rotation_pivot increment iteration'.split())
        out.writerows(rows)

def report():
    with file.open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    keys=['tangent','axial_pivot','rotation_pivot','increment','iteration']
    for width in ('1','48'):
        baseline=[r for r in rows if r['setting']=='legacy' and r['width']==width]
        for lag in [False,True]:
            group=[r for r in baseline if (r['A']!=r['C'])==lag]
            typ=Counter()
            for r in group:
                stops=[k for k in keys if int(r[k])]
                typ[stops[0] if len(stops)==1 else 'mixed']+=1
            print('cells',width,'lag',lag,len(group),dict(typ))
        caps=[r for r in baseline if int(r['iteration'])]
        print('Any cap in first set',width,len(caps))
        no_cap=set(range(145))-{int(r['series']) for r in caps if r['li'] in ('0','4')}
        lookup={(int(r['series']),int(r['li'])):r for r in baseline}
        counts=Counter(int(lookup[i,4]['C'])-int(lookup[i,0]['C']) for i in no_cap)
        print('Pairs free of iteration stops at both ends, earlier/equal/later',len(no_cap),
              sum(t for k,t in counts.items() if k<0),counts[0],sum(t for k,t in counts.items() if k>0))
        refined=[r for r in rows if r['setting']=='tight' and r['width']==width and r['li'] in ('0','4')]
        ref=lambda r:lookup[int(r['series']),int(r['li'])]
        print('Changed code lists, changed initial course or strip set, concurrent contact-course shifts',
              sum(r['codes']!=ref(r)['codes'] for r in refined),
              sum(any(r[k]!=ref(r)[k] for k in ('A','strips')) for r in refined),
              sum(r['codes']!=ref(r)['codes'] and r['C']!=ref(r)['C'] for r in refined))
        for mode in ['legacy','tight']:
            pair={(int(r['series']),int(r['li'])):r for r in rows
                  if r['width']==width and r['setting']==mode and r['li'] in ['0','4']}
            if len(pair)!=290:raise ValueError('Incomplete endpoints')
            for i in range(145):
                a,b=pair[i,0],pair[i,4]
                if (int(b['A'])-int(a['A']))*(int(b['C'])-int(a['C']))<0:
                    print(mode,'reversal',i,a['codes'],b['codes'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path)
    args=ap.parse_args()
    if args.run:rebuild(args.run)
    report()
