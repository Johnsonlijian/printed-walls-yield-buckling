"""Recover tie membership from the active-strip records in S26.3. Output IDs start at one."""
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent/'results'
def load(key):return pd.read_csv(out/(key+'.csv'),dtype={'winners':str,'half_winners':str})
def labels(s):return '+'.join(str(int(k)+1) for k in sorted(s))
def records():
    t=load('resolution_o')
    q=load('quarter_o')
    stat=load('static_control_o')
    base=load('contact_o')
    rows=[]
    for x in t.itertuples():
        A=stat[(stat.draw==x.draw)&(stat.group==x.g)&(stat.s==x.s)]
        I=set(A[A.comp==A.comp.min()].strip.astype(int))
        b=base[(base.draw==x.draw)&(base.group==x.g)&(base.s==x.s)].iloc[0]
        assert A.comp.min()+1==b['first'] and len(I)==b.tied_at_start
        cap=[(.005,x.course,set(map(int,x.winners.split('+')))),(.0025,x.half_course,set(map(int,x.half_winners.split('+'))))]
        if (x.draw,x.g,x.s)==(q.draw.iloc[0],q.group.iloc[0],q.s.iloc[0]):
            assert q[['draw','group','s']].drop_duplicates().shape[0]==1
            cap.append((.00125,q.course.max(),set(q[q.contact==1].strip.astype(int))))
        for dt,C,J in cap:
            assert J
            if dt==.005:assert b.contact_course==C and I.isdisjoint(J)==bool(b.disjoint)
            rows.append((x.draw,x.g,x.s,dt,int(b['first']),labels(I),int(C),labels(J),
                         int(I.isdisjoint(J)),int(C>b['first']),int(base.disjoint.sum()-b.disjoint+int(I.isdisjoint(J)))))
    return pd.DataFrame(rows,columns='draw group s dt first I_one_based course J_one_based disjoint later panel_disjoint_if_only_this_case_is_replaced'.split())
if __name__=='__main__':
    t=records()
    t.to_csv(out/'contact_sets.csv',index=False)
    print(t.to_string(index=False))
