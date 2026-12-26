"""Extract the first wall at a=0.4, c=1.424, V=0.25. This is a selected mechanism example."""
from audit_r import ROOT,OUT,checkfile,MARKS
import pandas as pd,numpy as np
def extract():
    T=[];A=[];R=[]
    for level in [0,4]:
        for p in ['legacy','h','q','iter','tol']:
            f=ROOT/p/'d000'/f'044_000_{level}_01_{p}.npz'
            row=checkfile(f)
            assert row['a']==.4 and row['c']==1.424 and row['V']==.25 and row['draw']==0
            A.append(row)
            with np.load(f) as z:
                df=pd.DataFrame(z['episodes'],columns=z['names'])
                for r in df.itertuples():
                    c=int(r.course);j=int(r.strip);key=f'j{j}_n{c}'
                    v=pd.DataFrame(z[key],columns=MARKS)
                    v['series']=44;v['draw']=0;v['ell']=row['ell'];v['strip']=j+1;v['course']=c;v['contact']=r.contact;v['profile']=p
                    T.append(v)
                df['strip']+=1
                df['ell']=row['ell'];df['profile']=p
                R.append(df)
    pd.concat(T).to_csv(OUT/'example_traces_r.csv',index=False)
    pd.concat(R).to_csv(OUT/'example_episodes_r.csv',index=False)
    t=pd.DataFrame(A)
    t.to_csv(OUT/'example_checks_r.csv',index=False)
    print(t[['profile','ell','first','course','I','J','maxerr','firsttime']].to_string(index=False))
if __name__=='__main__':extract()

