"""Supplementary Fig. S7. The paired endpoint panels share each draw across correlation lengths."""
from figures import *
from matplotlib.patches import Patch
def comparison():
    a=df('contact_o');b=df('episodes_o');e=df('ends_o')
    assert len(a)==768 and len(b)==a.episodes.sum() and len(e)==768
    f,((p,q),(u,v))=plt.subplots(2,2,figsize=(7.45,5.78),layout='constrained',gridspec_kw={'height_ratios':[1.18,1]})
    f.get_layout_engine().set(wspace=.07,hspace=.12,w_pad=.045,h_pad=.04)
    def title(ax,t):
        ax.set_title(t,loc='left',color=ink,fontsize=9.5,fontweight='bold',pad=11)
        ax.set_axisbelow(True)
    title(p,'(a)  Motion on individual strips')
    ex=b[(b.draw==17)&(b.group==1)&(b.s==1.90)]
    assert len(ex)>0
    for j,flag in enumerate([False,True]):
        x=ex[ex.contact==int(flag)]
        p.scatter(x.course,x.strip+1,c=red if flag else blue,s=14 if flag else 7,marker='D' if flag else 'o',edgecolors='none',label='Contact' if flag else 'Arrest')
    p.set(xlim=[27.5,36.55],ylim=[0,49],xticks=np.arange(28,37),yticks=[1,8,16,24,32,40,48],xlabel='Course',ylabel='Strip number')
    p.grid(alpha=.16)
    p.legend(fontsize=8,loc='upper left',ncol=1,handletextpad=.25,borderpad=.18)
    title(q,'(b)  Contact on a later course')
    groups=[1,6,48,0];names=['1 cell','6 cells','48 cells','U']
    for i,s in enumerate([1.90,2.30]):
        for j,g in enumerate(groups):
            w=a[(a.group==g)&(a.s==s)]
            assert len(w)==96
            n=(w.lag>0).sum();m=w.disjoint.sum()
            y=(3-j)*2.5+(.44 if not i else -.44)
            q.barh(y,n,height=.72,color='#c8d7df')
            q.barh(y,m,height=.72,color=teal)
            lbl=f'{n}  ($s={s:.2f}$)' if j==0 else str(n)
            q.text(n+1.4,y,lbl,va='center',fontsize=7.7 if j==0 else 8,color=ink)
            if m>=4:q.text(m/2,y,str(m),ha='center',va='center',fontsize=7.5,weight='bold',color='white')
    q.set(yticks=np.array([7.5,5,2.5,0]),yticklabels=names,xlim=(0,89),ylim=(-1.15,8.97),xlabel='Walls out of 96',xticks=[0,15,30,45,60,75])
    q.grid(axis='x',alpha=.16)
    q.legend(handles=[Patch(color=teal,label='Disjoint'),Patch(color='#c8d7df',label='Shared strip')],fontsize=7.6,loc='lower right',borderaxespad=.5)
    for ax,g,t in ((u,1,'(c)  One cell, long vs short'),(v,48,'(d)  Full width, long vs short')):
        title(ax,t)
        ys=[3.45,2.54,1.02,.11]
        for j,y in enumerate(ys):
            s=[1.9,2.3][j//2]
            key=['first','contact_course'][j%2]
            ds=e[(e.group==g)&(e.s==s)].pivot(index='draw',columns='ell',values=key)
            assert ds.shape==(96,2)
            ch=ds[4]-ds[.25]
            left=0
            for n,col in zip([(ch<0).sum(),(ch==0).sum(),(ch>0).sum()],[red,'#d8e0e5',blue]):
                ax.barh(y,n,height=.77,color=col,left=left)
                if n>=4:ax.text(left+n/2,y,str(n),fontsize=8,fontweight='bold',ha='center',va='center',color=ink if col=='#d8e0e5' else 'white')
                left+=n
            assert left==96
        ax.set(xlim=(0,96),ylim=(-.55,4.1),yticks=ys,yticklabels=['1.90  Interrupt.','Contact','2.30  Interrupt.','Contact'],xticks=[0,24,48,72,96])
        ax.legend(handles=[Patch(color=col,label=t) for col,t in zip([red,'#d8e0e5',blue],['Earlier','Same','Later'])],
             loc='upper center',bbox_to_anchor=(.5,-.154),ncol=3,fontsize=8,handlelength=1.2,borderaxespad=.1,columnspacing=1.15,handletextpad=.5)
        ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
    save(f,'18')
if __name__=='__main__':comparison()

