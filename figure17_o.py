"""Main figure 8. Figures 11--16 on disk remain S1--S6 in the supplement."""
from figures import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
def av(n,L,v):
    r=np.arange(1,n)
    return np.sqrt((n*v*v+2*np.sum((n-r)*np.expm1(np.log1p(v*v)*np.exp(-4*r/(48*L)))))/(n*n))
def summary():
    s=df('strengths_o');d=df('capacity_o');a=df('contrast_o');b=df('common_o')
    assert len(s)==1160 and len(a)==len(b)==435 and len(d)==2175
    colors=[blue,teal,red];lengths=[.25,.5,1.,2.,4.]
    f,((p,q),(u,v))=plt.subplots(2,2,figsize=(7.45,5.65),layout='constrained')
    f.get_layout_engine().set(wspace=.08,hspace=.11,w_pad=.03,h_pad=.02)
    for ax in (p,q,u,v):ax.set_axisbelow(True)
    def title(ax,t):ax.set_title(t,fontsize=9.5,pad=10,loc='left',fontweight='bold',color=ink)
    title(p,'(a)  Median strength at yield onset')
    p.axvline(0,lw=.85,c=grey,ls=(0,(3,2)))
    for i,key in enumerate(['offset95','oneback','offset','continuous']):
        g=s[s.metric==key].sort_values(['V','a','c']);z=-g.decline_pct.to_numpy()
        # Exact x values. Deterministic vertical spreading within the four bands.
        jitter=.17*np.sin(np.arange(len(z))*2.4)
        p.scatter(z,i+jitter,s=6,c=red if i==2 else blue,alpha=.47,edgecolors='none')
        p.plot(np.median(z),i,'D',ms=4.2,c=ink,mec='white',mew=.5)
    p.set(yticks=range(4),yticklabels=['By 0.95$B$','One course early','All courses','Straight'],
          xlabel='Endpoint change (%)',ylim=(-.42,3.46))
    p.grid(axis='x',alpha=.16);p.margins(x=.055)
    title(q,'(b)  Scatter of the zone average')
    title(u,'(c)  Reaching the target course')
    example=d[(d.a==.1)&(d.c==1.424)&(d.V==.15)]
    for i,(g,col,m) in enumerate(zip([1,6,48],colors,['o','^','s'])):
        width=str(g)+' cell'+('s' if g>1 else '')
        q.plot(np.arange(5),[100*av(g,L,.15) for L in lengths],marker=m,color=col,ms=4.,lw=1.6,label=width)
        x=example[example.width==g].sort_values('ell');assert len(x)==5 and np.isfinite(x.hi).all() and (x.lo>0.).all()
        y=.5*(x.lo+x.hi).values
        u.errorbar(np.arange(5),y,yerr=(x.hi-x.lo).values/2,fmt=m+'-',color=col,ms=4.,lw=1.6,capsize=2,label=width)
        if g==1:u.text(2.15,y[2]+.035,'1 cell (local)',color=col,fontsize=7.6,fontweight='bold')
        elif g==6:u.text(2.0,y[2]+.040,'6 cells',color=col,fontsize=7.6,fontweight='bold',ha='center')
        else:u.text(2.09,1.625,'48 cells (full width)',color=col,fontsize=7.6,fontweight='bold')
    u.set_ylabel('Strength for 50% completion')
    u.set_ylim(1.54,2.38)
    q.set_ylabel('CV of the zone mean (%)')
    q.set_ylim(0,17);q.set_yticks(np.arange(0,17,4))
    for ax in [q,u]:
        ax.set(xticks=range(5),xticklabels=['0.25','0.5','1','2','4'],xlabel=r'Correlation length, $\ell$',xlim=(-.2,4.2))
        ax.grid(axis='y',alpha=.19)
    q.legend(ncol=3,fontsize=7.5,borderaxespad=0.,loc='lower center',columnspacing=.9,handletextpad=.4,handlelength=1.5)
    title(v,'(d)  Directions in 145 series')
    from matplotlib.patches import Rectangle
    from matplotlib.colors import to_rgb
    rows=[]
    for g in (1,6,48):
        for own,table in ((True,a),(False,b)):
            x=table[table.width==g]
            incomplete=(~np.isfinite(x.hi_short)|~np.isfinite(x.hi_long)) if own else ((x.Sunreached>0)|(x.Lunreached>0))
            rows.append((f'{g} '+('own' if own else 'fixed'),int(incomplete.sum()),x.dn.sum(),x.up.sum(),x.cidn.sum(),x.ciup.sum()))
    z=df('asynchronous_p')
    pairs=df('pairs_p')
    for g in (1,48):
        x=z[(z.panel=='grid145_gamma0_endpoints')&(z.width==g)]
        block=x.pivot(index=['a','c','V'],columns='ell',values=['lo','hi'])
        dn=(block['hi'][4.]<=block['lo'][.25]).sum()
        up=(block['lo'][4.]>=block['hi'][.25]).sum()
        incomplete=(~np.isfinite(block['hi'])).any(axis=1).sum()
        w=pairs[(pairs.panel=='grid145_gamma0_endpoints')&(pairs.width==g)]
        assert len(block)==len(w)==145
        rows.append((f'{g} indep.',int(incomplete),dn,up,w.fixed_down.sum(),w.fixed_up.sum()))
    x=pairs[pairs.panel=='mean_control']
    assert len(x)==145
    means=df('bounds_p')
    means=means[means.panel=='mean_control'].pivot(index=['a','c','V'],columns='ell',values='hi_ratio')
    assert len(means)==145
    opened=(~np.isfinite(means)).any(axis=1).sum()
    rows.append(('48 means',opened,x.down.sum(),x.up.sum(),x.fixed_down.sum(),x.fixed_up.sum()))
    v.set_axis_off()
    v.set(xlim=(0,10.1),ylim=(-.62,10.45))
    def labelat(x,y,text,color=ink,weight='normal',ha='center',fs=8):
        v.text(x,y,str(text),ha=ha,va='center',fontsize=fs,color=color,fontweight=weight)
    cols=[3.72,4.78,5.84,7.19,8.25,9.31]
    for mid,header in [(cols[1],'Sample'),(cols[4],'Fixed grid')]:
        labelat(mid,10.05,header,weight='bold',fs=8.15)
        v.plot([mid-1.54,mid+1.54],[9.58]*2,c=grey,lw=.55)
    labelat(.05,9.12,'Cells',weight='bold',ha='left')
    labelat(2.54,9.12,'Open',color='#775120',weight='bold',fs=7.6)
    for j,x0 in enumerate(cols):
        labelat(x0,9.12,['Low','Unr.','High'][j%3],color=[blue,grey,red][j%3],weight='bold',fs=7.5)
    for j,(label,opened,l1,h1,l2,h2) in enumerate(rows):
        y0=8.06-j-(.24 if j>=6 else 0.)
        labelat(.05,y0,label,ha='left',fs=7.65)
        labelat(2.54,y0,opened,color='#775120' if opened else grey,weight='bold' if opened else 'normal',fs=7.6)
        for m,(x0,num) in enumerate(zip(cols,[l1,145-l1-h1,h1,l2,145-l2-h2,h2])):
            assert 0<=num<=145
            tint=np.array(to_rgb([blue,'#627689',red][m%3]))
            opacity=(.035+.82*num/145) if num<92 else (.77+.23*(num-92)/53)
            rgb=(1-opacity)+opacity*tint
            v.add_patch(Rectangle((x0-.513,y0-.46),1.027,.92,facecolor=rgb,edgecolor='none'))
            labelat(x0,y0,int(num),color='white' if opacity>.77 else (ink if num else grey),weight='bold' if num>=35 else 'normal',fs=7.8)
    v.plot([.01,9.85],[2.44]*2,c=grey,lw=.54)
    save(f,'17')
if __name__=='__main__':summary()
