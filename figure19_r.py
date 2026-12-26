"""Figure S8. Read only wall-level independent-field data for the selected reversal."""
from figures import df,plt,np,pd,blue,red,teal,ink,grey,gold,save,label
from matplotlib.lines import Line2D
def draw():
    a=df('onset_series_r');t=df('example_traces_r');e=df('example_episodes_r');q=df('example_checks_r')
    e=e[e.profile=='legacy'].copy()
    t=t[t.profile=='legacy'].copy()
    q=q[q.profile=='legacy'].sort_values('ell')
    assert len(a)==145 and len(q)==2
    f,axes=plt.subplots(2,2,figsize=(7.65,5.82))
    f.subplots_adjust(left=.084,right=.975,bottom=.093,top=.94,wspace=.30,hspace=.47)
    b=axes[0,0];label(b,'a','Strength at equal odds')
    x=np.array([.25,.5,1,2,4])
    for k,v in enumerate(sorted(a.V.unique())):
        y=a[a.V==v][['m025','m05','m1','m2','m4']].to_numpy()
        d=100*(1-y/y[:,0:1])
        color=[blue,'#4282ab',teal,'#b77635',red][k]
        b.fill_between(x,d.min(axis=0),d.max(axis=0),color=color,alpha=.21,lw=0)
        b.plot(x,np.median(d,axis=0),c=color,lw=1.36,ms=3.2,marker='o')
        b.text(4.47,np.median(d[:,-1]),f'{v:.0%}',va='center',color=color,weight='bold',fontsize=8)
    b.text(.29,17.25,'Independent fields\n145 parameter series',fontsize=8,color=ink,va='top')
    b.text(4.7,20.2,'$V$',fontsize=8,va='center')
    b.set_xscale('log',base=2)
    b.set(xticks=x,xticklabels=['0.25','0.5','1','2','4'],ylim=(-.5,21),yticks=[0,5,10,15,20],xlim=(.235,6.4),ylabel='Reduction from short end (%)',xlabel=r'Correlation length, $\ell$')
    b=axes[0,1];label(b,'b','A reversal after arrest')
    b.set(xlim=(37.4,45.7),ylim=(-.7,4.45),xticks=np.arange(38,46),yticks=[0,1,2,3,4],yticklabels=['38','37','26','16','38'],xlabel='Active course',ylabel='Strip number')
    b.axhspan(-.58,.55,color='#e1eef2',alpha=.65)
    b.axhline(.55,color=grey,lw=.55)
    mapping={38:4,16:3,26:2,37:1}
    for (ell,j),r in e.groupby(['ell','strip']):
        z=mapping[int(j)] if ell==.25 else 0
        b.plot(r.course,np.full(len(r),z),color=grey,lw=.8)
        for _,u in r.iterrows():
            b.scatter(u.course,z,s=37 if u.contact else 22,marker='X' if u.contact else 'o',edgecolor='none',color=red if u.contact else teal,zorder=4)
    for u,z in zip(q.itertuples(),[4,0]):
        b.scatter(u.first,z,s=91,marker='o',lw=1.05,facecolors='none',edgecolors=ink,zorder=5)
    b.text(37.85,2.28,r'$\ell=0.25$',fontsize=8.6,color=ink)
    b.text(37.85,0,r'$\ell=4$',fontsize=8.6,va='center',color=ink)
    b.legend(handles=[Line2D([],[],ls='none',marker='o',ms=5,mfc='none',mec=ink,label='First interruption'),
        Line2D([],[],ls='none',marker='o',ms=4,color=teal,label='Arrest'),Line2D([],[],ls='none',marker='X',ms=5,color=red,label='Contact')],loc='lower left',bbox_to_anchor=(-.008,.015),ncol=3,columnspacing=.4,handletextpad=.1,fontsize=7.6,borderaxespad=0)
    b.set_ylim(-1.45,4.55)
    b.spines['left'].set_bounds(0,4)
    for j,b in enumerate(axes[1]):
        label(b,'cd'[j],['Ground clearance','Kinetic energy'][j])
        b.axvline(40,c=grey,ls='--',lw=.86)
        b.set_xlim(0,82 if j==0 else 170);b.set_xlabel('Time since course activation')
        traces=[(.25,38,38,teal,'-',r'0.25 / 38 / 38'),(.25,26,45,blue,'-',r'0.25 / 26 / 45'),(.25,37,45,gold,'-.',r'0.25 / 37 / 45'),(4,38,43,red,'--',r'4 / 38 / 43')]
        for ell,strip,c,color,style,name in traces:
            d=t[(t.ell==ell)&(t.strip==strip)&(t.course==c)]
            assert len(d)>1
            yy=d.gap if j==0 else d.K
            b.plot(d.elapsed,yy,c=color,lw=1.32,ls=style,label=name)
            if j==1 or d.contact.iloc[-1]:b.plot(d.elapsed.iloc[-1],yy.iloc[-1],marker='x' if d.contact.iloc[-1] else 'o',ms=4,c=color)
        if j==0:
            b.set(ylabel=r'Minimum edge gap / $l_*$',ylim=(-.003,.056))
            b.legend(loc='lower left',fontsize=7.1,title=r'$\ell$ / strip / course',title_fontsize=7.25,handlelength=1.9,labelspacing=.28,borderpad=.05)
        else:
            b.set_yscale('log');b.set(ylim=(2e-17,10),yticks=[1e-16,1e-12,1e-8,1e-4,1],ylabel='Dimensionless energy')
            b.axhline(1e-7,lw=.83,c=grey,ls=':')
            b.text(166,2e-7,'Arrest check',color=grey,fontsize=7.6,ha='right')
            b.text(44,4.5e-16,'End of loading ramp',fontsize=7.3,color=grey)
    save(f,'19');plt.close(f)
if __name__=='__main__':draw()

