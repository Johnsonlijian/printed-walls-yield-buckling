"""Journal panels. All data read from derived tables or the stated physical example."""
from plate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
from matplotlib.ticker import MultipleLocator
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'legend.frameon':False,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titleweight':'bold','axes.titlesize':9.5,'lines.linewidth':1.9,'axes.edgecolor':'#46515e','text.color':'#172f44','axes.labelcolor':'#172f44','xtick.color':'#364954','ytick.color':'#364954','xtick.major.size':3,'ytick.major.size':3,'svg.hashsalt':'wall'})
blue='#216095';red='#bd4822';teal='#008174';ink='#162e46';grey='#647487';gold='#db9223'
div=LinearSegmentedColormap.from_list('p',[blue,'#aacddf','#f8f7ef','#edb889',red])
figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
def df(name):return pd.read_csv(OUT/(name+'.csv'))
def label(ax,k,title):
    ax.set_title('('+k+')  '+title,loc='left',pad=8)
def save(f,k):
    for ext in ('pdf','svg','png'):
        f.savefig(figdir/('fig'+k+'.'+ext),bbox_inches='tight',pad_inches=.06,dpi=200,metadata={'Creator':'Matplotlib'})
    plt.close(f)
def mech():
    # First wall of the independent profile sample.
    M=mult(fields(np.random.default_rng(888321).normal(size=(1,78,48)),1),.15)
    xi=.1;B=buck(M,xi,42,(5,6))[0];n=int(B/.05)
    D=rigidity(M,n,xi);K=matrices(D,order=(5,6))[0]
    val,evec=np.linalg.eigh(K);V=evec[:,0].reshape(5,6)
    X=basis(48,5,False)[0];Z=basis(n,6,True)[0]
    # Exact per-cell energies of this elastic eigenmode (relative to uniform scaling).
    U=np.zeros((n,48))
    for j,fac in enumerate(((n*.05)**-3,2/(4**2*n*.05),n*.05/4**4)):
        U+=fac*np.einsum('ij,xiq,zjt,qt->zx',V,X[j],Z[2-j],V,optimize=True)*D[0]
    assert np.isclose(U.sum(),val[0])
    U/=U.sum()
    z=(np.arange(n)+.5)*.05
    r=(B-z[:,None])/(M[0,:n]*(1+.1424*(B-z[:,None])))
    i,j=np.unravel_index(r.argmax(),r.shape)
    fig,axs=plt.subplots(2,2,figsize=(7.2,4.65),layout='constrained')
    a,b,c,d=axs.ravel()
    label(a,'a','Deposit alternating courses')
    for l in range(5):
        a.fill_between([0,4],l,l+.91,color=['#deeaee','#eff4f5'][l%2])
        x0,x1=(.08,3.92) if l%2==0 else (3.92,.08)
        a.annotate('',(x1,l+.46),(x0,l+.46),arrowprops={'arrowstyle':'->','color':teal,'lw':1.5})
        if l<4:a.plot([x1,x1],[l+.46,l+1.46],lw=1,color=teal)
    a.plot([-.15,4.15],[-.07,-.07],color=ink,lw=3)
    def dim(p,q,t,xy,rot=0):
        a.annotate('',q,p,arrowprops={'arrowstyle':'<->','mutation_scale':7,'shrinkA':0,'shrinkB':0,'color':ink,'lw':.8})
        a.text(*xy,t,ha='center',va='center',size=8,rotation=rot)
    def arrow(p,q):
        a.annotate('',q,p,arrowprops={'arrowstyle':'->','color':ink,'lw':.9,'shrinkA':0,'shrinkB':0})
    dim((0,-.57),(4,-.57),'$L$',(2,-.92))
    dim((4.27,0),(4.27,4.91),'$H$',(4.56,2.4))
    dim((-.22,3.96),(-.22,4.96),'$h$',(-.51,4.49))
    arrow((-.79,.04),(-.79,2.15));arrow((-.79,.04),(-.21,.04))
    a.text(-.79,2.35,'$z$',size=8,ha='center')
    a.text(-.41,.28,'$x$',size=8,ha='center')
    a.fill_between([5.09,5.55],0,4.91,color='#e0eeee',edgecolor=teal,lw=.8)
    for y in range(1,5): a.plot([5.09,5.55],[y,y],color='white',lw=.8)
    a.plot([4.98,5.66],[-.07,-.07],color=ink,lw=3)
    dim((5.09,-.57),(5.55,-.57),'$b$',(5.32,-.92))
    a.text(5.32,5.28,'End',ha='center',size=8)
    a.text(2,5.28,'Free edges',ha='center',size=8)
    a.text(2,-1.52,'Clamped base',ha='center',size=8)
    a.set(xlim=(-1.02,5.85),ylim=(-1.93,6.06));a.axis('off')
    label(b,'b','Assign the material multiplier')
    label(c,'c','Weight stiffness by bending energy')
    label(d,'d','Locate the controlling strength cell')
    for ax,q,col,txt in [(b,M[0,:n],div,'Multiplier'),(c,U*1e3,'viridis','Energy share (‰)'),(d,r,'magma','Required strength')]:
        im=ax.imshow(q,origin='lower',extent=(0,4,0,n*.05),aspect='auto',interpolation='nearest',cmap=col)
        ax.set(xlabel='Position along wall',ylabel='Height',xticks=range(5),yticks=[0,1,2])
        cb=fig.colorbar(im,ax=ax,pad=.035,aspect=18)
        cb.set_label(txt,fontsize=8)
    d.scatter([(j+.5)/12],[z[i]],s=75,facecolor='none',edgecolor='cyan',lw=1.3,clip_on=False,zorder=5)
    save(fig,'1')
def profile():
    a=df('profile')
    b=df('support').query('width==1 and rho==1')
    xm=b['T'].median(); xt=b.tx.quantile(.95)
    f,(l,r)=plt.subplots(1,2,figsize=(7.2,2.84),layout='constrained')
    for ax in [l,r]:
        ax.axvspan(xm,xt,color='#ffe1ad',alpha=.75,zorder=-1)
        ax.set(xlim=(1.25,3),xlabel='Initial strength, $s$')
        ax.xaxis.set_major_locator(MultipleLocator(.4))
        ax.grid(axis='y',alpha=.2)
    label(l,'a','Which event occurs first?'); label(r,'b','How low is the fifth percentile?')
    l.plot(a.s,a.pr,'--',color=blue,label='Uniform');l.plot(a.s,a.pf,color=red,label='Path field')
    l.set(ylabel='Probability of yield first',ylim=(-.03,1.04));l.axhline(.5,lw=.8,ls=':',color=ink)
    l.scatter([np.interp(.5,a.pr[::-1],a.s[::-1]),xm],[.5,.5],s=22,c=[blue,red],zorder=5)
    l.legend(loc='upper right',handlelength=1.6)
    r.plot(a.s,a.hr,'--',color=blue);r.plot(a.s,a.hf,color=red)
    r.set(ylabel='First-event height, $H_{0.05}$',ylim=(.87,2.18))
    r.scatter([xt],[a.hr.max()],s=24,color=ink,zorder=6)
    for x,t,y in [(xm,'Equal odds',1.15),(xt,'Equal tails',1.39)]:
        r.annotate(t,(x,y),(x+(.08 if x==xt else -.08),y),fontsize=8,ha='left' if x==xt else 'right',va='center',arrowprops=dict(arrowstyle='-',color=ink,lw=.7))
    save(f,'2')
def maps():
    f,axes=plt.subplots(2,2,figsize=(7.2,5.15),layout='constrained')
    data=df('probability')
    s=df('sweep').query('v==.15')
    for k,ax in enumerate(axes.flat):
        c=[.1,1.424][k//2];key=['rv','field'][k%2];ell=k%2
        r=data[data.c==c].pivot(index='s',columns='xi',values=key)
        im=ax.pcolormesh(r.columns,r.index,r,cmap=div,vmin=0,vmax=1,shading='nearest',rasterized=True)
        w=s[(s.c==c)&(s.ell==ell)]
        for line,col in [('q10','--'),('q50','-'),('q90','--')]:ax.plot(w.xi,w[line],col,color=ink,lw=1.45 if line=='q50' else .8)
        label(ax,'abcd'[k],['Uniform','Path field'][ell]+',  $c='+str(c)+'$')
        ax.set(xlim=(0,1.4),ylim=(1.25,3.85) if c==.1 else (.3,3.2))
        if k%2==0:ax.set_ylabel('Initial strength, $s$')
        if k>1:ax.set_xlabel('Stiffness growth rate, $a$')
        if k==0:
            ax.text(.67,3.22,'Buckling first',color='white',weight='bold',ha='center',size=8)
            ax.text(.67,1.5,'Yield first',color='white',weight='bold',ha='center',size=8)
        if k>=2:ax.scatter([.1],[1.9],color='white',edgecolor=ink,s=23,zorder=6)
    f.colorbar(im,ax=axes,location='bottom',label='Probability of yield first',aspect=45,shrink=.82,pad=.025)
    save(f,'3')
def envelope():
    from matplotlib.lines import Line2D
    f,(l,m,r)=plt.subplots(1,3,figsize=(7.5,2.84),gridspec_kw={'width_ratios':[1.14,.89,1.11]},layout='constrained')
    t=df('length_series')
    label(l,'a','Longer correlated runs')
    cols=[blue,'#5688b1',teal,'#d89220',red]
    for (v,g),color in zip(t.groupby('v'),cols):
        u=g[['m025','m05','m1','m2','m4']].to_numpy()
        ratios=100*u/u[:,0,None]
        l.plot(np.arange(5),ratios.T,c=color,lw=.56,alpha=.32)
        l.plot(np.arange(5),np.median(ratios,axis=0),color=color,lw=1.68,label=f'{100*v:.0f}%')
    l.set(xticks=range(5),xticklabels=['0.25','0.5','1','2','4'],xlim=(-.09,4.07),
          ylim=(79.4,101),yticks=[80,85,90,95,100],xlabel=r'Path correlation length, $\ell$',
          ylabel=r'$s_{50}$ relative to $\ell=0.25$ (%)')
    l.legend(loc='lower left',fontsize=7.25,handlelength=1.1,labelspacing=.2,columnspacing=.65,handletextpad=.36,ncol=2,title='Point CV',title_fontsize=7.25,borderaxespad=.25)
    label(m,'b','Endpoint decrease')
    for (v,g),color in zip(t.groupby('v'),cols):
        for j,(key,off) in enumerate([('decline_pct',-1),('repeat_pct',1)]):
            z=100*v+off*.78
            lo,hi=g[key].min(),g[key].max()
            m.plot([z,z],[lo,hi],color=color,lw=1.6)
            m.plot([z,z],[lo,hi],ls='none',marker='o' if j==0 else 's',ms=3.7,mew=.9,mfc=color if j==0 else 'white',mec=color)
    m.set(xticks=[5,10,15,20,25],ylim=(0,22),yticks=[0,5,10,15,20],xlabel='Point CV (%)',ylabel='Decrease (%)',xlim=(2,28))
    m.legend(handles=[Line2D([],[],color=ink,marker=k,ls='',ms=4,mfc=fc,label=s) for k,fc,s in [('o',ink,'1,024'),('s','white','2,048')]],fontsize=7.4,loc='upper left',handlelength=1.1,handletextpad=.25,labelspacing=.26,borderaxespad=.28)
    label(r,'c','Beyond equal odds')
    for ct,col,mk in [(.1,teal,'o'),(1.424,red,'s')]:
        u=df('frontiers').query('c==@ct')
        r.plot(u.xi,100*(u['catch']/u.field50-1),marker=mk,color=col,ms=3,lw=1.4,label='$c='+str(ct)+'$')
    r.legend(loc='lower right',fontsize=7.3,ncol=2,handlelength=1.25,handletextpad=.4,columnspacing=.65)
    r.set(xlabel='Stiffness growth rate, $a$',ylabel=r'$100(s_{\rm eq}/s_{50}-1)$ (%)',ylim=(0,12),xlim=(-.025,1.43),
          xticks=[0,.4,.8,1.2],yticks=[0,3,6,9,12])
    for ax in [l,m,r]:
        ax.grid(axis='y',alpha=.22)
        ax.tick_params(axis='both',labelsize=7.65)
    save(f,'4')
def limits():
    f,(l,r,h)=plt.subplots(1,3,figsize=(7.5,2.93),gridspec_kw={'width_ratios':[1.14,1.07,1.01]},layout='constrained')
    label(l,'a','Sharing strength')
    t=df('support').query('rho==1').groupby('width')[['T','early']].agg(lambda x:(x>1.9).mean())
    l.plot(t.index,t['T'],'o-',ms=3.6,color=red,label='Zone mean')
    l.plot(t.index,t.early,'s--',ms=3.4,color=red,label='Mean, 5% lead')
    fix=df('support_control')
    l.plot(fix.cells,fix.matched_cv,'^-',ms=3.7,color=teal,label='CV fixed at 15%')
    l.legend(loc='lower left',handlelength=1.3,handletextpad=.42,labelspacing=.35,fontsize=7.25)
    l.set(xscale='log',xticks=t.index,xticklabels=t.index.astype(str),xlabel='Cells per zone',ylabel='Fraction of walls')
    label(r,'b','Bending before yield')
    for ff,col,name in [(True,red,'Field'),(False,blue,'Uniform')]:
        a=df('interaction').query('field==@ff and x==.1 and s==1.9 and N==512')
        r.plot(a.e*100,a['first'],'o-',color=col,ms=3.65,label=name)
        r.plot(a.e*100,a.early,'s--',color=col,ms=3.25)
    r.set(xlabel='Offset (% of thickness)',xticks=[0,1,2,3,4,5])
    r.legend(loc='lower right',handlelength=1.5,fontsize=7.55)
    label(h,'c','After local softening')
    v=df('stiffness_probe')
    for j,model,col in [(0,'U',blue),(1,'F',red)]:
        u=v[v.model==model].sort_values('s')
        pos=np.arange(len(u))+.32*(j-.5)
        h.bar(pos,u.tangent_all_pct/100,color=col,width=.27,label='Uniform' if j==0 else 'Field')
        for x,y,count in zip(pos,u.tangent_all_pct/100,u.tangent_count):
            h.text(x,y+.024,str(count),ha='center',va='bottom',fontsize=8,color=col,fontweight='bold')
    h.set(xticks=[0,1],xticklabels=[f'{x:.2f}' for x in sorted(v.s.unique())],xlabel=r'Initial strength, $s$',xlim=(-.5,1.49))
    h.legend(loc='upper right',fontsize=7.3,handlelength=1.05,labelspacing=.28)
    for ax in [l,r,h]:
        ax.grid(axis='y',alpha=.22);ax.set_ylim(-.04 if ax!=h else 0,1.08);ax.set_axisbelow(True)
        ax.set_yticks([0,.25,.5,.75,1]);ax.tick_params(axis='both',labelsize=7.6)
    save(f,'5')
if __name__=='__main__':
    mech();profile();maps();envelope();limits()
