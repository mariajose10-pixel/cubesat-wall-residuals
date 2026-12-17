from charts import *
from matplotlib.patches import Polygon
from matplotlib.ticker import PercentFormatter
from matplotlib import ticker
colors={'full':K,'neural':C,'gp':BURN,'ridge':S,'offset':G,'opening':'#874B73','degradation':'#807875','selectNN':'#546046','selectPlain':'#A66638'}
labels=dict(full='FULL ratio',neural='Residual NN',gp='Gaussian process',ridge='Ridge',offset='Offset',opening='Aperture slope',degradation='Response slope',screen='Screen',random='Random features',strict='Direct only',frozen='Frozen NN',unanchored='Free intercept NN',localNN='Local NN',localGP='Local GP',localRidge='Local ridge',selectNN='Selector with NN',selectPlain='Selector without NN',selectF='NN for frequency')
def frames(h=5.3,left=.095,bot=.17,top=.91,w=.33):
    fig,ax=plt.subplots(2,2,figsize=(7.12,h))
    fig.subplots_adjust(left=left,right=.97,bottom=bot,top=top,hspace=.59,wspace=w)
    return fig,ax
def panel(ax,i,title):
    ax.set_title('abcd'[i]+'    '+title,loc='left')
    ax.set_axisbelow(True)
def legend(fig,series,ncol=4):
    fig.legend(handles=[Line2D([],[],color=colors[m],lw=2,label=labels[m]) for m in series],
        loc='lower center',bbox_to_anchor=(.5,.008),ncol=ncol,columnspacing=1.6,handlelength=1.8)
def walls():
    fig,ax=plt.subplots(2,1,figsize=(7.12,5.65))
    fig.subplots_adjust(left=.04,right=.96,bottom=.04,top=.93,hspace=.28)
    for i,s in enumerate(SIZES):
        a=ax[i];a.axis('off');a.set_aspect('equal')
        a.set_xlim(-.62,5.62);a.set_ylim(-.05,1.94)
        for j,n in enumerate(names(s,'test')):
            rec=read(ROOT/'walls.json')[s][n]
            r=rec['YM'];x=j//2+(-.228 if j%2==0 else .228);scale=.392/r['width_mm']
            y=.42 if j%2 else 1.28
            for face in (['YM','XM'] if i else ['YM']):
                r=rec[face]
                hh=.69;ww=hh*r['width_mm']/r['length_mm'];scale=hh/r['length_mm']
                x=j//2+(-.123 if face=='YM' else .213) if i else j//2
                a.add_patch(Rectangle((x-ww/2,y-hh/2),ww,hh,fc=C if j%2==0 else S,ec='none'))
                for pocket in r['outline_mm']:
                    assert len(pocket)==1
                    pts=np.array(pocket[0])*scale+[x,y]
                    a.add_patch(Polygon(pts,closed=True,fc='white',ec='none'))
            if j%2==0:a.text(j//2,1.79,n[:2],fontsize=8.5,ha='center',weight='bold')
            a.text(j//2,y-.365,f"{100*r['spec']['cut_fraction']:.1f}%",fontsize=7,va='top',ha='center')
        panel(a,i,s+('   Repeated side wall' if not i else '   Wide and narrow side walls'))
    export(fig,'01_layouts')
def curves():
    rows=load('tables/sensitivity.csv')
    fig,ax=frames()
    methods=['full','ridge','gp','neural']
    for i,s in enumerate(SIZES):
        for j,metric in enumerate(['fabs','rabs']):
            a=ax[i,j];panel(a,2*i+j,s+'   '+['First frequency','Strain energy envelope'][j])
            for m,style in zip(methods,['--','-.',':','-']):
                v=sorted([r for r in rows if r['size']==s and r['method']==m],key=lambda r:int(r['n']))
                x=range(7)
                if m=='neural':
                    a.fill_between(x,*[[float(r[metric+v0]) for r in v] for v0 in ['_min','_max']],color=C,alpha=.15,lw=0)
                a.plot(x,[float(r[metric]) for r in v],style,color=colors[m],marker='o' if m=='neural' else None,ms=3.5,lw=1.7 if m=='neural' else 1.35)
            a.set(xticks=range(7),xlim=(-.1,6.1),ylabel='Mean absolute log error (%)')
            a.set_ylim(bottom=0);a.grid(axis='y',lw=.45,color=PALE)
            if i:a.set_xlabel('Local calibration designs')
    legend(fig,methods)
    export(fig,'02_sensitivity')
def pairedfig():
    rows=load('tables/families.csv')
    methods=['full','opening','offset','degradation','gp','ridge','random','localNN','frozen','strict']
    fig,ax=frames(h=6.9,left=.19,w=.20,bot=.105,top=.93)
    fig.subplots_adjust(hspace=.34)
    for i,s in enumerate(SIZES):
        for j,metric in enumerate(['fabs','rabs']):
            a=ax[i,j];panel(a,2*i+j,s+'   '+['First frequency','Strain energy envelope'][j])
            a.axvline(0,color=K,lw=.8,ls='--')
            for k,m in enumerate(methods):
                arr=np.array([float(r['delta']) for r in rows if r['size']==s and r['metric']==metric and r['n']=='6' and r['comparator']==m])
                assert len(arr)==6
                c=C if arr.mean()<0 else BURN
                a.plot([min(arr),max(arr)],[k,k],lw=1,color=GRAY)
                a.scatter(arr,np.repeat(k,len(arr)),c=c,s=9,alpha=.68)
                a.scatter(np.mean(arr),k,marker='D',s=28,color=c,ec='white',lw=.6,zorder=4)
            a.set_yticks(range(len(methods)),[labels[m] if not j else '' for m in methods]);a.invert_yaxis()
            a.xaxis.set_major_locator(MaxNLocator(5));a.grid(axis='y',lw=.4,color=PALE)
            if i:a.set_xlabel('NN minus control (percentage points)')
    export(fig,'03_paired')
def constraints():
    fig,ax=frames(h=5.9,left=.108,bot=.163,top=.92,w=.32)
    rows=load('tables/assemblies.csv');v=load('tables/per_layout.csv')
    for i,s in enumerate(SIZES):
        truth={r['name']:r for r in rows if r['size']==s and r['role']=='test'}
        for j,m in enumerate(['full','neural']):
            a=ax[i,j];panel(a,2*i+j,s+'   '+labels[m])
            a.set(xlim=(.85,.966),ylim=(1.05,2.25 if i else 1.6))
            a.fill_between([.90,.966],1.05,1.5,fc=PALE,lw=0)
            a.axvline(.90,color=G,ls=':',lw=1);a.axhline(1.5,color=G,ls=':',lw=1)
            for r in v:
                if r['size']!=s or r['method']!=m or r['n']!='6':continue
                z=truth[r['name']];x=float(z['frequency_ratio']);y=float(z['R'])
                u=float(r['fhat'])/float(z['f0_Hz']);w=float(r['rhat'])
                c=BURN if r['feasible']!=r['accepted'] else colors[m]
                a.plot([u,x],[w,y],color=c,lw=.8)
                a.scatter(u,w,s=18,fc='white',ec=c,zorder=3,lw=.9);a.scatter(x,y,s=18,c=c,zorder=4)
                assert a.get_xlim()[0]<min(u,x)<=max(u,x)<a.get_xlim()[1] and a.get_ylim()[0]<min(y,w)<=max(y,w)<a.get_ylim()[1],(m,r['name'],u,x,y,w)
            a.set_ylabel('Energy ratio, R')
            if i:a.set_xlabel('Frequency relative to FULL')
    fig.legend(handles=[Line2D([],[],marker='o',color=c,lw=0,markerfacecolor=f,ms=5,label=lab) for c,f,lab in [(K,'white','Prediction'),(K,K,'Mechanical'),(BURN,BURN,'Decision error')]]+[Patch(fc=PALE,label='Feasible region')],loc='lower center',ncol=4)
    export(fig,'04_decisions')
def costs():
    from decision_display import plot
    plot()
def training():
    rows=load('training.csv')
    fig,ax=frames(h=5.3,left=.11,bot=.145)
    for j,col in enumerate(['train_abs_log_f_pct','train_abs_log_R_pct']):
        a=ax[0,j];panel(a,j,['Frequency during training','Energy during training'][j])
        for (seed,),grp in group([r for r in rows if r['fit']=='source'],'seed').items():
            a.plot([int(r['iteration']) for r in grp],[float(r[col]) for r in grp],c=C,lw=1,alpha=.62)
        a.set_xscale('symlog',linthresh=5)
        a.set_xticks([0,5,10,30,80,160],['0','5','10','30','80','160'])
        a.set_xlabel('Optimizer iteration');a.set_ylabel('Training error (%)')
        a.grid(axis='y',lw=.5,color=PALE)
        b=ax[1,j];panel(b,j+2,['Held out frequency','Held out energy'][j])
        tab=load('source_lofo.csv')
        for i,m in enumerate(['full','gp','neural']):
            groups=group([r for r in tab if r['method']==m],'held_out')
            x=sorted(q[0] for q in groups)
            y=[np.mean([abs(float(r[['log_error_f_pct','log_error_R_pct'][j]])) for r in groups[fam,]]) for fam in x]
            b.bar(np.arange(9)+(i-1)*.25,y,width=.235,color=colors[m])
        b.set_xticks(range(9),x,fontsize=7);b.margins(x=.015)
        b.set_ylabel('Held out error (%)');b.grid(axis='y',lw=.45,color=PALE)
    legend(fig,['full','gp','neural'])
    export(fig,'06_source')
if __name__=='__main__':
    for f in [walls,curves,pairedfig,constraints,costs,training]:
        if len(sys.argv)==1 or f.__name__ in sys.argv:f()
