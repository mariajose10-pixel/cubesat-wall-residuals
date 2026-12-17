"""Post hoc sensitivity of the verified mass to two dimensionless requirements."""
from charts import *
def sweep():
    rows=load('tables/per_layout.csv')
    an=load('tables/assemblies.csv')
    xx=np.linspace(.88,.92,41);yy=np.linspace(1.25,1.75,51)
    x,y=np.meshgrid(xx,yy)
    results=[];images={};cells=[]
    for s in SIZES:
        truth={r['name']:r for r in an if r['role']=='test' and r['size']==s}
        def arr(k):return np.array([float(r[k]) for r in truth.values()])
        mass=np.round(arr('mass_g'),3)
        mask=(arr('frequency_ratio')>=x[...,None])&(arr('R')<=y[...,None])
        best=np.where(mask,arr('save_g'),0).max(-1)
        for n,method in [(0,'full'),(0,'neural'),(6,'neural'),(6,'probeNN'),(6,'probeRidge'),(6,'probeGP'),(6,'probeOffset')]:
            est={r['name']:r for r in rows if r['size']==s and r['method']==method and int(r['n'])==n}
            f=np.array([float(est[k]['fhat']) for k in truth])/arr('f0_Hz')
            r=np.array([float(est[k]['rhat']) for k in truth])
            slack=np.minimum(np.log(f/x[...,None]),np.log(y[...,None]/r))
            order=np.lexsort((np.broadcast_to(list(truth),slack.shape),-slack,np.broadcast_to(mass,slack.shape),slack<0),axis=-1)
            idx=order[:,:,:2]
            legal=np.take_along_axis(slack>=0,idx,axis=-1)
            feasible=legal & np.take_along_axis(mask,idx,axis=-1)
            gained=np.where(feasible,arr('save_g')[idx],0).max(-1)
            gap=best-gained
            missed=gap>.001
            firstfails=legal[:,:,0]&~feasible[:,:,0]
            same=(~missed)&(best>0)
            third=order[:,:,2]
            extra=(legal.sum(-1)==2)&(~feasible.any(-1))&(np.take_along_axis(slack,third[...,None],axis=-1)[...,0]>=0)
            ok=extra & np.take_along_axis(mask,third[...,None],axis=-1)[...,0]
            gap3=gap-np.where(ok,arr('save_g')[third],0.)
            assert gap3.min()>-.001
            results.append(dict(size=s,n=n,method=method,cells=x.size,eligible=int((best>0).sum()),recovered=int(same.sum()),recovery_pct=100*same.sum()/(best>0).sum(),mean_gap_g=gap.mean(),first_attempts=int(legal[:,:,0].sum()),first_rejected=int(firstfails.sum()),worst_gap_g=gap.max(),third_needed=int(extra.sum()),third_success=int(ok.sum()),mean_gap3_g=gap3.mean(),worst_gap3_g=gap3.max(),recovered3=int((gap3<=.001).sum())))
            images[s,method,n]=np.select([best==0,missed&firstfails,missed,firstfails],[0,4,3,2],1)
            for a,b,c,d,e in zip(x.flat,y.flat,best.flat,gained.flat,firstfails.flat):
                cells.append(dict(size=s,n=n,method=method,minF=a,maxR=b,best_g=c,recovered_g=d,first_rejected=int(e)))
    csvout(OUT/'requirements.csv',results);csvout(OUT/'requirement_map.csv',cells)
    return images
def main():
    from matplotlib.colors import ListedColormap
    images=sweep()
    pal=['#e1e5e9','#297873','#a6cacc','#e6b871','#a24d39']
    labels=['No feasible cutout','Best mass on first check','Best mass on second check','Missed by screening','Missed after failed check']
    fig,ax=plt.subplots(2,3,figsize=(7.12,4.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.91,bottom=.25,wspace=.21,hspace=.32)
    for i,s in enumerate(SIZES):
        for j,(n,m,title) in enumerate([(0,'full','Reference'),(6,'neural','Peak NN'),(6,'probeNN','Load NN')]):
            a=ax[i,j]
            a.imshow(images[s,m,n],origin='lower',extent=[.8795,.9205,1.245,1.755],aspect='auto',vmin=0,vmax=4,interpolation='nearest',cmap=ListedColormap(pal))
            a.scatter([.9],[1.5],marker='o',s=30,c='white',edgecolor=K,lw=1.1)
            a.set_title(chr(97+3*i+j)+'   '+s+'   '+title,fontsize=9,loc='left',pad=5)
            a.set_xticks([.88,.9,.92]);a.set_yticks([1.25,1.50,1.75])
            if j==0:a.set_ylabel('Maximum R')
            if i==1:a.set_xlabel('Minimum F')
    fig.legend([Patch(facecolor=c) for c in pal],labels,loc='lower center',ncol=3,columnspacing=1.1,fontsize=7.5)
    export(fig,'08_requirements')
    fig,axes=plt.subplots(1,2,figsize=(7.12,3.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.19,right=.96,bottom=.32,top=.86,wspace=.22)
    for i,s in enumerate(SIZES):
        a=axes[i];a.set_title(chr(97+i)+'   '+s,loc='left')
        for j,r in enumerate(t for t in load('tables/matched.csv') if t['size']==s):
            y=[5,2,4,1,3,0][j];u,v=float(r['peak']),float(r['loads'])
            a.plot([u,v],[y,y],lw=2,color=GRAY,zorder=1)
            a.scatter([u],[y],s=34,color=BURN,zorder=2);a.scatter([v],[y],s=34,color=C,marker='D',zorder=2)
        a.set_yticks(range(6),[k+'    '+n for n in ['6','0'] for k in ['Random','Load','Peak']])
        a.axhline(2.5,c=GRAY,lw=.7,ls='--');a.set_ylim(-.55,5.55)
        a.set_xlim(0,4.1);a.set_xlabel('Mean absolute log error × 100')
    axes[0].set_ylabel('Feature map     n')
    fig.legend([Line2D([],[],color=c,marker=m,lw=0) for c,m in [(BURN,'o'),(C,'D')]],['Correct maximum','Correct loads, then maximize'],loc='lower center',ncol=2)
    export(fig,'09_matched')
if __name__=='__main__':main()
