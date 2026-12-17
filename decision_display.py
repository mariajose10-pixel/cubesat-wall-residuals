from displays import *
def plot():
    fig,ax=frames(h=6.15,left=.15,w=.18,bot=.18,top=.93)
    fig.subplots_adjust(hspace=.48)
    rows=load('tables/endpoints.csv')
    methods=[('screen',0,'Raw'),('full',0,'FULL ratio'),('ridge',0,'Ridge 0'),('gp',0,'GP 0'),('neural',0,'NN 0'),('gp',6,'GP 6'),('neural',6,'NN 6')]
    for i,s in enumerate(SIZES):
        a,b=ax[i]
        panel(a,2*i,s+'   FEM cost')
        panel(b,2*i+1,s+'   Screening decisions')
        v=[next(r for r in rows if r['size']==s and r['method']==m and int(r['n'])==n) for m,n,l in methods]
        y=np.arange(len(v))
        left=np.zeros(len(y))
        for k,c in zip(['shared_s','adapt_s','verify_s'],[S,'#B8C9D6',G]):
            vals=np.array([float(r[k])/60 for r in v])
            a.barh(y,vals,left=left,height=.65,color=c)
            left+=vals
        a.set(yticks=y,yticklabels=[q[2] for q in methods],xlabel='Estimated FEM time (min)')
        a.invert_yaxis()
        a.set_xlim(0,1.07*max(left))
        left=np.zeros(len(y))
        for key,c in zip(['correct','missed','false_accept','negative'],[C,'#D9AA57',BURN,PALE]):
            vals=np.array([int(r['accepted'])-int(r['false_accept']) if key=='correct' else 12-int(r['accepted'])-int(r['missed']) if key=='negative' else int(r[key]) for r in v])
            b.barh(y,vals,left=left,height=.65,color=c)
            left+=vals
        assert np.all(left==12)
        b.set(yticks=y,yticklabels=['']*len(y),xlabel='Test designs',xticks=[0,3,6,9,12],xlim=(0,12))
        b.invert_yaxis()
    cases=[Patch(fc=c,label=l) for c,l in zip([S,'#B8C9D6',G,C,'#D9AA57',BURN,PALE],['Shared FEM','Calibration','Verification','True accept','False reject','False accept','True reject'])]
    fig.legend(handles=cases,loc='lower center',ncol=4,columnspacing=1.2,handlelength=1.6)
    export(fig,'05_cost')
