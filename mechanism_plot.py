from displays import *
def main():
    fig,ax=frames(h=5.9,left=.11,w=.35,bot=.17,top=.93)
    fig.subplots_adjust(hspace=.45)
    methods=['neural','probeOffset','probeRidge','probeGP','probeNN']
    names1=['Peak NN','Offset','Ridge','GP','NN']
    pal=[K,G,S,BURN,C]
    data=load('tables/per_layout.csv')
    far=load('tables/governing.csv')
    for i,s in enumerate(SIZES):
        a,b=ax[i]
        panel(a,2*i,s+'   Error of peak energy ratio')
        panel(b,2*i+1,s+'   Governing response')
        vals=[np.array([float(r['rabs']) for r in data if r['method']==m and r['size']==s and r['n']=='6']) for m in methods]
        assert all(len(v)==12 for v in vals)
        art=a.boxplot(vals,patch_artist=True,showmeans=True,widths=.54,whis=(0,100),showfliers=False,meanprops=dict(marker='D',markersize=4,markerfacecolor='white',markeredgecolor=K),medianprops=dict(color=K,lw=1.3))
        for z,c in zip(art['boxes'],pal):z.set(facecolor=c,edgecolor=c,alpha=.65)
        for z in art['whiskers']+art['caps']:z.set(color=K,lw=.75)
        a.set_xticks(range(1,6),names1,rotation=20,ha='right',fontsize=7.5)
        a.set_ylabel('Absolute log error (%)');a.set_ylim(bottom=0);a.grid(axis='y',lw=.45,color=PALE)
        a.axvline(1.5,ls=':',lw=.85,color=GRAY)
        y=np.arange(5)
        labels1=['Screen']+names1[1:]
        left=np.zeros(5)
        for group0,c in enumerate([C,'#B3C8D7',BURN]):
            vals1=[sum(1 for r in far if r['size']==s and r['method']==m and 2-int(r['exact'])-int(r['paired_wall_or_exact'])==group0) for m in ['full']+methods[1:]]
            b.barh(y,vals1,left=left,height=.6,color=c)
            left+=vals1
        assert np.all(left==12)
        b.set(yticks=y,yticklabels=labels1,xlim=(0,12),xticks=[0,3,6,9,12],xlabel='Test designs')
        b.invert_yaxis()
    fig.legend(handles=[Patch(fc=c,label=l) for c,l in zip([C,'#B3C8D7',BURN],['Same probe','Opposite wall of same pair','Different probe family'])],loc='lower center',ncol=3)
    export(fig,'07_probe_resolution')
if __name__=='__main__':main()
