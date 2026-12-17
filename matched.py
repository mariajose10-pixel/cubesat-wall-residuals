"""Post hoc test. Keep each feature map and its regularization identical for both targets."""
from probes import *
def main():
    data=read(ROOT/'features.json')
    def build(rows):
        x,y,c=targets(rows)
        return x,np.column_stack((tables(rows)[3][:,1],y)),c
    sx,sy,_=build(data['3U'])
    source=train(data['3U'],[])
    maps={'peak':source['base'],'load':multi_fit(sx,sy[:,1:]),'random':source['random']}
    forecasts=[]
    for tag,net in maps.items():
        heads=[(a,ridge(layer(sx,a),sy,ALPHA)) for a,_ in net]
        for s in SIZES:
            x,y,c=build(data[s])
            for n in [0,6]:
                z=.02*predict(heads,x[:n],y[:n],x[6:])
                a=c[6:].max(1)+z[:,0]
                b=(c[6:]+z[:,1:]).max(1)
                for j,r in enumerate(data[s][7:]):
                    forecasts.append((s,n,tag,r['name'],a[j],b[j]))
    obs=read(ROOT/'outcomes.json')
    rows=[];out=[]
    for s,n,tag,name,a,b in forecasts:
        target=np.log(max(np.divide(obs[s][name]['U'],data[s][0]['native']['U'])))
        rows.append(dict(size=s,n=n,representation=tag,name=name,peak=100*abs(a-target),loads=100*abs(b-target)))
    for tag in maps:
        for s in SIZES:
            for n in [0,6]:
                gr=[r for r in rows if (r['size'],r['n'],r['representation'])==(s,n,tag)]
                a,b=np.array([[r['peak'],r['loads']] for r in gr]).T
                assert len(gr)==12 and all(gr[j]['name'][:2]==gr[j+1]['name'][:2] for j in range(0,12,2))
                wins=sum((a-b).reshape(6,2).mean(1)>0)
                out.append(dict(size=s,n=n,representation=tag,peak=a.mean(),loads=b.mean(),reduction=100*(1-b.mean()/a.mean()),wins=int(wins)))
    outdir=ROOT/'tables';outdir.mkdir(exist_ok=True)
    csvout(outdir/'matched.csv',out);csvout(outdir/'matched_details.csv',rows)
if __name__=='__main__':main()
