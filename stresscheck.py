"""Post hoc falsification checks. Distinct from prospective forecasts."""
from assessment import *
from models import tables,analytical,observed
from probes import targets
def main():
    data=read(ROOT/'features.json');labels=read(ROOT/'outcomes.json')
    scores=[];pair=[]
    for s in SIZES:
        a=data[s]; X,_,anchor,_,_=tables(a);T=X[6:]
        base=a[0]
        y=np.array([observed(dict(native=labels[s][r['name']]),base) for r in a[7:]])
        c=targets(a)[2][6:]
        limit=.9*base['native']['f']
        truth=(y[:,0]>=limit)&(y[:,1]<=1.5)
        for local in [0,6]:
            train=data['3U'] if not local else a[:7]
            x,_,_,e,_=tables(train); _,E,F=targets(train)
            env=analytical(x,e,T)
            board=dict(offset=np.tile(E.mean(0),(12,1)),opening=T[:,:1]*(x[:,:1]*E).sum(0)/(x[:,:1]**2).sum(),
                degradation=c*(F*E).sum(0)/(F*F).sum(0))
            for method,t in env.items():
                for mode in ['peak','per_load']:
                    v=anchor[6:]*np.exp(t*[.005,.02])
                    if mode=='per_load':v[:,1]=np.exp((c+.02*board[method]).max(1))
                    err=np.abs(100*np.log(v/y)).mean(0)
                    accept=(v[:,0]>=limit)&(v[:,1]<=1.5)
                    good=sorted([r for r,w in zip(a[7:],accept) if w],key=lambda r:(round(1000*r['mass'],3),-slack(*v[a[7:].index(r)],limit),r['name']))
                    won=next((r['name'] for r in good[:2] if truth[a[7:].index(r)]),'none')
                    scores.append(dict(size=s,n=local,method=method,aggregation=mode,err_f=err[0],err_R=err[1],false_accept=sum(accept&~truth),missed=sum(truth&~accept),selected=won))
        for j,u in enumerate(a[7:]):
            if j%4>1:continue
            v=a[7+j+2]
            assert u['opening']==v['opening'] and abs(u['mass']-v['mass'])<1.e-8
            pair.append(dict(size=s,left=u['name'],right=v['name'],opening=u['opening'],mass_g=1000*u['mass'],delta_f_Hz=y[j,0]-y[j+2,0],delta_R=y[j,1]-y[j+2,1],left_valid=int(truth[j]),right_valid=int(truth[j+2])))
    csvout(OUT/'posthoc_analytic.csv',scores);csvout(OUT/'equal_mass.csv',pair)
if __name__=='__main__':main()
