"""Exploratory extension prompted by six calibration switches on 1U. No W responses."""
from models import *
def targets(rows):
    X,raw,A,Y,D=tables(rows)
    c=np.log([np.divide(r['coarse']['U'],rows[0]['coarse']['U']) for r in rows[1:]])
    m=np.log([np.divide(r['native']['U'],rows[0]['native']['U']) for r in rows[1:] if r['role']!='test'])
    return X,(m-c[:len(m)])/.02,c
def multi_fit(X,Y):
    assert Y.shape==(17,17)
    nets=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        init=pack(rng.normal(0,.35,(7,HIDDEN)),rng.normal(0,.18,(HIDDEN+1,17)))
        def unpack17(w):return w[:7*HIDDEN].reshape(7,HIDDEN),w[7*HIDDEN:].reshape(HIDDEN+1,17)
        def obj(w):
            A,B=unpack17(w);Z=layer(X,A);E=Z@B-Y
            g=cols(X).T@((X[:,:1]*E@B[:-1].T)*(1-np.tanh(cols(X)@A)**2))
            return .5*((E*E).sum()+ALPHA*(w@w)),pack(g,Z.T@E)+ALPHA*w
        v=rng.normal(size=len(init))*1e-6
        assert abs((obj(init+v)[0]-obj(init-v)[0])/2-v@obj(init)[1])<1.e-8
        opt=minimize(obj,init,method='L-BFGS-B',jac=True,options={'maxiter':750,'gtol':1.e-8,'ftol':1e-13,'maxls':50})
        assert opt.success,opt.message
        nets.append(unpack17(opt.x))
    return nets
def compute(data):
    sx,sy,_=targets(data['3U']);models=multi_fit(sx,sy)
    sn=train(data['3U'],[]);out=[];records=[]
    for s in SIZES:
        X,Y,c=targets(data[s]);T=X[6:];xx,raw,base,y,d=tables(data[s])
        for n in [0,6]:
            ids=list(range(n))
            f=base[6:,0]*np.exp(SCALE[0]*predict(sn['base'],X[ids],y[ids],T)[:,0])
            prior=lambda z:gp(sx,sy,z,ALPHA)
            phi=lambda v:v[:,:1]*cols(v)
            b=ridge(phi(sx),sy,ALPHA)
            pred=dict(probeNN=predict(models,X[ids],Y[ids],T),
                probeGP=prior(T)+gp(X[ids],Y[ids]-prior(X[ids]),T),
                probeRidge=phi(T)@(b+ridge(phi(X[ids]),Y[ids]-phi(X[ids])@b)))
            if n:pred.update(probeOffset=np.tile(Y[ids].mean(0),(len(T),1)))
            for m,p in pred.items():
                V=np.exp(c[6:]+.02*p)
                for j,row in enumerate(data[s][7:]):
                    out.append(dict(size=s,n=n,cal='-'.join(r['name'] for r in data[s][1:7]) if n else 'none',method=m,name=row['name'],f_Hz=f[j],R=max(V[j])))
                    records.append(dict(size=s,n=n,method=m,name=row['name'],argmax=int(1+V[j].argmax()),**{'R'+str(i+1):r for i,r in enumerate(V[j])}))
    return out,records
def main():
    path=ROOT/'probe_plan.json'
    if '--design' in sys.argv:
        assert not path.exists() and not list(ROOT.glob('*/Mechanical/W*'))
        write(path,dict(utc=utc(),sha=sha(ROOT/'probes.py'),trigger='Examined first six 1U calibration data. All six exhibit different governing static probes. Secondary analysis before W labels.',
            method='Compare 17 joint static outputs followed by max against direct envelope correction with the same scalar NN frequency. Same six inputs, 4 hidden units, 17 outputs, scale 0.02. Compare componentwise GP, ridge and local intercept. n=0 and 6.'))
        return
    if '--wait' in sys.argv:
        for i in range(4800):
            if (ROOT/'features.json').exists():break
            time.sleep(2)
    assert sha(ROOT/'probes.py')==read(path)['sha']
    data=read(ROOT/'features.json')
    rows,records=compute(data)
    if '--verify' in sys.argv:
        with open(ROOT/'probe_forecasts.csv',encoding='utf-8-sig') as f:
            for a,b in zip(csv.DictReader(f),rows,strict=True):
                assert max(abs(float(a[k])/b[k]-1) for k in ('f_Hz','R'))<1.e-6
        return
    assert not (ROOT/'probe_lock.json').exists() and not list(ROOT.glob('*/Mechanical/W*/verified.json'))
    csvout(ROOT/'probe_forecasts.csv',rows);csvout(ROOT/'probe_fields.csv',records)
    write(ROOT/'probe_lock.json',dict(utc=utc(),hashes={k:sha(ROOT/k) for k in ['probe_forecasts.csv','probe_fields.csv','probe_plan.json','probes.py','features.json']}))
    print(utc(),len(rows))
if __name__=='__main__':main()
