"""Matched frozen-source forecasts. The public function sees no V, J or W labels."""
from equity import *
from pathlib import Path
O=ROOT.parent/'A6_Adaptive';W=ROOT.parent/'Artemis_residual_FULL'
def forecast(u):
    src=u['source']
    assert len(src)==18
    sx,sy,sc=targets(src);_,_,_,yo,_=tables(src)
    peak=fit(sx,yo);load=multi_fit(sx,sy)
    rows=[];probes=[];metadata=[]
    X=np.vstack([features(t,u[s][0]) for s in ('1U','3U','6U') for t in u[s][1:]])
    L=np.array([np.log(np.divide(t['coarse']['U'],u[s][0]['coarse']['U'])) for s in ('1U','3U','6U') for t in u[s][1:]])
    empty=X[:0]
    z=predict(peak,empty,yo[:0],X)*SCALE
    dh=predict(load,empty,sy[:0],X)*.02
    peakwide=nn(sx,yo[:,1:],empty,yo[:0,1:],X,14).ravel()*.02
    U=np.c_[X[:,:2],L/.32];V=np.c_[sx[:,:2],sc/.32]
    peakvec=nn(V,yo[:,1:],U[:0],yo[:0,1:],U,5).ravel()*.02
    def simple(y):
        a=X[:,:1]*cols(X);b=sx[:,:1]*cols(sx)
        return {'Ridge':a@ridge(b,y,ALPHA),'GP':gp(sx,y,X,ALPHA)}
    pf=simple(yo);pr=simple(sy)
    for s in ('1U','3U','6U'):
        for t in u[s][1:]:
            assert 'native' not in t
            i=len(metadata)
            metadata.append(t['name'])
            fc=t['coarse']['f']/u[s][0]['coarse']['f']
            a=np.exp(L[i]);rc=a.max();fn=fc*np.exp(z[i,0])
            loads=a*np.exp(dh[i])
            p={'Scale':(fc,rc),'Peak':(fn,rc*np.exp(z[i,1])),'Load':(fn,max(loads)),'Wide':(fn,rc*np.exp(peakwide[i])),'Vector':(fn,rc*np.exp(peakvec[i]))}
            for k in pf:
                p[k]=(fc*np.exp(pf[k][i,0]*SCALE[0]),max(a*np.exp(pr[k][i]*.02)))
            ident=dict(size=s,name=t['name'],family=t['family'],group=t.get('group','common'),q=t['opening'],mass_g=t['mass']*1000)
            for k,(f,r) in p.items():
                assert 0<f<2 and 0<r<6
                rows.append(dict(**ident,method=k,Fp=f,Rp=r,screen_pass=int(f>=.9 and r<=1.5),slack=min(np.log(f/.9),np.log(1.5/r))))
            probes.append(dict(**ident,**{str(j+1):v for j,v in enumerate(loads)}))
    return rows,probes
def build():
    src=read(W/'features.json')
    base=read(O/'confirm_inputs.json')
    assert src['3U']==base['source']
    for k,v in protocol()['sources'].items():
        f={'features.json':W/k,'confirm_inputs.json':O/k}.get(k,ROOT/k)
        assert sha(f)==v
    v=dict(source=src['3U'],keys=base['keys'])
    for s in ('1U','6U'):v[s]=[x for x in src[s] if x['role']!='cal']
    t=[]
    for n in ['FULL']+names('3U','test'):
        d=ROOT/'3U/results'/n/'h12'
        info=read(d/'qa.json');r=read(d/'response.json');h=r['mounts']['top']
        assert info['sha']==sha(d/'solve.out') and info['response_hash']==sha(d/'response.json')
        assert max(h['modal_residual']+h['static_residual'])<1e-5
        c=dict(f=h['frequencies_Hz'][0],modes=h['frequencies_Hz'],U=h['energies_J'],seconds=r['wall_s'],h=r['actual_h'],dofs=r['dofs'],sha=sha(d/'response.json'))
        if n=='FULL':
            x=dict(src['3U'][0]);x['coarse']=c
            old=src['3U'][0]['coarse']
            print('Reference screen drift',c['f']/old['f']-1,max(abs(np.divide(c['U'],old['U'])-1)),flush=True)
        else:
            a=read(ROOT/'3U/records'/(n+'.json'));x=next(dict(row) for row in cfg('3U')['samples'] if row['name']==n)
            assert a['factor']==1 and x['raw']==a['raw'] and x['opening']==a['opening']
            x.update(mass=a['mass'],step=a['step'],coarse=c)
        assert info['mesh']['source']==x['step']
        t.append(x)
    v['3U']=t
    return v
def freeze():
    assert not (ROOT/'locked.json').exists()
    assert not (ROOT/'responses.json').exists()
    a=build();write(ROOT/'blind.json',a)
    t=time.perf_counter();rows,fields=forecast(a);sec=time.perf_counter()-t
    assert len(rows)==294 and len(fields)==42
    csvout(ROOT/'forecast.csv',rows);csvout(ROOT/'individual.csv',fields)
    archive=list(csv.DictReader((W/'probe_forecasts.csv').open(encoding='utf-8-sig')))
    check=[]
    for r in rows:
        if r['size']!='3U' and r['method']=='Load':
            c=next(z for z in archive if z['name']==r['name'] and z['size']==r['size'] and z['method']=='probeNN' and z['n']=='0')
            check.extend([abs(float(c['R'])-r['Rp']),abs(float(c['f_Hz'])/a[r['size']][0]['native']['f']-r['Fp'])])
    assert len(check)==48 and max(check)<1e-7,max(check)
    files='method.json models.py probes.py equity.py design_lock.json forecast21.py forecast.csv individual.csv blind.json PROTOCOL.json registration.json plan.py'.split()
    write(ROOT/'locked.json',dict(utc=utc(),forecast_s=sec,old_W_drift=max(check),digests={k:sha(ROOT/k) for k in files}))
    print('Forecasts locked',utc(),len(rows),max(check),flush=True)
if __name__=='__main__':freeze()
