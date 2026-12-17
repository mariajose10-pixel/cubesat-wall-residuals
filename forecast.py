"""Compute all subset forecasts before any native test evaluation, then lock the files."""
from models import *
import itertools
def source_diagnostics(data):
    out=[]
    for fam in sorted({r['family'] for r in data[1:]}):
        src=[r for r in data if r['family']!=fam]
        hold=[r for r in data if r['family']==fam]
        X,_,_,Y,D=tables(src)
        F=tables([data[0]]+hold)
        T=F[0]
        pred=dict(full=np.zeros_like(F[3]),neural=predict(fit(X,Y),X[:0],Y[:0],T),
             gp=gp(X,Y,T,ALPHA),ridge=(T[:,:1]*cols(T))@ridge(X[:,:1]*cols(X),Y,ALPHA),**analytical(X,Y,T))
        for k,v in pred.items():
            for r,err in zip(hold,100*(v-F[3])*SCALE):
                out.append(dict(held_out=fam,id=r['name'],method=k,log_error_f_pct=err[0],log_error_R_pct=err[1]))
    return out
def compute(data):
    check();t=time.perf_counter();log=[];out=[];weights={}
    src=train(data['3U'],log)
    fit_time=time.perf_counter()-t
    for s in SIZES:
        tab=tables(data[s])
        test=data[s][7:];cal=data[s][1:7];assert len(test)==12
        assert all('native' not in r and r['role']=='test' for r in test)
        for n in range(7):
            for ids in itertools.combinations(range(6),n):
                mask='-'.join(cal[i]['name'] for i in ids) or 'none'
                save=[];key=s+'_'+mask
                pred=predictors(src,tab,list(ids),save,log if n==6 else None,key)
                assert len(save)==len(SEEDS)
                weights[key]=save
                reconstructed=np.mean([layer(tab[0][6:],np.array(a))@np.array(b) for a,b in save],0)
                assert np.allclose(tab[2][6:]*np.exp(SCALE*reconstructed),pred['neural'],rtol=1.e-11)
                for k,V in pred.items():
                    assert V.shape==(12,2) and np.isfinite(V).all() and V.min()>0
                    for r,v in zip(test,V):
                        out.append(dict(size=s,n=n,cal=mask,method=k,name=r['name'],f_Hz=v[0],R=v[1]))
    return out,weights,log,dict(all_source_fits=fit_time,total_s=time.perf_counter()-t)
