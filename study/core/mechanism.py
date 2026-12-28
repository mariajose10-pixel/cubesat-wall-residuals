"""Secondary descriptive decomposition of the primary T contrast. No model fitting."""
from audit19 import *
from decision import replay
def go():
    cand=readtab('assemblies')
    a=rows(ROOT/'predictions.csv');out=[];change=[];controls=[]
    old=rows(ROOT/'history.csv')
    for m in ['top','rack']:
        for b in [1,2,3]:
            q=sorted(sel(cand,mount=m,block=b),key=lambda r:r['name'])
            x=grid(1)
            y=np.c_[vec(q,'F'),vec(q,'R')];g=vec(q,'save_g');sec=vec(q,'seconds')
            for model in ['Load','Peak','Vector','Wide','Ridge','RidgePeak','GP','Offset']:
                v=[one(a,name=r['name'],method=model,mount=m) for r in q]
                p=np.c_[vec(v,'Fp'),vec(v,'Rp')]
                e=sel(old,mount=m,method=model);err=np.c_[vec(e,'dF'),vec(e,'dR')]
                for rule in ['locked','static2','adaptive']:
                    w=replay(p,g,x,rule,err,y,sec)
                    keep=w['best']>.001
                    controls.append(dict(mount=m,block=b,model=model,rule=rule,feasible_n=keep.sum(),best_when_feasible=int((keep&(w['gap']<.001)).sum()),avg_loss=w['gap'].mean(),worst=w['gap'].max(),checks=w['checks'].mean(),verified_mass_saved=w['gain'].mean()))
                    if model=='Load':
                        if rule=='locked':z=w
                        elif rule=='static2':s=w
                        else:
                            for cat,ii in [('empty',z['first']==-1),('first_failed',(z['first']>=0)&~z['win1']),('first_passed',z['win1'])]:
                                diff=z['gap']-w['gap']
                                out.append(dict(mount=m,block=b,initial=cat,count=ii.sum(),feasible=(ii&keep).sum(),gain_g=diff[ii].sum(),better=(diff[ii]>.001).sum(),worse=(diff[ii]<-.001).sum(),extra_checks=(w['checks'][ii]-z['checks'][ii]).sum()))
                            def name(i):return 'FULL' if i<0 else q[i]['name']
                            for ix in np.flatnonzero(np.abs(s['gap']-w['gap'])>.001):
                                change.append(dict(mount=m,block=b,tau=x[ix,0],rho=x[ix,1],first=name(w['first'][ix]),reopen=name(s['selected'][ix]),update=name(w['selected'][ix]),delta_g=w['gap'][ix]-s['gap'][ix]))
    save('mechanism',out);save('scope',controls);save('changed',change)
    for h in ['empty','first_failed','first_passed']:
        v=[r for r in out if r['initial']==h]
        print(h,*[round(float(vec(v,k).sum()),4) for k in ['count','feasible','gain_g','better','worse','extra_checks']])
    for rule in ['locked','static2','adaptive']:
        v=[r for r in controls if r['model']=='Load' and r['rule']==rule]
        print(rule,*[vec(v,k).sum() for k in ['feasible_n','best_when_feasible']])
if __name__=='__main__':go()
