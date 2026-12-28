"""Scoring from frozen response records. See decision.py for the blind decision interface."""
from project import *
from decision import replay,grid
from timing import charged,excluded
import itertools
output=ROOT/'tables';output.mkdir(exist_ok=True)
def load(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def tab(name):return load(output/(name+'.csv'))
def put(n,v):csvout(output/(n+'.csv'),v)
def summary(n,rows):
    measures=['avg_loss','worst_loss','recovery','checks','cpu_min','seconds_checked','used_second','rescue','extra','saved','false1','fallback']
    out=[]
    for key,g in itertools.groupby(sorted(rows,key=lambda r:(r['mount'],r['model'],r['rule'],r['grid'])),key=lambda r:(r['mount'],r['model'],r['rule'],r['grid'])):
        gg=list(g);rr=dict(zip(['mount','model','rule','grid'],key))
        for k in measures:rr[k]=float((np.max if k=='worst_loss' else np.mean)([v[k] for v in gg]))
        out.append(rr)
    put(n,out)
def score():
    checks=read(ROOT/'complete.json')
    assert checks['sha']==sha(ROOT/'cases.json') and checks['lock']==sha(ROOT/'forecast_lock.json')
    lock=read(ROOT/'forecast_lock.json')
    for f,h in lock['hashes'].items():assert sha(ROOT/f)==h,f
    u=read(ROOT/'confirm_inputs.json')
    can=read(ROOT/'cases.json')
    assert len(can)==36 and len(u['top'])==19
    audit=[];out=[];stat=[];flow=[];raw=[];comparisons=[];direct=[];witness=[]
    hist=load(ROOT/'history.csv');pred=load(ROOT/'predictions.csv');models=list(dict.fromkeys(r['method'] for r in pred))
    predidx={(r['mount'],r['method'],r['name']):r for r in pred}
    query={j:grid(j) for j in [0,1,2]}
    for m in ['top','rack']:
        ref=u[m][0]
        for t in u[m][1:]:
            n=t['name'];v=can[n+'_'+m]
            r=np.divide([v['energy'][k] for k in u['keys']],ref['native']['U'])
            rf=np.divide(t['coarse']['U'],ref['coarse']['U'])
            F=v['f'][0]/ref['native']['f'];R=r.max()
            assert abs(t['mass']-v['mass'])<1.e-9 and min(r)>0 and np.diff(v['f']).min()>0
            d=dict(mount=m,block=t['block'],name=n,opening=t['opening'],mass_g=1000*t['mass'],save_g=1000*(ref['mass']-t['mass']),F=F,R=R,
                accepted=int(F>=.9 and R<=1.5),control=int(r.argmax()+1),governor_c=int(rf.argmax()+1),switch=int(r.argmax()!=rf.argmax()),seconds=charged(v),raw_seconds=v['runtime'],suspended_s=excluded(v),screen=t['coarse']['seconds'],nodes=v['nodes'],elements=v['elements'],
                **{'f'+str(j+1):f for j,f in enumerate(v['f'])},digest=v['mesh_digest'])
            audit.append(d)
            for j in range(17):stat.append(dict(name=n,mount=m,load=u['keys'][j],probe=j+1,U_J=v['energy'][u['keys'][j]],ratio=r[j],preliminary_ratio=rf[j]))
            for p in models:
                h=predidx[m,p,n]
                px,py=float(h['Fp']),float(h['Rp'])
                yes=int(px>=.9 and py<=1.5)
                out.append(dict(**d,model=p,Fp=px,Rp=py,screen_pass=yes,unsafe=int(yes and not d['accepted']),missed=int(not yes and d['accepted']),F_error=100*abs(np.log(F/px)),R_error=100*abs(np.log(R/py))))
        for p in models:
            rr=[r for r in out if r['model']==p and r['mount']==m]
            assert len(rr)==18
            a=sum(v['screen_pass'] for v in rr);false=sum(v['unsafe'] for v in rr)
            comparisons.append(dict(mount=m,model=p,F_error=np.mean([v['F_error'] for v in rr]),R_error=np.mean([v['R_error'] for v in rr]),
                accepted=a,false_accepts=false,missed=sum(v['missed'] for v in rr),risk_pct=100*false/a if a else '',coverage_pct=100*a/18,abstain_pct=100*(18-a)/18))
        for bi in [1,2,3,0]:
            rr=sorted([r for r in audit if r['mount']==m and (bi==0 or r['block']==bi)],key=lambda r:r['name'])
            assert len(rr)==(6 if bi else 18)
            tr=np.array([[r[k] for k in ['F','R']] for r in rr])
            g=np.array([r['save_g'] for r in rr]);secs=np.array([r['seconds'] for r in rr])
            def name(idx):return rr[idx]['name'] if idx>=0 else 'FULL'
            shared=u['ref_times_s'][m]+u['ref_times_s']['screen']+sum(v['screen'] for v in rr)
            # Direct sequential search must test all lighter tiers until a feasible tier is reached.
            for j in [0,1]:
                xx=query[j];ok=(tr[None,:,0]>=xx[:,None,0])&(tr[None,:,1]<=xx[:,None,1])
                best=np.where(ok,g,0.).max(1)
                earlier=g.round(3)[None,:]>best[:,None].round(3)
                tier=g.round(3)[None,:]==best[:,None].round(3)
                nw=(ok&tier).sum(1)
                reach=np.where(earlier,1.,np.where(tier,1/(1+nw[:,None]-ok.astype(float)),0.))
                costs=reach@secs+u['ref_times_s'][m]
                direct.append(dict(mount=m,block=bi,grid=j,shared_min=shared/60,exhaustive_min=(sum(secs)+u['ref_times_s'][m])/60,exact_search_min=costs.mean()/60,
                    exact_checks=reach.sum(1).mean(),optimal_saving=best.mean()))
            for p in models:
                forecast=np.array([[float(predidx[m,p,r['name']][key]) for key in ('Fp','Rp')] for r in rr])
                err=np.array([[float(h['dF']),float(h['dR'])] for h in hist if h['mount']==m and h['method']==p])
                assert err.shape==(24,2)
                for how in (['locked','static2','adaptive'] if p in ['Load','Peak','Ridge','GP','Weighted','Vector','Wide','Offset'] else ['locked','rank'] if p=='Scale' else ['locked']):
                    for j in ([0,1,2] if p in ['Load','Ridge','Peak'] and bi>0 else [0,1]):
                        x=query[j]
                        v=replay(forecast,g,x,how,err,tr,secs)
                        assert v['checks'].max()<=2 and np.all(v['gap']>=0)
                        i=int(v['gap'].argmax());first=v['first'];second=v['second']
                        row=dict(mount=m,block=bi,model=p,rule=how,grid=j,count=len(x),avg_loss=v['gap'].mean(),worst_loss=v['gap'].max(),recovery=100*np.mean(v['gap']<=.001),
                            checks=v['checks'].mean(),cpu_min=(shared+v['seconds'].mean())/60,seconds_checked=v['seconds'].mean(),used_second=100*np.mean(second>=0),
                            rescue=100*v['rescued'].mean(),extra=100*v['extra'].mean(),saved=v['gain'].mean(),false1=100*np.mean((first>=0)&~v['win1']),fallback=100*v['failed'].mean(),
                            worst_tau=x[i,0],worst_rho=x[i,1],first=name(first[i]) if first[i]>=0 else '',second=name(second[i]) if second[i]>=0 else '',selected=name(v['selected'][i]))
                        flow.append(row)
                        if j==1 and p in ['Load','Ridge','Peak'] and bi>0:
                            for ix,(a,b) in enumerate(x):
                                raw.append([m,bi,p,how,a,b,first[ix],second[ix],v['selected'][ix],v['gap'][ix],v['checks'][ix],v['seconds'][ix]])
                        if j==1 and p=='Load' and bi>0:
                            if how=='locked':v0=v
                            if how=='static2':v1=v
                            if how=='adaptive':
                                diff=v0['gap']-v['gap'];d2=v1['gap']-v['gap']
                                for label,ix in [('best',diff.argmax()),('worst',diff.argmin()),('shift_gain',d2.argmax()),('shift_loss',d2.argmin())]:
                                    w=dict(mount=m,block=bi,scenario=label,tau=x[ix,0],rho=x[ix,1],improve_g=diff[ix],shift_g=d2[ix])
                                    for typ,rec in zip(['locked','static2','adaptive'],[v0,v1,v]):
                                        w[typ+'_first']=name(rec['first'][ix]) if rec['first'][ix]>=0 else ''
                                        w[typ+'_second']=name(rec['second'][ix]) if rec['second'][ix]>=0 else ''
                                        w[typ+'_chosen']=name(rec['selected'][ix])
                                        w[typ+'_gap']=rec['gap'][ix]
                                    witness.append(w)
    put('assemblies',audit);put('static',stat);put('methods',comparisons);put('decisions',flow);put('examples',witness);put('direct',direct)
    put('per_geometry',out)
    summary('means',[r for r in flow if r['block']])
    with (output/'visits.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('mount block model policy tau rho index1 index2 selected gap_g checks seconds'.split());w.writerows(raw)
    print('Verification records',len(stat),len(audit)*6,len(raw))
    for v in tab('means'):
        if v['model'] in ('Load','Ridge','GP','Peak') and v['grid']=='1':
            print(v['mount'],v['model'],v['rule'],*(round(float(v[t]),4) for t in ['avg_loss','recovery','checks','cpu_min']))
if __name__=='__main__':score()
