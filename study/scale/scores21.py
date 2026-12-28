"""Independent of raw solver directories. A replay uses only blind features, archived predictions and checked outputs."""
from project import *
from decision import grid,replay
from continuous21 import partition
from forecast21 import forecast
OUT=ROOT/'tables';OUT.mkdir(exist_ok=True)
def csvin(f):return list(csv.DictReader((ROOT/f).open(encoding='utf-8-sig')))
def margin(f,r):return min(np.log(f/.9),np.log(1.5/r))
def choose(d,names,kind=''):
    return sorted([n for n in names if d[n]['pass'+kind]],key=lambda n:(round(d[n]['mass_g'],3),-d[n]['slack'+kind],n))
def calc():
    b=read(ROOT/'blind.json');obs=read(ROOT/'observed.json');keys=b['keys']
    lock=read(ROOT/'locked.json')
    for f in ['blind.json','forecast.csv','individual.csv','models.py','probes.py','equity.py','forecast21.py']:
        assert sha(ROOT/f)==lock['digests'][f],f
    scores=csvin('forecast.csv');loads=csvin('individual.csv')
    a,c=forecast(b)
    for rows,log,vars in [(a,scores,['Fp','Rp']),(c,loads,[str(k+1) for k in range(17)])]:
        assert len(rows)==len(log)
        for x,y in zip(rows,log):
            assert x['size']==y['size'] and x['name']==y['name'] and x.get('method')==y.get('method')
            assert max(abs(float(y[k])-x[k]) for k in vars)<1.e-7
    train=sum(x['coarse']['seconds']+x['native']['seconds'] for x in b['source'])/60
    models=[];stat=[];modes=[];summary=[];details=[];dec=[];exclude=[];refs={};comp=[]
    for key,v in obs.items():
        s,n=key.split('_');size=v['info']['size']
        a=obs[s+'_FULL']
        probes=v['cases'];assert len(probes)==17 and [t['probe'] for t in probes]==keys
        x=next(z for z in b[size] if z['name']==n)
        ref=b[size][0]
        ratios=np.array([r['U_J']/p['U_J'] for r,p in zip(probes,a['cases'])])
        f=v['modes'][0]['Hz']/a['modes'][0]['Hz'];r=max(ratios)
        rc=np.divide(x['coarse']['U'],ref['coarse']['U']);fc=x['coarse']['f']/ref['coarse']['f']
        g=int(ratios.argmax());gc=int(rc.argmax());marg=margin(f,r)
        assert abs(v['info']['mass_g']-x['mass']*1e3)<1.e-4
        base=dict(**v['info'],family=x['family'],q=x['opening'],group='refined' if s=='fine' else ('reference' if n=='FULL' else x.get('group','common')))
        gene=dict(saving_g=a['info']['mass_g']-base['mass_g'],saving_pct=100*(1-base['mass_g']/a['info']['mass_g']),fc_Hz=x['coarse']['f'],f1_Hz=v['modes'][0]['Hz'],F=f,R=r,governing_step=g+1,governing=keys[g],Fc=fc,Rc=max(rc),screen_step=gc+1,slack=marg,active='frequency' if np.log(f/.9)<np.log(1.5/r) else 'energy',feasible=int(marg>=0),u13_um=probes[12]['umax_um'],VM13_kPa=probes[12]['VM_avg_max_kPa'],screen_s=x['coarse']['seconds'],screen_dofs=x['coarse']['dofs'])
        models.append(dict(**base,**gene))
        for t in v['modes']:modes.append(dict(**t,ratio=t['Hz']/a['modes'][t['mode']-1]['Hz']))
        for j,t in enumerate(probes):
            y=next((i for i in loads if i['name']==n and i['size']==size),None)
            stat.append(dict(**t,r=ratios[j],rc=rc[j],r_load=float(y[str(j+1)]) if y else 1.))
        if n=='FULL':refs[s]=models[-1]
    maps={};areas=[]
    for s,group in [('1U','common'),('3U','common'),('6U','common'),('3U','extension'),('3U','combined')]:
        full=refs[s];tag=dict(size=s,library=group)
        d={x['name']:dict(x,**{'pass':x['feasible']}) for x in models if x['size']==s and x['group'] in (['common','extension'] if group=='combined' else [group])}
        names=sorted(d);N=len(d)
        assert N==dict(common=12,extension=6,combined=18)[group]
        if group=='common':maps[s]=sorted(x['q'] for x in d.values())
        good=choose(d,names)
        best=d[good[0]] if good else full
        win=best['name']
        screens=sum(e['screen_s'] for e in d.values())+full['screen_s']
        fixed=(screens+full['seconds'])/60
        exhaustive=(sum(e['seconds'] for e in d.values())+full['seconds'])/60
        y=np.array([[d[n]['F'],d[n]['R']] for n in names])
        gains=np.array([d[n]['saving_g'] for n in names])
        seconds=np.array([d[n]['seconds'] for n in names])
        comp.append(dict(**tag,n=N,feasible=len(good),winner=win,g=best['saving_g'],pct=best['saving_pct'],F=best['F'],R=best['R'],f1=best['f1_Hz'],control=best['governing'],ref_um=full['u13_um'],u_um=best['u13_um'],switches=sum(d[n]['governing_step']!=d[n]['screen_step'] for n in names),median_nodes=np.median([d[n]['nodes'] for n in names]),median_detail_min=np.median(seconds)/60,median_prelim_s=np.median([d[n]['screen_s'] for n in names]),screen_min=screens/60,FULL_min=full['seconds']/60,enumerate_min=exhaustive,source_min=train))
        # Direct search until the first detailed pass, over uniform permutations within every mass tier.
        # A failed item before any success in its tier has probability 1/(1+k) with k successes.
        dt=full['seconds'];dc=0.
        for weight in sorted(set(round(e['mass_g'],3) for e in d.values())):
            tier=[e for e in d.values() if round(e['mass_g'],3)==weight]
            goodsec=[e['seconds'] for e in tier if e['feasible']]
            badsec=[e['seconds'] for e in tier if not e['feasible']]
            dt+=sum(badsec)/(1+len(goodsec));dc+=len(badsec)/(1+len(goodsec))
            if goodsec:
                dt+=np.mean(goodsec);dc+=1
                break
        comp[-1].update(direct_min=dt/60,direct_checks=dc)
        for method in ['Scale','Peak','Load','Wide','Vector','Ridge','GP']:
            z={r['name']:r for r in scores if r['method']==method and r['size']==s and r['name'] in names}
            assert len(z)==N
            p=np.array([[float(z[n]['Fp']),float(z[n]['Rp'])] for n in names])
            error=100*np.log(p/y);e=np.abs(error)
            pos=(p[:,0]>=.90)&(p[:,1]<=1.5);ok=(y[:,0]>=.90)&(y[:,1]<=1.5)
            false=int(sum(pos&~ok));miss=int(sum(ok&~pos))
            for i,n in enumerate(names):
                if group!='combined':
                    details.append(dict(**tag,name=n,family=d[n]['family'],q=d[n]['q'],method=method,Fp=p[i,0],F=y[i,0],Rp=p[i,1],R=y[i,1],signedF=error[i,0],signedR=error[i,1],absF=e[i,0],absR=e[i,1],admit=int(pos[i]),feasible=int(ok[i]),saving_g=gains[i]))
                d[n].update(passP=pos[i],slackP=margin(*p[i]))
            rank=choose(d,names,'P')
            k=[]
            selected='FULL'
            for n in rank[:2]:
                k.append(n)
                if d[n]['feasible']:selected=n;break
            sel=d[selected] if k and selected!='FULL' else full
            cost=fixed+sum(d[n]['seconds'] for n in k)/60
            job=dict(**tag,method=method)
            pts,weights=partition(p,y,gains)
            cont=replay(p,gains,pts,'locked',None,y,seconds)
            areas.append(dict(**job,cells=len(pts),gap_g=weights@cont['gap'],gap_pct_full=100*(weights@cont['gap'])/full['mass_g'],optimum_area_pct=100*(weights@(cont['gap']==0)),checks=weights@cont['checks'],cost_min=fixed+(weights@cont['seconds'])/60))
            for div in [0,1,2]:
                gs=grid(div)
                a=replay(p,gains,gs,'locked',None,y,seconds)
                if div==0:
                    assert selected==(['FULL'] if a['selected'][0]<0 else [names[a['selected'][0]]])[0] and len(k)==a['checks'][0]
                for i in range(0,len(gs),83):
                    lo,hi=gs[i]
                    order=sorted([j for j in range(N) if p[j,0]>=lo and p[j,1]<=hi],key=lambda j:(round(d[names[j]]['mass_g'],3),-min(np.log(p[j,0]/lo),np.log(hi/p[j,1])),names[j]))
                    valid=[j for j in range(N) if y[j,0]>=lo and y[j,1]<=hi]
                    h=next((j for j in order[:2] if j in valid),-1)
                    assert h==a['selected'][i] and abs(max([0.]+list(gains[valid]))-a['best'][i])<.001
                if div:
                    dec.append(dict(**job,grid=len(gs),gap_g=a['gap'].mean(),gap_pct_full=100*a['gap'].mean()/full['mass_g'],optimum_area_pct=100*np.mean(a['gap']==0.),abstention_area_pct=100*np.mean(a['checks']==0),checks=a['checks'].mean(),cost_min=fixed+a['seconds'].mean()/60))
            summary.append(dict(**job,n=N,EF=e[:,0].mean(),ER=e[:,1].mean(),maxER=e[:,1].max(),screened=int(sum(pos)),false_pass=false,false_drop=miss,truth_pass=int(sum(ok)),selected=selected,checks=len(k),order=' '.join(k),saving_g=sel['saving_g'],saving_pct=sel['saving_pct'],gap_g=max(0,best['saving_g']-sel['saving_g']),cost_min=cost,source_min=0. if method=='Scale' else train,enumerate_min=exhaustive))
        for fam in sorted(set(w['family'] for w in d.values())):
            rest=[n for n in names if d[n]['family']!=fam]
            bests=choose(d,rest)
            def avg(k):
                return np.mean([x['absR'] for x in details if x['size']==s and x['method']==k and x['name'] in rest])
            exclude.append(dict(**tag,excluded=fam,ER_Peak=avg('Peak'),ER_Load=avg('Load'),delta=avg('Load')-avg('Peak'),g=d[bests[0]]['saving_g'] if bests else 0.))
    assert maps['1U']==maps['3U']==maps['6U']
    csvout(OUT/'continuous.csv',areas)
    for nm,xx in [('models',models),('static',stat),('modes',modes),('predictions',details),('decisions',summary),('grid',dec),('omit',exclude),('comparison',comp)]:
        csvout(OUT/(nm+'.csv'),xx)
    print(len(models),'solutions',len(stat),'probes',len(modes),'modes',len(details),'predictions')
if __name__=='__main__':calc()
