"""Paired benchmark. Subsets are repeated decisions on the same 12 designs, never independent replicates."""
from project import *
import itertools,math,collections
OUT=ROOT/'tables';OUT.mkdir(exist_ok=True)
def load(name):
    with open(ROOT/name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def group(rows,*cols):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in cols)].append(r)
    return d
def mean(rows,k):return float(np.mean([r[k] for r in rows]))
def slack(f,r,limit):return min(math.log(f/limit),math.log(1.5/r))
def facts(data,test):
    d={};rows=[];energy=[]
    for s,l in data.items():
        b=l[0];f0=b['native']['f'];g0=b['coarse']['f']
        for r in l:
            n=r['name'];m=r['native'] if 'native' in r else test[s][n]
            c=r['coarse'];rr=np.divide(m['U'],b['native']['U']);rc=np.divide(c['U'],b['coarse']['U'])
            f=m['f'];R=float(max(rr));margin=slack(f,R,.9*f0)
            save=(b['mass']-r['mass'])*1000
            info=dict(size=s,name=n,role=r['role'],family=r['family'],q=r['opening'],mass_g=1000*r['mass'],save_g=save,save_pct=save/(10*b['mass']),
                f0_Hz=f0,f_limit=.9*f0,screen_f=c['f'],screen_R=max(rc),full_f=c['f']*f0/g0,f_Hz=f,frequency_ratio=f/f0,R=R,pass_f=int(f>=.9*f0),pass_R=int(R<=1.5),
                feasible=int(margin>=0),slack=margin,screen_control=int(rc.argmax()+1),control=int(rr.argmax()+1),native_s=m['seconds'],screen_s=c['seconds'],
                f_log_residual_pct=100*math.log(f*g0/(c['f']*f0)),R_log_residual_pct=100*math.log(R/max(rc)),step=r['step'])
            rows.append(info);d[s,n]=info
            for i in range(17):energy.append(dict(size=s,name=n,probe=i+1,screen_J=c['U'][i],native_J=m['U'][i],ratio_screen=rc[i],ratio_native=rr[i]))
    csvout(OUT/'assemblies.csv',rows);csvout(OUT/'energy.csv',energy)
    return d
def signflip(a):
    a=np.array(a);val=abs(a.mean())
    return float(np.mean([abs(np.mean(a*w))>=val-1.e-12 for w in itertools.product([-1,1],repeat=len(a))]))
def decisions(pred,d):
    rows=[];detail=[]
    for (s,k,mask,method),batch in group(pred,'size','n','cal','method').items():
        result=[]
        info=dict(size=s,n=int(k),cal=mask,method=method)
        for p in batch:
            n=p['name'];a=d[s,n]
            f,R=float(p['f_Hz']),float(p['R']);z=slack(f,R,a['f_limit']);accept=int(z>=0)
            ef=100*math.log(f/a['f_Hz']);er=100*math.log(R/a['R'])
            result.append(dict(**info,name=n,family=a['family'],q=a['q'],mass_g=a['mass_g'],save=a['save_g'],feasible=a['feasible'],accepted=accept,
                unsafe=accept*(1-a['feasible']),miss=(1-accept)*a['feasible'],margin=z,fhat=f,rhat=R,fabs=abs(ef),rabs=abs(er),fbias=ef,rbias=er,hz=abs(f-a['f_Hz']),Rerr=abs(R-a['R'])))
        assert len(result)==12
        if int(k) in (0,6):detail.extend(result)
        good=[r for r in result if r['feasible']]
        oracle=max([r['save'] for r in good],default=0)
        chosen=sorted([r for r in result if r['accepted']],key=lambda r:(round(r['mass_g'],3),-r['margin'],r['name']))
        errors=sum(r['unsafe'] for r in result)
        U=[t for t in result if t['accepted']]
        a={j:mean(result,j) for j in ['fabs','rabs','fbias','rbias','hz','Rerr']}
        a.update(accepted=len(U),coverage=len(U)/12,abstention=1-len(U)/12,false_accept=errors,missed=sum(r['miss'] for r in result),risk=errors/len(U) if U else None,oracle_g=oracle,nfeasible=len(good))
        for key,m,tol in [('f','fhat',1.e-7),('R','rhat',1.e-10)]:
            cnt=0
            for pair in group(result,'q').values():
                u,v=pair
                y='f_Hz' if key=='f' else key
                delta=d[s,u['name']][y]-d[s,v['name']][y]
                pred_delta=u[m]-v[m]
                cnt+=.5 if abs(pred_delta)<tol or abs(delta)<tol else int(delta*pred_delta>0)
            a[key+'_pairs']=cnt
        init=d[s,'FULL']['native_s']+d[s,'FULL']['screen_s']+sum(d[s,r['name']]['screen_s'] for r in result)
        adapt=sum(d[s,n]['native_s']+d[s,n]['screen_s'] for n in mask.split('-') if mask!='none') if method not in ('screen','full','frozen') else 0
        checks=[]
        for r in chosen[:2]:
            checks.append(r)
            if r['feasible']:break
        fee=sum(d[s,r['name']]['native_s'] for r in checks)
        saved=max([r['save'] for r in checks if r['feasible']],default=0)
        rows.append(dict(**info,**a,order='-'.join(r['name'] for r in checks),first_g=checks[0]['save'] if checks and checks[0]['feasible'] else 0,
            two_g=saved,regret_g=oracle-saved,n_audits=len(checks),shared_s=init,adapt_s=adapt,verify_s=fee,online_s=init+adapt+fee))
    csvout(OUT/'all_subsets.csv',rows);csvout(OUT/'per_layout.csv',detail)
    csvout(OUT/'endpoints.csv',[r for r in rows if r['n'] in (0,6)])
    curves=[]
    for (s,m,k),v in group(rows,'size','method','n').items():
        assert len(v)==math.comb(6,k)
        item=dict(size=s,method=m,n=k,subsets=len(v))
        for j in ['fabs','rabs','hz','Rerr','false_accept','missed','coverage','abstention','first_g','two_g','regret_g','n_audits','adapt_s','online_s','f_pairs','R_pairs']:
            p=[r[j] for r in v]
            item[j]=np.mean(p);item[j+'_min']=min(p);item[j+'_max']=max(p)
        den=sum(r['accepted'] for r in v)
        item['pooled_risk']=sum(r['false_accept'] for r in v)/den if den else None
        curves.append(item)
    csvout(OUT/'sensitivity.csv',curves)
    return detail,rows
def paired(detail):
    out=[];families=[]
    for (s,k),bb in group(detail,'size','n').items():
        methods={m[0]:{t['name']:t for t in a} for m,a in group(bb,'method').items()}
        for m,v in methods.items():
            if m=='neural':continue
            for j in ['fabs','rabs']:
                delta=[dict(id=n,family=r['family'],err=methods['neural'][n][j]-r[j]) for n,r in v.items()]
                a=[]
                for (fam,),lst in group(delta,'family').items():
                    z=mean(lst,'err')
                    a.append(z);families.append(dict(size=s,n=k,comparator=m,metric=j,family=fam,delta=z))
                loo=[np.mean(np.delete(a,i)) for i in range(6)]
                out.append(dict(size=s,n=k,comparator=m,metric=j,NN_minus_control=np.mean(a),families_won=sum(z< -1.e-10 for z in a),families_tied=sum(abs(z)<=1.e-10 for z in a),
                    leave_one_out_min=min(loo),leave_one_out_max=max(loo),p_sign_flip=signflip(a),holm_primary=''))
    primary=sorted([r for r in out if r['comparator']=='full' and r['n']==6],key=lambda r:r['p_sign_flip'])
    mx=0
    for i,r in enumerate(primary):
        mx=max(mx,min(1,r['p_sign_flip']*(len(primary)-i)));r['holm_primary']=mx
    csvout(OUT/'paired.csv',out);csvout(OUT/'families.csv',families)
def main():
    data=read(ROOT/'features.json');d=facts(data,read(ROOT/'outcomes.json'))
    pred=load('predictions.csv')
    alt=load('gate_forecasts.csv')
    chosen={(i['size'],i['cal'],i['method']):i for i in load('gate_choices.csv')}
    base={(i['size'],i['cal'],i['method'],i['name']):i for i in pred}
    for r in alt:
        ch=chosen[r['size'],r['cal'],r['method']]
        for a,b in [('f_Hz','f_model'),('R','R_model')]:
            assert abs(float(base[r['size'],r['cal'],ch[b],r['name']][a])/float(r[a])-1)<1.e-8
    ext=load('probe_forecasts.csv')
    for r in ext:assert abs(float(r['f_Hz'])/float(base[r['size'],r['cal'],'neural',r['name']]['f_Hz'])-1)<1.e-8
    detail,rows=decisions(pred+alt+ext,d);paired(detail)
