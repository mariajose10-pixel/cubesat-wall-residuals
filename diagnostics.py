from assessment import *
def main():
    truth={(r['size'],r['name']):r for r in load('tables/assemblies.csv')}
    fields={(r['size'],r['name'],r['method']):r for r in load('probe_fields.csv') if r['n']=='6'}
    test=[r for r in load('tables/per_layout.csv') if r['n']=='6']
    obs=[];cases=[]
    for (s,n),group0 in group(load('tables/energy.csv'),'size','name').items():
        r=truth[s,n]
        if r['role']!='test':continue
        c=np.array([float(a['ratio_screen']) for a in group0])
        m=np.array([float(a['ratio_native']) for a in group0])
        i,j=c.argmax(),m.argmax()
        same=lambda a,b:int((a==b) or (a>=9 and b>=9 and (a-9)//2==(b-9)//2))
        for method in ['full','probeNN','probeGP','probeOffset','probeRidge']:
            pred=c.copy() if method=='full' else np.array([float(fields[s,n,method]['R'+str(k)]) for k in range(1,18)])
            p=pred.argmax()
            signed=100*np.log(pred/m)
            obs.append(dict(size=s,name=n,method=method,screen_case=i+1,native_case=j+1,predicted=p+1,exact=int(j==p),paired_wall_or_exact=same(j,p),
                native_gap_pct=100*np.log(m[j]/np.sort(m)[-2]),winner_abs=abs(signed[j]),all_abs=np.abs(signed).mean(),
                peak_abs=abs(100*np.log(max(pred)/m[j])),selection_gap_pct=100*np.log(m[j]/m[p]),
                peak_signed=100*np.log(max(pred)/m[j]),at_screen_load=100*np.log(m[i]/c[i]),switch_penalty=100*np.log(m[j]/m[i])))
            for k,e in enumerate(signed):
                cases.append(dict(size=s,name=n,method=method,case=k+1,abs_log_pct=abs(e),signed_log_pct=e))
    csvout(OUT/'governing.csv',obs);csvout(OUT/'channel_error.csv',cases)
    compare=[]
    pairs=[('probeNN',m) for m in ('neural','probeGP','probeOffset','probeRidge','full')]+[('selectNN','selectPlain')]
    for s in SIZES:
        for a,b in pairs:
            for key in (['fabs','rabs'] if a=='selectNN' else ['rabs']):
                d={(r['name'],r['method']):float(r[key]) for r in test if r['size']==s}
                v=[np.mean([d[n,a]-d[n,b] for n in names(s,'test') if n[:2]==g]) for g in sorted({n[:2] for n in names(s,'test')})]
                aa,bb=[np.mean([d[n,m] for n in names(s,'test')]) for m in [a,b]]
                compare.append(dict(size=s,metric=key,model=a,control=b,model_mae=aa,control_mae=bb,difference=aa-bb,rel_reduction_pct=100*(1-aa/bb),
                    family_wins=sum(z< -1.e-10 for z in v),loo_low=min(np.mean(np.delete(v,i)) for i in range(6)),loo_high=max(np.mean(np.delete(v,i)) for i in range(6)),p_exploratory=signflip(v)))
    csvout(OUT/'mechanism.csv',compare)
    budget=[]
    for s in ['1U','3U','6U']:
        for k in ('anchor','source','cal','test'):
            rows=[r for (z,n),r in truth.items() if z==s and r['role']==k]
            if not rows:continue
            budget.append(dict(size=s,role=k,designs=len(rows),native_minutes=sum(float(z['native_s']) for z in rows)/60,screen_minutes=sum(float(z['screen_s']) for z in rows)/60))
    csvout(OUT/'resources.csv',budget)
    for s in SIZES:
        for m in ['full','probeNN','probeGP','probeOffset','probeRidge']:
            r=[v for v in obs if v['size']==s and v['method']==m]
            print(s,m,'case / pair / mean all errors:',sum(v['exact'] for v in r),sum(v['paired_wall_or_exact'] for v in r),round(mean(r,'all_abs'),4))
if __name__=='__main__':main()
