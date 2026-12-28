"""Supplementary checks independent of decision scoring. All time values are wall minutes unless seconds are indicated."""
from project import *
from decision import grid
import itertools
from collections import Counter
tb=ROOT/'tables'
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def readtab(k):return rows(tb/(k+'.csv'))
def sel(d,**kw):return [r for r in d if all(r[k]==str(w) for k,w in kw.items())]
def one(d,**kw):
    a=sel(d,**kw);assert len(a)==1,kw
    return a[0]
def vec(d,k):return np.array([float(r[k]) for r in d])
def save(n,o):csvout(tb/(n+'.csv'),o)
def check(lock,us):
    from equity import make
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    rr,ff=make(us)
    diffs=[]
    for predicted,source,v in [(rr,'predictions',['Fp','Rp']),(ff,'pred_fields',['p'+str(j) for j in range(1,18)])]:
        old=rows(ROOT/(source+'.csv'));assert len(predicted)==len(old)
        for a,b in zip(predicted,old):
            assert all(a[k]==b[k] for k in ['mount','name','method'])
            diffs.extend([abs(float(b[k])-float(a[k])) for k in v])
    print('Maximum absolute prediction difference',max(diffs))
    assert max(diffs)<1.e-7
    return max(diffs)
def audit():
    us=read(ROOT/'confirm_inputs.json');lock=read(ROOT/'forecast_lock.json');sol=read(ROOT/'cases.json')
    mx=check(lock,us)
    for k,v in sol.items():
        assert v['first_job_utc']>lock['utc'] and v['solver_start_estimate_utc']>lock['utc']
        assert len(v['energy'])==17 and len(v['f'])==6 and v['h']==4.4 and v['layers']==3
    assert not (set(r['name'] for r in us['top'][1:]) & set(r['name'] for r in us['source']+us['calibration']))
    ade=readtab('assemblies');cond=readtab('decisions');summ=readtab('means')
    assert len(ade)==36 and len(set(r['name'] for r in ade))==18
    matched=[n for n in sorted(set(r['name'] for r in ade)) if len(set(w['digest'] for w in sel(ade,name=n)))==1]
    print('Matched solid meshes',len(matched),'pairs')
    older=rows(ROOT/'journal/data/n_assemblies.csv')
    cst=[];cl=[];policy=[];pri=[];ind=0
    tape=readtab('visits')
    assert len(tape)==108000
    for m in ['top','rack']:
        old=sel(older,mount=m)
        base=(us['cal_times_s']+us['source_times_s']+(us['ref_times_s']['top'] if m=='rack' else 0))/60
        extra=(vec(old,'time_s').sum()+vec(old,'screen_s').sum())/60
        for b in [1,2,3]:
            aa=sorted(sel(ade,mount=m,block=b),key=lambda r:r['name'])
            sav=vec(aa,'save_g');times=vec(aa,'seconds')
            x=grid(1)
            feas=(vec(aa,'F')[None,:]>=x[:,:1])&(vec(aa,'R')[None,:]<=x[:,1:])
            truth=np.where(feas,sav[None,:],0.).max(1)
            tiers=sorted(set(np.round(sav,3)),reverse=True)
            ids=[np.flatnonzero(np.round(sav,3)==g) for g in tiers]
            assert len(tiers)==3 and all(len(w)==2 for w in ids)
            # Independently enumerate all eight permutations within mass tiers.
            a=[]
            for perm in itertools.product(*(itertools.permutations(t) for t in ids)):
                order=np.ravel(perm)
                for limit in (2,6):
                    take=order[:limit]
                    f=feas[:,take]
                    count=np.where(f.any(1),1+f.argmax(1),limit)
                    gain=np.where(f,sav[take],0.).max(1)
                    gap=np.where(truth-gain<.001,0.,truth-gain)
                    t=(us['ref_times_s'][m]+np.cumsum(times[take])[count-1])/60
                    a.append(dict(limit=limit,checks=count.mean(),avg_loss=gap.mean(),recovery=100*np.mean(gap==0),minutes=t.mean(),worst=gap.max()))
            for lim in (2,6):
                z=[r for r in a if r['limit']==lim]
                q={k:float((np.max if k=='worst' else np.mean)(vec(z,k))) for k in z[0] if k!='limit'}
                cst.append(dict(mount=m,block=b,cap=lim,**q))
                if lim==6:
                    exact=one(readtab('direct'),mount=m,block=b,grid=1)
                    assert np.isclose(q['minutes'],float(exact['exact_search_min']),atol=1e-9) and q['avg_loss']==0
            here=sel(tape,mount=m,block=b)
            for model in ('Peak','Load','Ridge'):
                result={}
                for policyname in ('locked','static2','adaptive'):
                    gr=sel(here,model=model,policy=policyname)
                    act=np.column_stack([vec(gr,k).astype(int) for k in ('index1','index2','selected')])
                    ix,jx,p=act.T
                    assert len(ix)==2000 and np.allclose(np.c_[vec(gr,'tau'),vec(gr,'rho')],x)
                    assert (np.all((jx<0)|(jx!=ix)) and np.all(((p==ix)|(p==jx))|(p==-1)))
                    ii=np.arange(len(p))
                    assert np.all((p==-1)|feas[ii,p])
                    selected=np.where(p<0,0,sav[p])
                    assert np.allclose(np.maximum(np.where((ix>=0)&feas[ii,ix],sav[ix],0),np.where((jx>=0)&feas[ii,jx],sav[jx],0)),selected,atol=.001)
                    gap=np.where(truth-selected<.001,0,truth-selected)
                    assert np.allclose(gap,vec(gr,'gap_g'),atol=1e-8)
                    q=one(cond,model=model,mount=m,rule=policyname,block=b,grid=1)
                    assert np.isclose(float(q['avg_loss']),gap.mean())
                    result[policyname]=(act,gap)
                    ind+=len(gr)
                a1,h=result['adaptive'];b1,k=result['locked'];c1,r=result['static2']
                assert np.array_equal(a1[:,0],c1[:,0])
                for lab,comp,y in [('locked',b1,k),('static2',c1,r)]:
                    diff=h-y
                    policy.append(dict(model=model,mount=m,block=b,comparator=lab,**{name:100*v.mean() for name,v in dict(second_changed=a1[:,1]!=comp[:,1],better=diff<-.001,worse=diff>.001,same=abs(diff)<=.001).items()},
                                       delta_g=diff.mean(),best_change_g=diff.min(),worst_change_g=diff.max()))
        for q in sel(summ,mount=m,grid=1):
            learned=q['model']!='Scale'
            bank=q['rule'] in ('static2','adaptive')
            mins=float(q['cpu_min'])
            cl.append(dict(mount=m,model=q['model'],policy=q['rule'],reuse_min=mins,full_source_cal_upper_min=base if learned else 0,
                prior_N_min=extra if bank else 0,charged_min=mins+(base if learned else 0)+(extra if bank else 0)))
        for g in (0,1,2):
            for p in ['Load','Peak','Ridge']:
                for r in ['locked','static2','adaptive']:
                    q=one(summ,mount=m,grid=g,model=p,rule=r)
                    pri.append(dict(**q))
    assert ind==len(tape)
    save('mass_only',cst);save('costs',cl);save('policy_change',policy)
    paired=[]
    for gr in [0,1,2]:
        for p in ['Load','Peak','Ridge']:
            for r in ['locked','static2','adaptive']:
                q=sel(pri,grid=gr,model=p,rule=r);assert len(q)==2
                paired.append(dict(grid=gr,model=p,rule=r,**{k:float((np.max if k=='worst_loss' else np.mean)(vec(q,k))) for k in ['avg_loss','worst_loss','recovery','checks','cpu_min','saved','used_second','rescue','extra','fallback']}))
    save('primary',paired)
    result=dict(lock=lock['utc'],completed=read(ROOT/'complete.json')['utc'],first_job=min(v['first_job_utc'] for v in sol.values()),matched=matched,nn_cases_verified=ind,refit_max_abs=mx,static_records=len(readtab('static')),modes=216,elapsed_seconds=sum(v['runtime'] for v in sol.values()),screen_seconds=sum(r['coarse']['seconds'] for r in us['top'][1:]))
    write(tb/'audit.json',result)
    print('Complete',ind)
if __name__=='__main__':audit()
