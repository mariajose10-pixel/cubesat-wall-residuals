"""Match by mount, nominal size and layer count. No averaging of constraint signs."""
from project import *
def execute():
    tb=ROOT/'tables';tb.mkdir(exist_ok=True)
    s=list(csv.DictReader((ROOT/'journal/data/n_refined.csv').open(encoding='utf-8-sig')))
    v=read(ROOT/'resolution_records.json')
    rows=[]
    def emit(n,m,label,h,l,d,F,R,nodes='',nodes0='',idmatch=''):
        rows.append(dict(name=n,mount=m,mesh=label,h=h,layers=l,df=d,F=F,R=R,dR=1.5-R,passed=int(d>=0 and R<=1.5),nodes=nodes,nodes0=nodes0,match_solid=idmatch))
    for r in s:
        n,m=r['name'],r['mount']
        for pre,label,h in [('base','44',4.4),('fine','41',4.1)]:
            emit(n,m,label,h,3,*[float(r[pre+'_'+k]) for k in ('margin','F','R')],*([r['nodes'],r['nodes_full'],r['matched']] if pre=='fine' else []))
        for h,l,label in [(4.0,3,'400'),(4.05,3,'405'),(4.4,2,'two')]:
            p=f'{h}_{l}_'
            if p+n+'_'+m not in v:continue
            x,y=v[p+n+'_'+m],v[p+'FULL_'+m]
            paired=v[p+n+'_'+('top' if m=='rack' else 'rack')]
            z=x['f'][0];f=y['f'][0];R=max(x['energy'][k]/y['energy'][k] for k in y['energy'])
            assert min(x['energy'].values())>0 and min(y['energy'].values())>0 and 0<z<f
            emit(n,m,label,h,l,z-.90*f,z/f,R,x['nodes'],y['nodes'],int(x['mesh_digest']==paired['mesh_digest']))
            print(n,m,label,'%.5f %.6f'%(z-.9*f,R),rows[-1]['match_solid'])
    csvout(tb/'mesh.csv',rows)
if __name__=='__main__':execute()
