"""Rebuild the estimates in the article from recorded solver responses."""
from pathlib import Path
import csv,subprocess,sys,shutil
D=Path(__file__).resolve().parent
def run(folder,name):
    subprocess.run([sys.executable,'-B',name+'.py'],cwd=D/folder,check=True)
def tab(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
run('scale','scores21')
(D/'integrated/tables').mkdir(exist_ok=True,parents=True)
for p in (D/'scale/tables').glob('*.csv'):shutil.copyfile(p,D/'integrated/tables'/p.name)
run('integrated','paired')
for name in ['analysis19','audit19','mesh19','time_sensitivity','mechanism']:run('core',name)
for s,t,keys,cols in [('scale','decisions','size library method','EF ER checks gap_g saving_pct'),('scale','continuous','size library method','gap_g optimum_area_pct'),('core','primary','grid model rule','avg_loss recovery checks cpu_min')]:
    def load(p):
        return {tuple(r[k] for k in keys.split()):[float(r[c])for c in cols.split()] for r in tab(p/(t+'.csv'))}
    v=load(D/s/'tables')
    old=load(D/'records'/s.capitalize())
    assert v.keys()==old.keys()
    err=max(abs(x-y)for k in v for x,y in zip(v[k],old[k]))
    print(t,len(v),'rows, max absolute difference',err)
    assert err<1e-6
subprocess.run([sys.executable,'-B',str(D/'article.py')],cwd=D,check=True)
print('PASS')

