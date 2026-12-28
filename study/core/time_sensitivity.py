"""Exploratory time sensitivity. Same costs per inspection across all designs, no change to the locked choice."""
from audit19 import *
def compute():
    cases=readtab('assemblies');fixed=readtab('means');u=read(ROOT/'confirm_inputs.json')
    s=readtab('mass_only');direct=readtab('direct')
    rows=[]
    median=float(np.median(vec(cases,'seconds')))/60
    for m in ['top','rack']:
        cost=float(np.mean([float(q['shared_min']) for q in direct if q['mount']==m and q['grid']=='1' and q['block']!='0']))
        ref=u['ref_times_s'][m]/60
        for cap in [2,6]:
            g=sel(s,mount=m,cap=cap)
            rows.append(dict(mount=m,model='Mass',rule='two' if cap==2 else 'until_pass',checks=vec(g,'checks').mean(),observed_min=vec(g,'minutes').mean(),common_min=ref+median*vec(g,'checks').mean(),median_cost=median))
        for v in sel(fixed,mount=m,grid=1):
            rows.append(dict(mount=m,model=v['model'],rule=v['rule'],checks=v['checks'],observed_min=v['cpu_min'],common_min=cost+median*float(v['checks']),median_cost=median))
    save('equal_time',rows)
    print('Detailed min median max (min)',np.round(np.percentile(vec(cases,'seconds')/60,[0,50,100]),3))
if __name__=='__main__':compute()
