"""Produce the five tables using the replayed analyses. Run via replay.py."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
out=D/'article_tables'
out.mkdir(exist_ok=True)
def get(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def one(rows,**kw):
    found=[x for x in rows if all(x[k]==v for k,v in kw.items())]
    assert len(found)==1,(len(found),kw)
    return found[0]
def num(row,spec):
    return [format(float(row[k]),'.'+d+'f') for k,d in [x.split(':') for x in spec.split()]]
def save(i,rows):
    name='Table'+str(i)+'.csv'
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
    with (D/'expected'/name).open(encoding='utf-8-sig') as f:
        ref=list(csv.reader(f))
    assert ref==rows,[(a,b) for a,b in zip(ref,rows) if a!=b]
    print(name, len(rows)-1, 'rows verified')
s=['1U','3U','6U']
models=get('scale/tables/models.csv')
dec=get('scale/tables/decisions.csv')
ref=[['Size','Mass (g)','Payload (kg)','Mesh (mm)','Screen (Hz)','Detailed (Hz)']]
choice=[['Size','Design','Pass','Saved (g)','Saved (%)','f₁ (Hz)','F','R']]
for size in s:
    base=one(models,size=size,group='reference')
    ref.append([size]+num(base,'mass_g:2 payload_kg:2 h:2 fc_Hz:3 f1_Hz:3'))
    d=one(dec,size=size,library='common',method='Load')
    opt=one(models,size=size,group='common',name=d['selected'])
    q=one(dec,size=size,library='common',method='Peak')
    assert q['selected']==d['selected'] and q['checks']==d['checks']=='1'
    choice.append([size,d['selected'],d['truth_pass']]+num(d,'saving_g:2 saving_pct:2')+num(opt,'f1_Hz:2 F:4 R:4'))
save(1,ref)
save(2,choice)
acc=[['Method','1U F','1U R','3U F','3U R','6U F','6U R']]
for label in ['Scaling','Peak NN','Load NN','Wide NN','Vector NN','Ridge','GP']:
    method='Scale' if label=='Scaling' else label.split()[0]
    acc.append([label]+sum([num(one(dec,size=size,library='common',method=method),'EF:3 ER:3')for size in s],[]))
save(3,acc)
mesh=get('core/tables/mesh.csv')
v=[['Wall','Mount','Δf 4.4','Δf 4.1','Δf 4.0','R 4.4','R 4.1','R 4.0']]
for n in ['N12b','N03b','N05b','N08b']:
    for attach,label in [('top','Upper'),('rack','Rails')]:
        v.append([n,label]+[num(one(mesh,name=n,mount=attach,mesh=k),p)[0]for p in ['df:3','R:4']for k in ['44','41','400']])
save(4,v)
stats=get('core/tables/primary.csv')
z=[['Model','Rule','Loss (g)','Worst (g)','Best (%)','Checks','Time (min)']]
for mod in ['Peak','Load','Ridge']:
    for rule,label in [('locked','Fixed'),('static2','Reopen'),('adaptive','Adaptive')]:
        z.append([mod+(' NN' if mod!='Ridge' else ''),label]+num(one(stats,grid='1',model=mod,rule=rule),'avg_loss:3 worst_loss:2 recovery:2 checks:3 cpu_min:2'))
save(5,z)
