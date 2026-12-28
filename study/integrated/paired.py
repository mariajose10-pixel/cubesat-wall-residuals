"""Matched analysis of the six families per size, with zero local adaptation."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
O=D.parent/'A3_Scale_1221/Reproducibility'
if not O.is_dir():O=D.parent
sys.path.insert(0,str(O/'scale'))
from probes import *
from decision import replay
def rows(k):return list(csv.DictReader((D/'tables'/(k+'.csv')).open(encoding='utf-8-sig')))
def main():
    data=read(O/'scale/blind.json')
    src=data['source'];sx,y,_=targets(src);sy=np.column_stack([tables(src)[3][:,1],y])
    maps={'peak':fit(sx,tables(src)[3]),'load':multi_fit(sx,y),'random':fit(sx,tables(src)[3],random=True)}
    scores=[];summary=[];margins=[];geom=[];grids=[];contours={}
    pred=rows('predictions');m=rows('models');st=rows('static')
    for s in ['1U','3U','6U']:
        tests=[r for r in data[s][1:] if r.get('group','common')=='common'];base=data[s][0]
        x=np.array([features(r,base) for r in tests])
        c=np.log([np.divide(r['coarse']['U'],base['coarse']['U']) for r in tests])
        names=[r['name'] for r in tests];assert names==sorted(names) and len(names)==12
        d=[next(r for r in m if r['size']==s and r['name']==n and r['group']=='common')for n in names]
        target=np.log([float(z['R'])for z in d]);contours[s]={}
        for tag,net in maps.items():
            heads=[(a,ridge(layer(sx,a),sy,ALPHA)) for a,_ in net]
            z=.02*predict(heads,x[:0],sy[:0],x)
            a=100*np.abs(c.max(1)+z[:,0]-target)
            b=100*np.abs((c+z[:,1:]).max(1)-target)
            for j,n in enumerate(names):
                scores.append(dict(size=s,name=n,representation=tag,peak=a[j],loads=b[j]))
            summary.append(dict(size=s,representation=tag,peak=a.mean(),loads=b.mean(),wins=int(((a-b).reshape(6,2).mean(1)>0).sum())))
        for r in d:
            name=r['name']
            t=sorted([v for v in st if v['size']==s and v['name']==name and v['h']==r['h']],key=lambda e:int(e['step']))
            l=np.array([[float(a[k]) for a in t]for k in ['rc','r','r_load']]);assert l.shape==(3,17)
            q,b,u=l.argmax(1)
            v=next(j for j in pred if j['name']==name and j['size']==s and j['method']=='Load')
            assert abs(l[2].max()-float(v['Rp']))<1e-9 and abs(l[1].max()-float(v['R']))<1e-9
            margins.append(dict(size=s,name=name,screen=q+1,actual=b+1,network=u+1,exact=int(b==u),opposite=int(b>=9 and (u-9)==((b-9)^1)),switch=100*np.log(l[1,b]/l[1,q]),max_energy=l[1,b],v2nd=100*np.log(l[1,b]/sorted(l[1])[-2])))
            z=read(O/'scale'/s/'cad'/name/'CAD_MANIFEST.json')
            assert abs(z['structure_mass_kg']*1000-float(r['mass_g']))<.0001
            contours[s][name]=z['reconstruction']
            for face,v in z['reconstruction'].items():
                for g in v['cell_layout']:
                    geom.append(dict(size=s,name=name,side=face,i=g['i'],j=g['j'],theta_deg=90-np.rad2deg(g['angle']),w1=g['widths'][0],w2=g['widths'][1]))
        for method in ['Scale','Peak','Load','Ridge','GP']:
            pp=[next(v for v in pred if v['method']==method and v['name']==n and v['size']==s) for n in names]
            e=np.array([[float(v[k]) for k in ['Fp','Rp','F','R','saving_g']] for v in pp])
            a=np.linspace(.88,.92,41);z=np.linspace(1.25,1.75,51);xy=np.array([[i,j] for i in a for j in z])
            t=replay(e[:,:2],e[:,4],xy,'locked',None,e[:,2:4],np.array([float(r['seconds'])for r in d]))
            for i,(f,h) in enumerate(xy):
                grids.append(dict(size=s,method=method,tau=f,rho=h,win=int(t['gap'][i]<.001),gap=t['gap'][i],checks=t['checks'][i]))
    old=list(csv.DictReader((O/'core/journal/data/matched.csv').open(encoding='utf-8-sig')))
    for x in old:
        if int(x['n'])!=0:continue
        y=next(q for q in summary if q['representation']==x['representation'] and q['size']==x['size'])
        for k in ['peak','loads']:assert abs(y[k]-float(x[k]))<1.e-6
    write(D/'journal/data/contours.json',contours)
    for k,z in [('features',scores),('fixed',summary),('switch',margins),('angles',geom),('endpoints',grids)]:csvout(D/'tables'/(k+'.csv'),z)
    for s in contours:
        r=[k for k in margins if k['size']==s]
        print(s,'SW',round(np.mean([v['switch'] for v in r]),4),'correct',sum(v['exact'] for v in r),'paired',sum(v['opposite'] for v in r))
        print('F7',[(v['representation'],round(v['peak'],4),round(v['loads'],4))for v in summary if v['size']==s])
if __name__=='__main__':main()
