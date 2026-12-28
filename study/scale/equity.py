"""Paired ablations; never train on confirmation outcomes."""
from probes import *
from scipy.special import softmax
def nn(xx,yy,xc,yc,T,width,w=None,wc=None):
    dim=xx.shape[1]+1; ny=yy.shape[1]; k=dim*width
    if w is None:w=np.ones_like(yy);wc=np.ones_like(yc)
    def unpack(v):return v[:k].reshape(dim,width),v[k:].reshape(width+1,ny)
    def obj(v):
        a,b=unpack(v)
        t=np.tanh(cols(xx)@a)
        p=xx[:,:1]*np.c_[t,np.ones(len(xx))]
        e=p@b-yy
        g=cols(xx).T@((xx[:,:1]*(w*e)@b[:-1].T)*(1-t*t))
        return .5*((e*e*w).sum()+ALPHA*v@v),pack(g,p.T@(w*e))+ALPHA*v
    estimates=[]
    for seed in SEEDS:
        rd=np.random.default_rng(seed)
        start=pack(rd.normal(0,.35,(dim,width)),rd.normal(0,.18,(width+1,ny)))
        h=rd.normal(size=len(start))*1.e-6
        assert abs((obj(start+h)[0]-obj(start-h)[0])/2-h@obj(start)[1])<1.e-7
        r=minimize(obj,start,method='L-BFGS-B',jac=True,options=dict(gtol=1e-8,ftol=1e-13,maxiter=1600,maxls=50))
        assert r.success,r.message
        a,b=unpack(r.x);p=layer(xc,a)
        for j in range(ny):
            v=np.sqrt(wc[:,j])
            b[:,j]+=ridge(v[:,None]*p,(yc[:,j]-p@b[:,j])*v)
        estimates.append(layer(T,a)@b)
    return np.mean(estimates,axis=0)
def both(sx,sy,C,Y,T):
    phi=lambda x:x[:,:1]*cols(x)
    beta=ridge(phi(sx),sy,ALPHA)
    prior=lambda x:gp(sx,sy,x,ALPHA)
    return dict(Ridge=phi(T)@(beta+ridge(phi(C),Y-phi(C)@beta)),GP=prior(T)+gp(C,Y-prior(C),T),
                Offset=np.tile(Y.mean(0),(len(T),1)))
def make(u):
    # Shared point forecasts do not consume N or T outcomes.
    src,cal=u['source'],u['calibration']
    assert len(src)==18 and len(cal)==7
    sx,sy,sc=targets(src);C,Y,c=targets(cal)
    _,_,_,yo,_=tables(src);_,_,_,yc,_=tables(cal)
    assert sc.shape==(17,17) and c.shape==(6,17)
    pk=fit(sx,yo);ln=multi_fit(sx,sy)
    def wt(b):return .5+8.5*softmax(b/.05,axis=1)
    def whole(x,b):return np.c_[x[:,:2],b/.32]
    rows=[];fields=[]
    assert all('native' not in r for m in ['top','rack'] for r in u[m][1:])
    for m in ['top','rack']:
        q=u[m][1:];ref=u[m][0]
        T=np.array([features(r,ref) for r in q])
        f0=np.array([r['coarse']['f']/ref['coarse']['f'] for r in q])
        r0=np.array([np.divide(r['coarse']['U'],ref['coarse']['U']) for r in q])
        z=predict(pk,C,yc,T)*SCALE
        f=f0*np.exp(z[:,0]);peak=r0.max(1)
        pf=both(sx,yo,C,yc,T)
        out={'Scale':(f0,peak),'Peak':(f,peak*np.exp(z[:,1]))}
        for key,h,x,cc,t in [('Wide',14,sx,C,T),('Vector',5,whole(sx,sc),whole(C,c),whole(T,np.log(r0)))]:
            pred=nn(x,yo[:,1:],cc,yc[:,1:],t,h)
            out[key]=f,peak*np.exp(.02*pred[:,0])
        loads=both(sx,sy,C,Y,T)
        loads['Load']=predict(ln,C,Y,T)
        loads['Weighted']=nn(sx,sy,C,Y,T,4,wt(sc),wt(c))
        for k,v in loads.items():
            raw=r0*np.exp(.02*v)
            fr=f0*np.exp(pf[k][:,0]*SCALE[0]) if k in pf else f
            out[k]=fr,raw.max(1)
            if k in pf:
                out[k+'Shared']=f,raw.max(1)
                out[k+'Peak']=fr,peak*np.exp(.02*pf[k][:,1])
            for i,r in enumerate(q):
                fields.append(dict(mount=m,name=r['name'],method=k,governor=int(raw[i].argmax())+1,**{'p'+str(j+1):z for j,z in enumerate(raw[i])}))
        for k,(ff,rr) in out.items():
            assert np.isfinite(ff).all() and min(rr)>0
            for i,r in enumerate(q):
                rows.append(dict(mount=m,name=r['name'],block=r.get('block',0),method=k,opening=r['opening'],mass_g=r['mass']*1000,Fp=ff[i],Rp=rr[i]))
    return rows,fields
def bank(u,v):
    obs={(k,m):z for k,t in v.items() for m,z in t.items()}
    d=[]
    for r in make(u)[0]:
        m,n=r['mount'],r['name']
        v0=u[m][0]['native'];z=obs[n,m]
        f=z['f']/v0['f'];g=max(np.divide(z['U'],v0['U']))
        d.append(dict(mount=m,name=n,method=r['method'],dF=np.log(f/r['Fp']),dR=np.log(g/r['Rp']),F=f,R=g,Fp=r['Fp'],Rp=r['Rp']))
    return d
if __name__=='__main__':
    old=ROOT.parent/'A6_Prospective'
    u=read(old/'blind.json');v=read(old/'truth.json')
    z=bank(u,v)
    xx={'neural':'Peak','probeNN':'Load','probeRidge':'RidgeShared','probeGP':'GPShared','probeOffset':'OffsetShared','full':'Scale'}
    tab={(r['mount'],r['name'],r['method']):r for r in z}
    for x in csv.DictReader((old/'frozen.csv').open(encoding='utf-8-sig')):
        r=tab[x['mount'],x['name'],xx[x['method']]]
        assert abs(r['Fp']-float(x['Fp']))<1.e-8 and abs(r['Rp']-float(x['Rp']))<1.e-8
    csvout(ROOT/'history.csv',z)
    print('reconstructed original forecasts and added controls:',len(z))
