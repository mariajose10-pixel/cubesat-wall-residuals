"""Dimensionless residual learning. No test labels are accepted here."""
from project import *
from scipy.optimize import minimize
SPEC=read(ROOT/'method.json')
assert sha(ROOT/'method.json')==read(ROOT/'design_lock.json')['sha256']
SCALE=np.array(SPEC['scale'])
SEEDS=SPEC['seeds']; HIDDEN=SPEC['hidden']; ALPHA=SPEC['penalty']; LAM=SPEC['update']
def features(row,base):
    d=row['coarse']; b=base['coarse']
    e=np.log(np.divide(d['U'],b['U']))
    f=np.log(d['f']/b['f'])
    return [row['opening']/.08,-f/.08,e.max()/.32,e[9:13].max()/.32,e[13:].max()/.32,e[3:6].max()/.2]
def observed(row,base):
    a,b=row['native'],base['native']
    return np.array([a['f'],np.max(np.divide(a['U'],b['U']))])
def tables(rows):
    base=rows[0]
    assert base['name']=='FULL' and all('native' not in r for r in rows if r['role']=='test')
    X=np.array([features(r,base) for r in rows[1:]])
    raw=np.c_[[r['coarse']['f'] for r in rows[1:]],np.exp(X[:,2]*.32)]
    anchored=raw*[base['native']['f']/base['coarse']['f'],1.]
    y=np.array([observed(r,base) for r in rows[1:] if r['role']!='test'])
    return X,raw,anchored,np.log(y/anchored[:len(y)])/SCALE,np.log(y/raw[:len(y)])/SCALE

def cols(X):return np.c_[X-1,np.ones(len(X))]
def mult(X,anchor):return X[:,:1] if anchor else np.ones((len(X),1))
def pack(A,B):return np.r_[A.ravel(),B.ravel()]
def unpack(w):return w[:7*HIDDEN].reshape(7,HIDDEN),w[7*HIDDEN:].reshape(HIDDEN+1,2)
def layer(X,A,anchor=True):
    return mult(X,anchor)*np.c_[np.tanh(cols(X)@A),np.ones(len(X))]
def objective(w,X,Y,anchor=True):
    A,B=unpack(w); M=mult(X,anchor); D=cols(X)
    T=np.tanh(D@A); Z=M*np.c_[T,np.ones(len(X))]
    E=Z@B-Y
    dA=D.T@((M*E@B[:-1].T)*(1-T*T))
    return .5*((E*E).sum()+ALPHA*(w@w)),pack(dA,Z.T@E)+ALPHA*w
def fit(X,Y,anchor=True,random=False,log=None,key=''):
    assert len(Y)>0 and len(Y)==len(X)
    models=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        A=rng.normal(0,.35,(7,HIDDEN));B=rng.normal(0,.18,(HIDDEN+1,2))
        w=pack(A,B)
        if random:
            B=ridge(layer(X,A),Y,ALPHA);models.append((A,B));continue
        history=[]
        def callback(v):
            if log is not None:
                loss,g=objective(v,X,Y,anchor)
                ae=np.abs((layer(X,unpack(v)[0],anchor)@unpack(v)[1]-Y)*SCALE)
                history.append(dict(fit=key,seed=seed,iteration=len(history),objective=loss,gradient_norm=np.linalg.norm(g),train_abs_log_f_pct=100*ae[:,0].mean(),train_abs_log_R_pct=100*ae[:,1].mean()))
        callback(w)
        res=minimize(objective,w,args=(X,Y,anchor),jac=True,method='L-BFGS-B',callback=callback,
                     options={'maxiter':600,'gtol':1.e-8,'ftol':1.e-13,'maxls':50})
        if not res.success and np.linalg.norm(res.jac)>1.e-4:raise RuntimeError(res.message)
        if log is not None:log.extend(history)
        models.append(unpack(res.x))
    return models
def ridge(Z,Y,reg=LAM):
    return np.linalg.solve(Z.T@Z+reg*np.eye(Z.shape[1]),Z.T@Y)
def predict(ensemble,X,Y,T,anchor=True,save=None):
    values=[]
    for A,B in ensemble:
        phi=layer(X,A,anchor)
        out=B+ridge(phi,Y-phi@B)
        if save is not None:save.append([A.tolist(),out.tolist()])
        values.append(layer(T,A,anchor)@out)
    return np.mean(values,axis=0)
def kernel(X,T):
    return X[:,:1]*T[:,0]*np.exp(-.5*((X[:,None,:]-T[None,:,:])**2).sum(-1))
def gp(X,Y,T,reg=LAM):return kernel(T,X)@np.linalg.solve(kernel(X,X)+reg*np.eye(len(X)),Y)
def train(rows,logs):
    X,raw,A,Y,D=tables(rows);strict=np.array([i for i,r in enumerate(rows[1:]) if r['native']['direct']])
    return dict(X=X,Y=Y,base=fit(X,Y,log=logs,key='source'),raw=fit(X,D,False,log=logs,key='unanchored'),
        strict=fit(X[strict],Y[strict],log=logs,key='explicit_direct'),random=fit(X,Y,random=True))
def analytical(X,Y,T):
    if len(X)==0:return {}
    def slope(a,b):return b*(a*Y).sum(0)/(a*a).sum(0)
    return dict(offset=Y.mean(0)+np.zeros((len(T),2)),opening=slope(X[:,:1],T[:,:1]),
        degradation=slope(X[:,1:3],T[:,1:3]))
def predictors(source,tab,ids,save=None,logs=None,tag=''):
    features,raw,A,y,d=tab
    n=len(y); X=features[ids];T=features[n:];Y=y[ids];D=d[ids]
    Z=lambda v:v[:,:1]*cols(v)
    sx=source['X'];sy=source['Y']
    beta=ridge(Z(sx),sy,ALPHA)
    g0=lambda t:gp(sx,sy,t,ALPHA)
    preds=dict(ridge=Z(T)@(beta+ridge(Z(X),Y-Z(X)@beta)),
               gp=g0(T)+gp(X,Y-g0(X),T),
               frozen=predict(source['base'],X[:0],Y[:0],T),
               random=predict(source['random'],X,Y,T),
               strict=predict(source['strict'],X,Y,T),
               neural=predict(source['base'],X,Y,T,save=save))
    preds.update(analytical(X,Y,T))
    if len(X):
        local=fit(X,Y,log=logs,key=tag)
        preds['localNN']=predict(local,X[:0],Y[:0],T)
        preds['localRidge']=Z(T)@ridge(Z(X),Y)
        preds['localGP']=gp(X,Y,T)
    out={k:A[n:]*np.exp(v*SCALE) for k,v in preds.items()}
    out.update(screen=raw[n:],full=A[n:],unanchored=raw[n:]*np.exp(SCALE*predict(source['raw'],X,D,T,False)))
    return out
def check():
    rng=np.random.default_rng(510)
    w=rng.normal(size=38);X=rng.random((12,6));Y=rng.normal(size=(12,2))
    for a in [True,False]:
        _,grad=objective(w,X,Y,a)
        eps=1.e-6
        fd=np.array([(objective(w+v,X,Y,a)[0]-objective(w-v,X,Y,a)[0])/(2*eps) for v in np.eye(len(w))*eps])
        assert np.max(abs(fd-grad))<1e-6
    assert np.all(layer(np.zeros((1,6)),unpack(w)[0])==0)
    assert np.all(kernel(np.zeros((1,6)),X)==0)
if __name__=='__main__':check()
