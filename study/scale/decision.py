"""No target truth accepted by first() or by second() except the explicitly inspected row. Rates over requirements are deterministic area fractions."""
import numpy as np
def grid(n):
    if not n:return np.array([[.90,1.50]])
    return np.stack(np.meshgrid(.88+.04*(np.arange(40*n)+.5)/(40*n),1.25+.5*(np.arange(50*n)+.5)/(50*n)),axis=-1).reshape(-1,2)
def chance(pred,errors,req):
    assert pred.shape[1]==2 and errors.shape[-1]==2
    lo,hi=np.log(req).T
    t=np.log(pred)[:,None,:]+errors
    return ((t[None,:,:,0]>=lo[:,None,None])&(t[None,:,:,1]<=hi[:,None,None])).mean(2)
def first(pred,gains,req,rule,err):
    # Candidate indices must be sorted alphabetically before entry. Costs are rounded to the milligram only for ranking.
    margin=np.minimum(np.log(pred[None,:,0]/req[:,None,0]),np.log(req[:,None,1]/pred[None,:,1]))
    allowed=(margin>=0) if rule!='rank' else np.ones(margin.shape,bool)
    priority=np.round(gains,3)[None,:]+.0001*margin
    assert np.max(abs(margin))<2.0
    rank=np.argsort(-np.where(allowed,priority,-1.e9),axis=1,kind='stable')
    seq=np.where(np.take_along_axis(allowed,rank,1),rank,-1)[:,:2]
    if rule in ('adaptive','static2','extra'):
        empty=(seq[:,0]<0)
        if np.any(empty):
            p=chance(pred,err,req[empty])
            seq[empty,0]=np.argmax(p*np.round(gains,3)+1e-10*margin[empty],1)
    return seq
def second(pred,gains,x,k,seen,err,update):
    """Compute the second action for requests with the same first inspected design k."""
    win=(seen[0]>=x[:,0])&(seen[1]<=x[:,1])
    incumbent=win[:,None]*np.round(gains[k],3)
    delta=np.round(gains,3)[None,:]-incumbent
    cloud=err
    if update:
        scale=np.array([.01,.15])
        taper=.5*np.exp(-.5*np.square(np.log(pred/pred[k])/scale).sum(1))
        innovation=np.log(seen/pred[k])-err.mean(0)
        cloud=err[None,:,:]+taper[:,None,None]*innovation[None,None,:]
    prob=chance(pred,cloud,x)
    eligible=(delta>0)&((~win[:,None])|(prob>=.20))
    eligible[:,k]=False
    benefit=delta*prob
    margin=np.minimum(np.log(pred[None,:,0]/x[:,None,0]),np.log(x[:,None,1]/pred[None,:,1]))
    rank=np.where(eligible,benefit+1.e-10*margin,-np.inf)
    return np.where(eligible.any(1),rank.argmax(1),-1)
def replay(pred,gains,x,rule,err,truth,seconds):
    actions=first(pred,gains,x,rule,err)
    i=actions[:,0];j=actions[:,1]
    for k in np.unique(i):
        if k<0:continue
        take=i==k
        seen=truth[k]
        query=x[take]
        good=(seen[0]>=query[:,0])&(seen[1]<=query[:,1])
        if rule in ('adaptive','static2','extra'):
            j[take]=second(pred,gains,query,k,seen,err,rule=='adaptive')
            if rule=='extra':j[take]=np.where(good,-1,j[take])
        else:j[take]=np.where(good,-1,j[take])
    # Only the evaluator below accesses the full candidate responses.
    assert np.all((i<0)|(j!=i))
    idx=np.arange(len(i))
    feasible=(truth[None,:,0]>=x[:,None,0])&(truth[None,:,1]<=x[:,None,1])
    success=(i>=0)&feasible[idx,i];second_ok=(j>=0)&feasible[idx,j]
    chosen=np.where(second_ok,j,np.where(success,i,-1))
    g=np.where(chosen>=0,gains[chosen],0.)
    best=np.where(feasible,gains,0.).max(1)
    loss=np.maximum(0.,best-g);loss[loss<.001]=0.
    time=np.where(i>=0,seconds[i],0.)+np.where(j>=0,seconds[j],0.)
    excluded=(pred[None,:,0]<x[:,None,0])|(pred[None,:,1]>x[:,None,1])
    return dict(first=i,second=j,selected=chosen,gain=g,best=best,gap=loss,checks=(i>=0).astype(int)+(j>=0),win1=success,win2=second_ok,seconds=time,
                rescued=second_ok&excluded[idx,j],extra=(j>=0)&success,failed=(chosen<0)&(best>.001))
