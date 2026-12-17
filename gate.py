from forecast import *
from collections import defaultdict
def candidates(src,x,y,t):
    phi=lambda v:v[:,:1]*cols(v)
    sx=src['X'];sy=src['Y']
    beta=ridge(phi(sx),sy,ALPHA)
    g=lambda z:gp(sx,sy,z,ALPHA)
    return dict(full=np.zeros((len(t),2)),**analytical(x,y,t),
        ridge=phi(t)@(beta+ridge(phi(x),y-phi(x)@beta)),
        gp=g(t)+gp(x,y-g(x),t),
        neural=predict(src['base'],x,y,t))
def run(data):

    score=defaultdict(list)
    for row in source_diagnostics(data['3U']):
        if row['method'] in ('full','gp','ridge','neural'):
            score[row['method']].append(np.abs([row['log_error_f_pct'],row['log_error_R_pct']]))
    priors={key:np.mean(score[key],axis=0) for key in ('full','ridge','gp','neural')}
    src=train(data['3U'],[])
    out=[];all_weights=[]
    for s in SIZES:
        x,raw,A,y,d=tables(data[s]);t=x[6:]
        for n in range(7):
            for subset in itertools.combinations(range(6),n):
                ids=list(subset);mask='-'.join(data[s][i+1]['name'] for i in ids) or 'none'
                estimates=candidates(src,x[ids],y[ids],t)
                if n<3:scores=priors
                else:
                    scores=defaultdict(list)
                    for leave in ids:
                        train_ids=[i for i in ids if i!=leave]
                        vals=candidates(src,x[train_ids],y[train_ids],x[[leave]])
                        for k,v in vals.items():scores[k].append(100*np.abs((v[0]-y[leave])*SCALE))
                    scores={k:np.mean(v,axis=0) for k,v in scores.items()}
                for method in ['selectPlain','selectNN','selectF']:
                    pool=[k for k in scores if k!='neural' or method=='selectNN']
                    chosen=['neural','full'] if method=='selectF' else [min(pool,key=lambda k:scores[k][j]) for j in range(2)]
                    all_weights.append(dict(size=s,n=n,cal=mask,method=method,f_model=chosen[0],R_model=chosen[1],
                        cv_f=scores[chosen[0]][0],cv_R=scores[chosen[1]][1],score_source='3U' if n<3 else 'local'))
                    z=np.column_stack([estimates[k][:,j] for j,k in enumerate(chosen)])
                    for r,v in zip(data[s][7:],A[6:]*np.exp(z*SCALE)):
                        out.append(dict(size=s,n=n,cal=mask,method=method,name=r['name'],f_Hz=v[0],R=v[1]))
    return out,all_weights
