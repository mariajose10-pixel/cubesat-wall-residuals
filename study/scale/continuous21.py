"""Area integration of a fixed list following Supplementary Section S6. T was scored separately on its original grids."""
import numpy as np,math
def below(a,b,c,d,z):
    lo=min(b,max(a,z/d));hi=min(b,max(a,z/c))
    return (lo-a)*(d-c)+(z*math.log(hi/lo)-c*(hi-lo) if hi>lo else 0.)
def partition(p,y,g):
    u=np.unique(np.clip(np.r_[.88,.92,p[:,0],y[:,0]],.88,.92))
    v=np.unique(np.clip(np.r_[1.25,1.75,p[:,1],y[:,1]],1.25,1.75))
    products=sorted({p[i,0]*p[j,1] for i,j in zip(*np.where(np.round(g[:,None],3)==np.round(g[None,:],3))) if i!=j})
    weights=[];points=[]
    for a,b in zip(u,u[1:]):
        for c,d in zip(v,v[1:]):
            cuts=[a*c]+[z for z in products if a*c<z<b*d]+[b*d]
            for l,h in zip(cuts,cuts[1:]):
                area=below(a,b,c,d,h)-below(a,b,c,d,l)
                assert area>-1e-13
                if area<1e-14:continue
                z=(l+h)*.5
                t=(max(a,z/d)+min(b,z/c))*.5
                assert a<t<b and c<z/t<d
                weights.append(area);points.append([t,z/t])
    assert abs(sum(weights)-.02)<2.e-11
    return np.array(points),np.array(weights)/sum(weights)
