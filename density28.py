"""Conservative hair-only reduction for an over-budget selection.
Never modifies the source array. Fail closed if the protected budget cannot fit.
"""
import numpy as np
from scipy.sparse import csr_matrix

LIMIT=400000
FAIL='发束超过 40 万顶点，保护接触点、边缘和 UV 后仍超限。请移出衣物等非发束，或仅对头发减面。'

def length(x):return np.sqrt(np.einsum('ij,ij->i',x,x))
def area(a,b):return a[:,0]*b[:,1]-a[:,1]*b[:,0]

def reduce_hair(a,t,fixed,signed,radius,stats,limit=LIMIT):
    from geometry import require
    if len(a)<=limit:return a,t,fixed,signed
    before=len(a);faces=len(t)
    require(before<=limit*1.65 and len(t)<=4*limit,FAIL)
    guard=fixed|(abs(signed)<.065*radius)
    # Protect chart seams, split shading normals and overlapping shells.
    _,inv,count=np.unique(a[:,:3].round(6),axis=0,return_inverse=True,return_counts=True)
    guard|=count[inv.ravel()]>1
    del inv,count
    for turn in range(5):
        if len(a)<=limit:break
        n=len(a)
        # Directed manifold adjacency and vertex links.
        v=t.ravel();u=np.roll(t,-1,1).ravel()
        links=csr_matrix((np.ones(len(v),np.int32),(v,u)),shape=(n,n))
        irregular=(links!=links.T).tocoo()
        guard[irregular.row]=True
        guard[np.flatnonzero(np.diff(links.indptr)<4)]=True
        if (links.data!=1).any():guard[links.indices[links.data!=1]]=True
        # Pick short edges of stable, nearly flat patches. The one-ring
        # exclusion below keeps simultaneous collapses independent.
        valid=~(guard[v]|guard[u])&(signed[v]*signed[u]>0)
        ii=np.flatnonzero(valid)
        if not len(ii):break
        delta=length(a[v[ii],:3]-a[u[ii],:3])
        test=(delta>radius*1e-7)&(delta<radius*.021)&(length(a[v[ii],3:6]-a[u[ii],3:6])<.055)
        ids=ii[test][np.argsort(delta[test],kind='stable')]
        if not len(ids):break
        free=~guard
        pairs=[]
        # No source index is used as a locator or a model identifier.
        for i in ids:
            x,y=v[i],u[i]
            if not (free[x] and free[y]):continue
            nx=links.indices[links.indptr[x]:links.indptr[x+1]]
            ny=links.indices[links.indptr[y]:links.indptr[y+1]]
            if len(set(nx).intersection(ny))!=2:continue
            pairs.append((x,y))
            free[nx]=False;free[ny]=False
            if len(pairs)>max(256,3*(n-limit)):break
        if not pairs:break
        src,dst=np.asarray(pairs).T
        target=np.arange(n);target[src]=dst
        rows=np.flatnonzero(v!=target[v])
        x,y,z=v[rows],u[rows],np.roll(t,1,1).ravel()[rows]
        w=target[x]
        keep=(w!=y)&(w!=z)
        x,y,z,w=(i[keep] for i in (x,y,z,w))
        X,Y,Z,W=(a[i] for i in (x,y,z,w))
        # The new local chart must interpolate the removed sample within
        # a small fraction of a texel. Also test each retained triangle in 3D.
        a0,b0=(Y-X)[:,:3],(Z-X)[:,:3]
        A,B,C=(Y-W)[:,:3],(Z-W)[:,:3],(X-W)[:,:3]
        normal=np.cross(A,B);prior=np.cross(a0,b0)
        denom=np.maximum(length(normal)**2,1e-35)
        dot=lambda a,b:np.einsum('ij,ij->i',a,b)
        ok=(dot(normal,prior)>.9995*length(normal)*length(prior))&(length(normal)>.28*length(prior))
        ok&=abs(dot(C,normal))<.00022*radius*np.sqrt(denom)
        l=dot(np.cross(C,B),normal)/denom;r=dot(np.cross(A,C),normal)/denom
        uv=W[:,6:]+l[:,None]*(Y-W)[:,6:]+r[:,None]*(Z-W)[:,6:]
        ok&=length(uv-X[:,6:])<.00006
        ok&=area((Y-X)[:,6:],(Z-X)[:,6:])*area((Y-W)[:,6:],(Z-W)[:,6:])>0
        reject=np.zeros(n,bool);reject[x[~ok]]=True
        choose=np.flatnonzero(~reject[src])[:n-limit]
        if not len(choose):break
        target=np.arange(n);target[src[choose]]=dst[choose]
        t=target[t]
        t=t[(t!=np.roll(t,1,1)).all(1)]
        guard[dst[choose]]=True
        use,new=np.unique(t,return_inverse=True)
        require(n-len(use)==len(choose),FAIL)
        a,fixed,signed,guard=a[use],fixed[use],signed[use],guard[use]
        t=new.reshape(-1,3)
    require(len(a)<=limit and faces-len(t)==2*(before-len(a)),FAIL)
    stats['reduction28']=dict(original=before,remaining=len(a),removed=before-len(a))
    stats['warnings'].append('仅对超限发束内部减面，保留 %d 个顶点，请检查发丝边缘。'%len(a))
    return a,t,fixed,signed
