"""Grow the MATERIAL mask from the current model. Motion still belongs to fringe.
All coordinates are registered, measurements below are in units of the face crop.
No writes to A, f, T, selection, guide or user marks.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from front24 import sample

def visible_alpha(alpha,uv):
    # A single-channel image gives a 1-D vector per remap batch. Joining
    # vectors by length also supports a partial last batch on a large GLB.
    if alpha is None:return np.ones(len(uv),bool)
    return np.concatenate([sample(alpha,uv[k:k+12000]).ravel()
                           for k in range(0,len(uv),12000)])>=32


def _edges(A,f,scale):
    # Position-weld only for the adjacency query. Do not cut across a corner
    # contact, overlapping sheets or a non-manifold fan. UV seams survive.
    q=np.rint(A[:,:3]/(scale*1.e-6)).astype(np.int64)
    _,ix=np.unique(q,axis=0,return_inverse=True)
    v=ix.ravel()[f].astype(np.int64)
    a=v.ravel(); b=np.roll(v,-1,axis=1).ravel()
    k=np.minimum(a,b)*len(A)+np.maximum(a,b)
    idx=np.argsort(k,kind='stable')
    key=k[idx]
    ok=(key[1:]==key[:-1]) & np.r_[True,key[1:-1]!=key[:-2]] & np.r_[key[1:-1]!=key[2:],True]
    i=idx[:-1][ok]; j=idx[1:][ok]
    good=(a[i]!=b[i])&(i//3!=j//3)
    return i[good]//3,j[good]//3

def match(rgb,root,skin,spread):
    """Signed colour distance and perpendicular error along the hair-to-skin axis."""
    axis=skin-root
    length=max(1.,np.linalg.norm(axis))
    delta=rgb-root
    ratio=(delta@axis)/length**2
    error=np.linalg.norm(delta-ratio[...,None]*axis,axis=-1)
    return np.maximum.reduce([ratio, -.65*ratio,
        (error-spread)/(.38*length), (np.linalg.norm(delta,axis=-1)-spread)/length])

def infer(A,f,T,tags,o,base,work=None):
    from hairguard26 import protect
    from landmarks import frame
    from geometry import height
    from strand import _parts
    force=_parts(f,tags,o)
    empty=np.zeros(len(f),bool)
    report=dict(base=int(base.sum()),added=0,connected=0,detached=0,manual=int((force>0).sum()))
    def skip(reason):
        report['reason']=reason
        return empty,report
    if not base.any() or base.all():return skip('no-reference')
    try:center,width=frame(A[:,:3])
    except ValueError:return skip('unregistered')
    # Calibrate from visible seed texels and the two cheeks. A changed brush
    # can seed a colour on an otherwise unlabelled mesh. Never learn from eyes.
    c=A[f].mean(1)
    xyz=(c[:,:3]-center)/width
    x,y,z=xyz.T
    d=abs(x)
    below=(A[:,1]-height(A,o))/width
    upper=below[f].min(1)>.008
    opaque=getattr(tags,'alpha',None)
    visible=visible_alpha(opaque,c[:,6:])
    cheek=(~base)&visible&(d>.067)&(d<.234)&(y>-.103)&(y<.064)&(z>-.25)
    anatomical=(y>-.14)&(y<.81)&(d<.74)&(z>-.76)
    seeds=base&visible&anatomical&upper
    if cheek.sum()<12 or seeds.sum()<3:return skip('insufficient-evidence')
    color=sample(T,c[:,6:]).astype(float)
    skin=np.median(color[cheek],axis=0)
    hair=color[seeds]
    root=np.median(hair,axis=0)
    contrast=np.linalg.norm(skin-root)
    dispersion=np.median(np.linalg.norm(hair-root,axis=1))
    report.update(contrast=round(float(contrast),2))
    if contrast<max(36.,2.3*dispersion):return skip('low-contrast')
    spread=np.clip(1.45*dispersion,.032*contrast,.145*contrast)
    protected,guard=protect(A,f,T,o)
    report['guard']=guard
    # Exclude named non-hair parts, deliberate manual boundaries, the entire
    # cut neighbourhood and lower face. Regions nearer the midline must be higher.
    deny=protected|(force!=0)|~upper|~visible
    for part in getattr(tags,'parts',()):
        if part.get('skin'):
            start=part['start']; deny[start:start+part['faces']]=True
    zone=(~base)&(~deny)&anatomical&((y>.072)|((d>.226)&(y>-.116)))
    zone&=(z>-.58)|(y>.14)
    score=match(color,root,skin,spread)
    ids=np.flatnonzero(zone&(score<.62))
    if not len(ids):return skip('no-candidates')
    # Four independent barycentric texture probes reject a triangle spanning
    # a sharp skin/strand boundary. A UV seam is not a barrier if both sides match.
    uv=A[f[ids],6:]*.72+c[ids,None,6:]*.28
    probes=sample(T,uv.reshape(-1,2)).reshape(-1,3,3).astype(float)
    votes=np.column_stack((score[ids],match(probes,root,skin,spread)))
    strong=empty.copy(); loose=empty.copy()
    strong[ids]=(votes.max(1)<.50)&(np.median(votes,axis=1)<.31)&(score[ids]<.36)
    loose[ids]=(votes.max(1)<.62)&(np.median(votes,axis=1)<.39)&(score[ids]<.42)
    if not strong.any():return skip('mixed-only')
    strong&=loose
    # Walk face adjacency, seeded only by material-compatible hair edges.
    # Weak highlights are allowed for one ring after growth, never as bridges.
    i,j=_edges(A,f,width)
    u,v=np.r_[i,j],np.r_[j,i]
    # An isolated dark brow can already be part of the incoming mask.
    # Never expand a feature-dominated island into the unprotected outer
    # tail, even when old hair assignment made that brow completely rigid.
    seen=base&visible
    same=seen[i]&seen[j]
    graph=coo_matrix((np.ones(same.sum(),np.uint8),(i[same],j[same])),shape=(len(f),)*2)
    groups,part=connected_components(graph,directed=False)
    total=np.bincount(part[seen],minlength=groups)
    face=np.bincount(part[seen&protected],minlength=groups)
    suspect=(face>0)&(face>=.20*total)
    seed=seeds&(score<.46)&~suspect[part]
    report['excludedSeeds']=int(np.count_nonzero(seeds&suspect[part]))
    if not seed.any():return skip('feature-island')
    contact=empty.copy()
    edge=seed[u]&loose[v]
    contact[v[edge]]=True
    take=strong[u]&strong[v]
    mat=coo_matrix((np.ones(take.sum(),np.uint8),(u[take],v[take])),shape=(len(f),)*2)
    n,lab=connected_components(mat,directed=False)
    linked=strong&np.isin(lab,lab[strong&contact])
    found=linked.copy()
    # Disconnected cards need repeated support along their length, a similar
    # local colour and an actual high root. Never jump through a painted gap.
    rest=np.flatnonzero(strong&~linked)
    if len(rest) and seed.sum()>=6:
        ref=np.flatnonzero(seed|linked)
        dist,near=cKDTree(xyz[ref]).query(xyz[rest],k=3)
        spacing=np.linalg.norm(A[f[ref,1],:3]-A[f[ref,0],:3],axis=1)/width
        reach=np.clip(2.2*np.median(spacing),.012,.043)
        same=np.linalg.norm(color[ref[near]]-color[rest,None],axis=2)<max(spread*2,.19*contrast)
        support=(((dist<reach)&same).sum(1)>=2)&(dist[:,0]<.72*reach)
        size=np.bincount(lab[rest],minlength=n)
        hit=np.bincount(lab[rest[support]],minlength=n)
        high=np.full(n,-np.inf);low=np.full(n,np.inf)
        np.maximum.at(high,lab[rest],y[rest]);np.minimum.at(low,lab[rest],y[rest])
        safe=(size>=5)&(hit>=np.maximum(3,.22*size))&(high>.108)&((high-low)>.021)
        # A barrier marked by the user must not be traversed by proximity.
        safe[lab[v[force[u]<0]]]=False
        found[rest]=safe[lab[rest]]
    detached=found&~linked
    # One non-propagating highlight ring, with support on two distinct edges.
    adj=np.bincount(v[found[u]|seed[u]],minlength=len(f))
    add=found|(loose&(adj>=2))|(strong&contact)
    if not add.any():return skip('no-support')
    assert not (add&(base|deny)).any()
    if (base|add).all() or len(np.unique(f[base|add]))>=180000:return skip('capacity')
    report.update(added=int(add.sum()),connected=int((add&~detached).sum()),
                  detached=int(detached.sum()),protected=int(protected.sum()))
    if work is not None:
        border=empty.copy()
        border[v[add[u]]]=True
        border&=zone&~add
        # Only transition texels on a remaining, genuinely mixed face. Entire
        # skin polygons, explicit exclusions and dark unconnected areas stay intact.
        mixed=empty.copy()
        mixed[ids]=(votes.min(1)<.30)&(votes.max(1)>.46)
        work.update(border=border&mixed,detached=detached,edges=(u,v),root=root,skin=skin,spread=spread)
    return add,report
