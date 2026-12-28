"""Source hair grouping and continuous weights for the native 16-transform rig."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from importer import require, sample

def _parts(f,tags,options):
    groups=getattr(tags,'parts',())
    roles=options.get('parts',{})
    paint=options.get('paint',{})
    require(isinstance(roles,dict) and isinstance(paint,dict)
            and set(paint)<= {'hair','skin'},'请重新选择发束分组')
    # 0 = auto, +1 = selected hair, -1 = selected non-hair
    force=np.zeros(len(f),np.int8)
    for idx,role in roles.items():
        require(isinstance(idx,str) and idx.isascii() and idx.isdigit() and len(idx)<9
                and int(idx)<len(groups) and role in ('hair','skin'),'模型部件已改变，请重新选择')
        group=groups[int(idx)]
        start=group['start']
        force[start:start+group['faces']]=1 if role=='hair' else -1
    marks=np.zeros(len(f),np.int8)
    for role,label in [('hair',1),('skin',-1)]:
        values=paint.get(role,[])
        require(isinstance(values,list) and len(values)<=len(f),'请检查发束笔刷范围')
        if not values:continue
        ids=np.asarray(values)
        require(ids.ndim==1 and ids.dtype.kind in ('i','u') and ids.min()>=0
                and ids.max()<len(f) and (marks[ids]==0).all(),'涂选区域越界或互相冲突，请重新涂选')
        marks[ids]=label
    force[marks!=0]=marks[marks!=0]
    return force

def select(A,f,T,tags,o,warnings):
    from geometry import R
    from lockgroups import refine
    force=_parts(f,tags,o)
    tagged=np.asarray(tags,dtype=bool)
    named=tagged.any() and not tagged.all()
    if named:
        pick=tagged.copy()
        # A labelled material is explicit evidence. Do not promote black
        # clothing or the dark areas of a different named material.
        for part in getattr(tags,'parts',()):
            if not part.get('tag') and not part.get('skin') and part.get('alpha'):
                a=part['start'];b=a+part['faces']
                v=A[f[a:b],:3].mean(1)
                if (v[:,1]>.9).mean()>.05 and np.ptp(v[:,1])>.6:
                    pick[a:b]=True
                    warnings.append('含未标名的透明发片候选，请检查部件分色。')
    else:
        # The pose is already in native bust coordinates. Use the crown and
        # the front cheeks to check whether a dark-hair rule is appropriate.
        c=A[f].mean(1);x,y,z=c[:,:3].T
        rgb=sample(T,c[:,6:]).astype(float);d=abs(x)
        rad=np.median(np.hypot(R[:,0],R[:,2]+.045))
        crown=(y>np.quantile(y,.94))&(d<rad*1.8)
        face=(z>rad*1.38)&(d<rad*.95)&(y>rad*.12)&(y<rad*1.05)
        zone=(z<-.2)|((d>.52)&(z<.60))|(y>1.08)|((d>.26)&(y<-.32)&(z>.06))|((y>.81)&(d>.34))
        zone&=(d<1.04)&(y> -1.45)
        zone&=~((y<-.65)&(z>-.58)&(z<.18))
        zone&=~((y<-.8)&(z>.08)&(d>.68))
        zone&=~((y<-.35)&(z<.08)&(z>-.48)&(d<.52))
        colour=rgb[:,0]<116
        if crown.sum()>12 and face.sum()>12:
            root=np.median(rgb[crown],0)
            skin=np.median(rgb[face],0)
            delta=skin-root
            contrast=np.linalg.norm(delta)
            if contrast<42:
                # A few dark ear or eyelash pixels must not turn a bald
                # head (or a white scan) into dynamic hair.
                colour[:]=False
                warnings.append('颅顶与脸颊颜色接近，无法可靠区分头发。请指定部件或涂选，无头发请用光头模式。')
            elif skin[0]<160 or root[0]>86:
                # Classify along the measured skin-to-hair colour axis so that
                # pale, coloured and dark-complexion assets are not inverted.
                pos=(rgb-root)@delta/contrast**2
                colour=(pos<.46)&(np.linalg.norm(rgb-root,axis=1)<max(.8*contrast,62))
                warnings.append('已按颅顶和脸颊的相对颜色推断头发，请检查发际线与衣领。')
        pick=zone&colour
        if not pick[crown].any() and crown.any():
            pick[:]=False
        # Only invoke the island repair where the inferred locks actually
        # cross into the neck, regardless of the former length preset.
        if np.any(pick & (y<R[:,1].min())):
            reaches=pick.copy()
            prune(A,f,reaches,np.zeros_like(pick))
            if np.any(reaches & (y<R[:,1].min())):
                pick=refine(A,f,T,pick,o['kind'])
                from front_merge import complete
                complete(A,f,T,pick,o,force,warnings)
    pick[force!=0]=force[force!=0]>0
    explicit=(force>0)|((tagged & (force==0)) if named else False)
    return pick,explicit

def _components(A,faces):
    ids=np.unique(faces)
    q,inv=np.unique(A[ids,:3].round(6),axis=0,return_inverse=True)
    local=np.empty(len(A),np.int32)
    local[ids]=inv.ravel()
    t=local[faces]
    i=t.ravel();j=np.roll(t,1,axis=1).ravel()
    graph=coo_matrix((np.ones(len(i),np.uint8),(i,j)),shape=(len(q),)*2)
    labels=connected_components(graph,directed=False)[1]
    return labels[t[:,0]]

def prune(A,f,mask,explicit):
    """Remove automatic noise only. Painted islands, including loose tips, win."""
    if not mask.any():return
    labels=_components(A,f[mask])
    use=(np.bincount(labels)[labels]>=20)&np.isin(labels,np.unique(labels[A[f[mask],1].mean(1)>-.32]))
    mask[mask]=use | explicit[mask]

def _lengths(p,t,fixed,radius,base):
    from geometry import smooth, angle
    # Weld spatial UV copies strictly for distances and weights. The exported
    # index/UV stream keeps all source splits. Dijkstra follows surface length.
    q,ix=np.unique(p.round(6),axis=0,return_inverse=True);ix=ix.ravel()
    tt=ix[t];i=tt.ravel();j=np.roll(tt,1,axis=1).ravel()
    edges=np.unique(np.sort(np.column_stack([i,j]),axis=1),axis=0)
    graph=coo_matrix((np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1),edges.T),shape=(len(q),)*2).tocsr()
    count,labels=connected_components(graph,directed=False)
    y=q[:,1]
    floor=np.full(count,np.inf);peak=np.full(count,-np.inf)
    np.minimum.at(floor,labels,y);np.maximum.at(peak,labels,y)
    # Actual high contacts estimate the roots. Detached strips use a small
    # band at their local top rather than the top of the entire character.
    roots=np.zeros(len(q),bool);roots[ix[fixed]]=True
    roots &= y>=np.maximum(base+.9*radius,peak[labels]-(peak-floor)[labels]*.67)
    high=peak[labels]-.12*np.minimum(peak-floor,2*radius)[labels]
    needs=(np.bincount(labels[roots],minlength=count)==0)[labels]
    roots|=(y>=high)&(needs|(y>base+3.0*radius))
    dist=dijkstra(graph,directed=False,indices=np.flatnonzero(roots),min_only=True)
    require(np.isfinite(dist).all(),'发束表面没有连续的发根，请检查部件分组')
    # Estimate local tips in overlapping angular sectors of each component.
    # Components with the same projection (e.g. bangs and long side locks)
    # still get independent lengths. Interpolation removes preset boundaries.
    bins=20
    phase=angle(q)*bins/(2*np.pi)
    keys=labels*bins+np.floor(phase).astype(int)%bins
    order=np.argsort(keys);key,first,n=np.unique(keys[order],return_index=True,return_counts=True)
    qi=np.zeros(count*bins);bottom=np.zeros(count*bins)
    # Quantiles by bin via sorted pairs avoid surface outliers and O(K*N) scans.
    order=np.lexsort((dist,keys))
    qi[key]=dist[order[first+np.floor(.95*(n-1)).astype(int)]]
    order=np.lexsort((y,keys))
    bottom[key]=y[order[first+np.floor(.025*(n-1)).astype(int)]]
    valid=np.zeros(count*bins);valid[key]=1.
    def local(table):
        total=np.zeros(len(q));weights=np.zeros(len(q))
        for delta in [-1,0,1]:
            block=labels*bins+((keys+delta)%bins)
            w=np.maximum(0,1.5-np.abs((phase%1)-.5-delta))**2*valid[block]
            total+=table[block]*w;weights+=w
        return (total/np.maximum(weights,1.e-9))[ix]
    reach=local(qi)
    end=local(bottom)
    chain=dist[ix]
    extent=smooth((base-end-.30*radius)/(1.8*radius))
    progress=np.clip(chain/np.maximum(reach,.9*radius),0,1)
    return chain,extent,progress,count,reach

def bind(A,f,mask,o,stats):
    from geometry import R,compact,smooth
    if not mask.any():return None
    a,t=compact(A,f[mask]);p=a[:,:3].copy()
    if not (o.get('capture')=='force' and o.get('trimHair')):
        require(len(p)<180000,'动态头发超过 18 万顶点，请先对头发减面')
    require((~mask).any(),'全部面片都被选为头发，请为面部和颈部保留皮肤。')
    other=A[np.unique(f[~mask]),:3]
    fixed=cKDTree(other).query(p)[0]<1e-6
    radius=np.median(np.hypot(R[:,0],R[:,2]+.045))
    hold=float(o.get('rootHold',.5));strength=float(o.get('strength',1.))
    require(0<=hold<=1 and 0<=strength<=1.5,'发根或动态参数超出范围')
    if o.get('capture')=='force':
        # Retain complete selected locks unless same-plane trim was requested.
        # Shoulder clearance is resolved after the final fit in capture.join.
        from fringe import bind_capture
        a,t,wt,i=bind_capture(a,t,fixed,o,stats)
        p=a[:,:3].copy()
        return p,t,a[:,6:],a[:,3:6],wt,i,np.arange(len(p))
    chain,extent,progress,count,reach=_lengths(p,t,fixed,radius,R[:,1].mean())
    x,y,z=p.T.copy()
    # Native rig-space falloff is blended continuously from the local strand
    # length. Contacts and roots are always fixed, even at maximum strength.
    start=.58-.36*extent+(.5-hold)*radius
    amp=(.76+.24*extent)*smooth((start-y)/(.88-.1*extent))
    amp*=.8+.2*smooth(progress)
    amp*=smooth(chain/((.12+.6*hold)*radius))
    if fixed.any():amp*=smooth(cKDTree(p[fixed]).query(p)[0]/((.16+.36*hold)*radius))
    amp[fixed]=0.
    amp=np.clip(amp*strength,0,1)
    # Keep the established allowance for the shoulders on low hair only.
    amt=amp*smooth((-y-.25)/.96)
    p[:,2]+=amt*(-.155+.43*smooth((z+.09)/.22));p[:,0]+=amt*np.sign(x)*.065
    side=smooth((z+.48)/.48);wing=smooth((abs(x)-.08)/.77)
    W=np.zeros((len(p),16));W[:,15]=1-amp
    def tip(lo,hi):return .80*smooth((lo+(hi-lo)*extent-y)/.65)+.2*smooth((progress-.45)/.55)
    front,back,center=tip(.21,-.26),tip(.16,-.84),tip(.12,-.91)
    for sign,pair,rear in [(x<0,(11,10),(5,4)),(x>=0,(2,1),(8,7))]:
        for ids,val,u in [(pair,side,front),(rear,(1-side)*wing,back)]:
            W[:,ids[0]]=sign*amp*val*(1-u);W[:,ids[1]]=sign*amp*val*u
    W[:,14]=amp*(1-side)*(1-wing)*(1-center);W[:,13]=amp*(1-side)*(1-wing)*center
    i=np.argsort(-W,axis=1)[:,:4];wt=np.take_along_axis(W,i,axis=1);wt/=wt.sum(1)[:,None]
    assert np.isfinite(wt).all() and np.allclose(wt.sum(1),1) and (wt>=0).all()
    if strength>0 and len(t)>2:
        import physics24
        # Only the head above the native collar is an obstacle for free front locks.
        skin=f[~mask];skin=skin[A[skin,1].max(1)>R[:,1].min()]
        if len(skin) and (abs(p[:,0]-np.median(A[skin,0]))<.2*np.ptp(A[skin,0])).sum()>=3:
            wt,i,stats['crown']=physics24.refine(p,t,wt,i,A[:,:3],skin,hold=hold,strength=strength)
            wt[fixed]=[1,0,0,0];i[fixed]=[15,0,0,0]
            amp=1.-np.where(i==15,wt,0.).sum(1)
        else:stats['warnings'].append('颅顶覆盖不足，已保留基础发束绑定。')
    stats.update(components=int(count),vertices=len(p),dynamic=int(np.count_nonzero(amp>.05)),
                 fixed=int(fixed.sum()),length95=float(np.quantile(reach,.95)))
    if np.ptp(y)>9*radius:stats['warnings'].append('发束超出原生后发骨架的常用长度，请实机检查发尾和肩部碰撞。')
    if strength>0 and not np.any(amp>.05):stats['warnings'].append('未找到明显的自由发尾，请核对发束分色和固定范围。')
    return p,t,a[:,6:],a[:,3:6],wt,i,np.arange(len(p))


