"""Material continuity for automatic additions, independent of animation."""
import cv2
import numpy as np
from hair26 import match

import hashlib,json
from PIL import Image


def load(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)


def save(path,record):
    path.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2),'utf8')


def lookup(keys,triangles):
    # Preserve winding. Require exactly one match in the actual solver output.
    def rows(t):return np.ascontiguousarray(t,np.int64).view('V24').ravel()
    a,b=rows(keys),rows(triangles)
    order=np.argsort(b)
    first=np.searchsorted(b[order],a)
    count=np.searchsorted(b[order],a,side='right')-first
    return np.where(count==1,order[np.minimum(first,len(b)-1)],-1)


def without(mesh,band,indices):
    keep=np.ones(len(mesh['t']),bool);keep[indices]=False
    first=int(band['firstFace']);end=first+int(band['faceCount'])
    assert keep[first:end].all() and not mesh['group'][indices].any()
    ref=mesh['t'][first:end]
    band['firstFace']=np.array(keep[:first].sum())
    mesh['t']=mesh['t'][keep]
    mesh['group']=mesh['group'][keep]
    start=int(band['firstFace'])
    assert np.array_equal(ref,mesh['t'][start:start+len(ref)])


def append_fixed(A,f,base,add,locks,shift,trim):
    # Keep every M2.5 vertex, including fitted tips and the interpolated
    # section. Only insert previously unreferenced rigid source vertices.
    from physics24 import ROOT
    p,t,uv,n,w,b,_=locks
    prior=np.unique(f[base]) if not trim else np.empty(0,int)
    src=np.union1d(prior,np.unique(f[add]))
    index=np.r_[np.searchsorted(src,prior),np.arange(len(src),len(src)+len(p)-len(prior))]
    size=len(src)+len(p)-len(prior)
    if size>=180000:return
    new_faces=np.searchsorted(src,f[add])
    new_t=np.vstack([index[t],new_faces])
    def merged(old,extra):
        out=np.empty((size,old.shape[1]),dtype=old.dtype)
        out[:len(src)]=extra
        out[index]=old
        assert np.array_equal(out[index],old)
        return out
    x=merged(p,A[src,:3]+shift)
    if not np.allclose(x[new_faces],A[f[add],:3]+shift,rtol=0,atol=1.e-9):return
    new_w=merged(w,[1,0,0,0]);new_b=merged(b,[ROOT,0,0,0])
    assert np.all((new_w*(new_b!=ROOT))[new_faces]==0)
    return (x,new_t,merged(uv,A[src,6:]),merged(n,A[src,3:6]),new_w,new_b,np.arange(size))


def route(stage,A,f,T,tags,o,base,locks,stats,meta,params,face,shading):
    """Route only intact, truly stationary triangles after all original solves.
    Keep vertex IDs, neck rows, source mappings and every D5 frame unchanged.
    The head index buffers no longer draw the triangles moved into the hair.
    """
    from hair26 import infer
    import d5
    import copy
    info=copy.deepcopy(stats)
    work={}
    extra,report=infer(A,f,T,tags,o,base,work)
    info['completion26']=report
    def keep(reason):
        report.update(added=0,connected=0,detached=0,reason=reason)
        if reason in ('unregistered','low-contrast','insufficient-evidence','capacity','binding'):
            info['warnings'].append('补全依据不足或接近发束上限，已保留原分组。可用原笔刷修正。')
        return base,locks,info,None
    if not extra.any():return keep(report['reason'])
    neutral=load(stage/'A.npz')
    vm=load(stage/'vertex_map.npz')
    # Source identity comes only from the current GLB and this cut replay.
    rigid=np.flatnonzero((vm['region']==0)&(vm['origin']==0))
    local=np.full(len(A),-1,int)
    local[vm['src'][rigid,0]]=rigid
    ids=np.flatnonzero(extra)
    tri=local[f[ids]]
    j=lookup(tri,neutral['t'])
    safe=(tri>=0).all(1)&(j>=0)
    driven=None
    if o['drive']:
        driven=load(stage/'drive/A.npz')
        drive_t=driven['t']
        frames=load(stage/'drive/generic.npz')
    else:
        # A static model remains usable even if no expression solve exists.
        try:drive_t,frames=d5.build(stage,o,{},support_only=True)
        except (ValueError,ArithmeticError,IndexError,RuntimeError):
            drive_t=frames=None
            report['staticVeto']='geometry-only'
    if frames is not None:
        k=lookup(tri,drive_t)
        moving=np.zeros(len(neutral['p']),bool)
        for delta in frames.values():moving|=(delta[:len(moving)]!=0).any(1)
        # Also protect every UV copy of a mobile edge.
        if moving.any():
            from scipy.spatial import cKDTree
            moving|=cKDTree(neutral['p'][moving]).query(neutral['p'],distance_upper_bound=1.e-5)[0]<1.e-5
        safe&=(k>=0)&~moving[tri].any(1)
        report['motionFrames']=len(frames)
    report['vetoed']=int((~safe).sum())
    if not safe.any():return keep('protected')
    add=np.zeros(len(f),bool)
    add[ids[safe]]=True
    if add.sum()!=len(np.unique(j[safe])):return keep('ambiguous')
    updated=base|add
    merged=append_fixed(A,f,base,add,locks,np.asarray(meta['fitTranslation']),o.get('trimHair'))
    if merged is None:return keep('binding')
    reference=locks[2][locks[1]].mean(1)
    np.save(stage/'hair_reference26.npy',reference,allow_pickle=False)
    # No face is drawn twice. Unused static rows remain indexed by the source
    # map so that all facial and collar vertex numbers stay exactly as solved.
    def reroute(path,mesh,indices):
        band=load(path/'native_band.npz')
        without(mesh,band,indices)
        np.savez(path/'A.npz',**mesh)
        np.savez(path/'native_band.npz',**band)
    reroute(stage,neutral,j[safe])
    if driven is not None:
        assert len(np.unique(k[safe]))==int(add.sum())
        reroute(stage/'drive',driven,k[safe])
        path=stage/'drive/d5.json'
        rec=json.loads(path.read_bytes())
        from scipy.spatial import cKDTree
        mapping=load(stage/'drive/d5map.npz')
        shared=np.flatnonzero(cKDTree(merged[0]).query(neutral['p'])[0]<rec['width']*2.e-6)
        assert np.isin(mapping['shared'],shared).all()
        mapping['shared']=shared
        mapping['guard']=np.union1d(mapping['guard'],shared)
        assert not any(move[mapping['guard']].any() for move in frames.values())
        np.savez(stage/'drive/d5map.npz',**mapping)
        rec.update(guarded=len(mapping['guard']),hairContacts=len(shared))
        meta['driveTri']=rec['triangles']=len(driven['t'])
        save(path,rec)
    np.savez(stage/'locks.npz',*merged)
    report.update(added=int(add.sum()),connected=int((add&~work['detached']).sum()),
                  detached=int((add&work['detached']).sum()))
    u,v=work['edges']
    work['border']&=np.bincount(v[add[u]],minlength=len(f))>0
    report.update(transitionFaces=int(work['border'].sum()))
    # Apply narrow texture compensation after D5 sampling, without replacing
    # any of its mouth lining or ocular charts in the other atlas quadrants.
    pixels=feather(face,A,f,T,tags,updated,work)
    if pixels:
        path=stage/'face.png'
        with Image.open(path) as tex:
            tex.paste(Image.fromarray(face),(0,0))
            tex.save(stage/'tinted26.png',compress_level=1)
        (stage/'tinted26.png').replace(path)
    shading['hair26']=dict(report,transitionTexels=pixels)
    save(stage/'shading.json',shading)
    count=len(merged[0])-len(locks[0])
    info.update(vertices=len(merged[0]),faces=int(updated.sum()),fixed=info['fixed']+count)
    fringe=info['fringe']
    fringe.update(upper=fringe['upper']+count,pinned=fringe['pinned']+count,faces=len(merged[1]),
                  originalFaces=int(updated.sum()),originalVertices=len(np.unique(f[updated])))
    meta['tri']=len(neutral['t'])
    meta['capture'].update(hair=int(updated.sum()),whole=meta['capture']['whole']-int(add.sum()),
                           keptHair=len(merged[1]))
    path=stage/'vertex_map.json'
    record=json.loads(path.read_bytes())
    record['mesh_sha256']=hashlib.sha256((stage/'A.npz').read_bytes()).hexdigest()
    record['capture'].update(meta['capture'])
    record['material26']=dict(moved=int(add.sum()),preservedVertexOrder=True)
    save(path,record)
    return updated,merged,info,reference


def feather(face,A,f,T,tags,mask,data):
    """Feather only strand-coloured texels in mixed border triangles.

    Never bake a broad colour filter into the face. Only a narrow shared
    UV edge can contribute, rejecting texels used by unrelated triangles.
    Keep the original albedo, normals and alpha of every actual hair face.
    """
    if not data or not data['border'].any() or getattr(tags,'alpha',None) is not None:return 0
    L=len(T)
    pix=np.rint(A[:,6:]*L-.5).astype(np.int32)
    border=data['border']
    q=pix[f[border]]
    # Work in local UV tiles. Cap work if the atlas is folded or highly stretched.
    area=np.prod(1+np.ptp(q.astype(np.int64),axis=1),axis=1)
    if area.sum()>L*L//3:return 0
    dst=np.zeros((L,L),np.uint8)
    for t in q:cv2.fillConvexPoly(dst,t,255)
    contact=np.zeros_like(dst)
    # UV edges must touch a real hair polygon, not merely a similar texel.
    cand=np.zeros(len(A),bool);cand[f[border]]=True
    for t in pix[f[mask&cand[f].any(1)]]:cv2.fillConvexPoly(contact,t,255)
    if not contact.any():return 0
    distance=cv2.distanceTransform(255-contact,cv2.DIST_L2,3)
    radius=max(2.,L*.0013)
    dst[distance>=radius]=0
    dst[int(.88*L):]=0
    # Exclude atlas collisions, including other islands using the same UVs.
    for t in pix[f[~mask&~border]]:cv2.fillConvexPoly(dst,t,0)
    y,x=np.nonzero(dst)
    if not len(y):return 0
    original=T[y,x].astype(float)
    intact=(face[y,x]==original).all(1)
    root=data['root']
    score=match(original,root,data['skin'],data['spread'])
    weight=np.clip((.30-score)/.21,0.,1.)*np.clip(1.-distance[y,x]/radius,0.,1.)*intact
    # Retain high-frequency variation while gently pulling very dark border
    # pixels towards the measured hair. No flat fill, no change to skin tones.
    result=original+.26*weight[:,None]*(root-original)
    face[y,x]=np.uint8(np.rint(result.clip(0,255)))
    return int((original!=face[y,x]).any(1).sum())
