"""Fair normals across the UV split while preserving the projected triangle areas."""
import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from geometry import unit,angle,around,smooth,require
def fair(V,T,lock,dist,scale,upper,nu,nsource):
    # Only act on the material join and its direct neighbours.
    active=(dist<scale*.105)&~lock
    ix=np.flatnonzero(active)
    triangles=np.flatnonzero(active[T].any(axis=1))
    f=T[triangles]
    area_eps=scale**2*1.e-8
    q=unit(around(upper,angle(V[f].mean(1)),nu))
    # Use the local tangent field as a guide, not the old (possibly reversed) cut triangles.
    p=V[f]
    area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    base=V.copy()
    def orient():
        a,b,c=V[f].transpose(1,0,2)
        return (np.cross(b-a,c-a)*q).sum(1)
    # Signed area projection near the actual join. Farther up, the native jaw
    # can turn through a large angle, so do not force a cylinder there.
    skin=triangles<nsource
    d=dist[f].mean(1)
    near=skin&(d<scale*.050)
    for j in range(15):
        bad=np.flatnonzero(near&(orient()<.05*area))
        if not len(bad):break
        for k in bad:
            tri=f[k]
            xyz=V[tri]
            grad=np.cross(np.roll(xyz,-1,axis=0)-np.roll(xyz,1,axis=0),q[k])*active[tri,None]
            a,b,c=xyz
            extra=.23*area[k]-np.dot(np.cross(b-a,c-a),q[k])
            V[tri]+=grad*(max(extra,0.)/max(1e-18,(grad*grad).sum()))
    # Solve a single linear least squares problem in world units. For each incident
    # triangle constrain the local height gradient in its desired tangent plane.
    activeF=(d<scale*.095)|(~skin)
    f=f[activeF];q=q[activeF];d=d[activeF]
    verts=V[f]
    opposite=np.roll(verts,-1,axis=1)-np.roll(verts,1,axis=1)
    cr=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    divisor=np.maximum(np.linalg.norm(cr,axis=1),area_eps)
    grad=np.cross(q[:,None,:],opposite)/divisor[:,None,None]
    strength=1-smooth((d/scale-.028)/.067)
    coeff=(grad[:,:,:,None]*q[:,None,None,:]).transpose(0,2,1,3)
    coeff*=((scale*.009)*strength)[:,None,None,None]
    rows=np.broadcast_to(np.arange(len(f)*3).reshape(-1,3,1,1),coeff.shape)
    cols=np.broadcast_to(f[:,None,:,None]*3+np.arange(3),coeff.shape)
    G=coo_matrix((coeff.ravel(),(rows.ravel(),cols.ravel())),shape=(len(f)*3,len(V)*3)).tocsr()
    var=(ix[:,None]*3+np.arange(3)).ravel()
    # Allow only radial corrections, so that the thin cut triangles retain
    # their meridional and angular ordering.
    theta=angle(V[ix])
    axis=np.stack([np.sin(theta),np.zeros(len(ix)),np.cos(theta)],1)
    proj=coo_matrix((axis.ravel(),(np.arange(len(var)),np.repeat(np.arange(len(ix)),3))),shape=(len(var),len(ix))).tocsr()
    H=G[:,var]@proj
    sol=spsolve((H.T@H+eye(len(ix))).tocsc(),-(H.T@(G@V.ravel()))).ravel()
    V[ix]+=sol[:,None]*axis
    require(np.max(np.linalg.norm(V-base,axis=1))<.1*scale,'颈圈曲率过大，建议调整裁线或配准高度')
    return V

