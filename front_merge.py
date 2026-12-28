"""Shared strand continuation before brush overrides, independent of facial motion."""
import numpy as np
from front24 import partition

def complete(A,f,T,pick,o,force,warnings):
    from geometry import R,compact
    if not pick.any() or pick.all():return
    p,t=compact(A,f[pick])
    bound=R[:,1].min()
    eligible=(~pick)&(force==0)&(A[f,1].min(1)>bound)
    if not eligible.any():return
    skin,tri=compact(A,f[eligible])
    # Grow only at the crown. Automatic dark-region growth around the eyes
    # would remove eyelids before the generic facial solver can inspect them.
    protect=np.zeros((len(skin),3))
    width=np.ptp(R[:,0]);v=skin[:,:3]
    keep=(v[:,1]>np.quantile(A[f[pick],1],.95)-.47*width)
    protect[~keep]=1
    if not len(tri) or not len(t):return
    block=protect[:,0]!=0
    block[np.unique(tri[block[tri].any(1)])]=True
    if block[tri].any(1).all():return
    region=dict(p=skin[:,:3],t=tri,uv=skin[:,6:],group=np.zeros(len(tri),int))
    locks=dict(p=p[:,:3],t=t,u=p[:,6:],n=None,w=None,i=None,orig=None)
    try:
        mask,report=partition(region,locks,protect,T)
    except ValueError as exc:
        if 'cannot be separated' not in str(exc):raise
        warnings.append('发肤对比不足，未扩展刘海，请核对发束分色。')
        return
    pick[np.flatnonzero(eligible)[mask]]=True

