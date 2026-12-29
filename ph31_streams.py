"""Build PH runtime streams from M2.7 D5, the measured collar, and the hair field."""
import numpy as np
import struct,sys,shutil,hashlib,json,re
from pathlib import Path
def dump(f,v,fmt='<f4'):
    assert np.isfinite(v).all()
    f.write(np.asarray(v,dtype=fmt).tobytes())
def geo(out,name,p,t,n,uv,body=None,weight=None):
    size=len(p)
    if body is None:body=np.full(size,-1)
    if weight is None:weight=np.zeros(size)
    assert t.min()>=0 and t.max()<size and len(n)==len(uv)==len(body)==len(weight)==size
    assert 0<=min(weight)<=max(weight)<=1
    with (out/(name+'.bin')).open('wb') as f:
        f.write(struct.pack('<8sii',b'FPHEAD01',size,len(t)))
        dump(f,p);dump(f,n);dump(f,np.c_[uv[:,0],1-uv[:,1]])
        dump(f,t,'<i4');dump(f,body,'<i4');dump(f,weight)
    print(name,size,len(t))
def normals(p,t):
    tri=p[t]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    v=np.zeros_like(p)
    for k in t.T:np.add.at(v,k,normal)
    return v/np.maximum(1e-15,np.linalg.norm(v,axis=1,keepdims=True))
def write(out,m,a,e,clear):
    assert np.allclose(m['p'],a['p'][:len(m['p'])],rtol=0,atol=1e-7)
    geo(out,'head',**{k:a[k] for k in 'p t n uv body weight'.split()})
    if len(m['hair_p']):
        geo(out,'hair',**{k:m['hair_'+k] for k in 'p t n uv'.split()},weight=m['hair_w'])
        with (out/'clear.bin').open('wb') as f:
            n,g=clear
            assert n.shape==m['hair_p'].shape and g.shape==m['hair_w'].shape
            f.write(struct.pack('<i',len(g)))
            dump(f,n);dump(f,np.clip(g,-.25,.75))
    frames=[int(k[1:]) for k in a if re.fullmatch('f[0-9]+',k)]
    center=np.zeros((2,3))
    assert len(frames)==(39 if e else 0)
    if e:
        size=len(e['p'])//2
        center=e['center']
        for i in range(2):
            sel=slice(i*size,(i+1)*size); c=center[i]
            t=e['t'][(e['t'][:,0]//size)==i]-i*size
            geo(out,'eye'+str(i),e['p'][sel]-c,t,e['n'][sel],e['uv'][sel])
    with (out/'motion.bin').open('wb') as f:
        f.write(struct.pack('<8siii',b'FPLIVE02',len(a['p']),len(m['hair_p']),len(frames)))
        dump(f,center)
        if len(m['hair_p']):dump(f,np.clip(m['hair_depth']/max(1e-6,np.percentile(m['hair_depth'],99.8)),0,1))
        n0=normals(a['p'],a['t'])
        for k in frames:
            d=a['f'+str(k)]
            assert np.max(abs(d))<0.08 and not d[a['body']>=0].any()
            dn=normals(a['p']+d,a['t'])-n0
            gain=np.minimum(.46,.32/(1e-8+np.linalg.norm(dn,axis=1)))[:,None]
            dn*=gain
            dn[a['body']>=0]=0
            ids=np.flatnonzero((np.abs(d).max(1)>1e-10)|(abs(dn).max(1)>1e-4))
            f.write(struct.pack('<ii',k,len(ids)))
            dump(f,ids,'<i4');dump(f,d[ids]);dump(f,dn[ids])
