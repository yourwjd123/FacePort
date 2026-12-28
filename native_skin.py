"""Native band topology and per-vertex data. N5 keeps the original UV split and adjusts the surface under it."""
from fit4 import *
def source_segments(ref,src):
    uv=ref['uv']*[1,-1]+[0,1]
    candidates=ref['ids'][ref['skirt']]
    edges=np.vstack([np.c_[i,j] for i,j in zip(candidates.T,np.roll(candidates,-1,axis=1).T)])
    xyz=ref['p'][src]
    d,i=cKDTree(xyz).query(ref['p'][edges])
    ok=d.max(1)<1e-6
    pairs=[]
    for k in range(len(src)):
        q=edges[ok & np.all(np.sort(i,1)==sorted([k,(k+1)%len(src)]),axis=1)]
        assert len(q)==1
        a,b=q[0]
        if np.linalg.norm(ref['p'][a]-xyz[k])>1e-6:a,b=b,a
        pairs.append([uv[a],uv[b]])
    return np.asarray(pairs)
def make_atlas(dev,trace,p,o,stats,image):
    d=trace['native'];ref=native()
    ids=d['source'];dst=d['target'];src=d['topSource'];top=d['top']
    rim=cKDTree(R).query(ref['p'][ids])[0]<1.e-6
    assert np.array_equal(p[dst[rim],:3],ref['p'][ids[rim]])
    assert cKDTree(p[top,:3]).query(p[dst[~rim],:3])[0].max()<1.e-8
    o['native_band']=dict(first=int(dst[0]),end=len(p),source_ids=ids.tolist(),upper_copy=top.tolist(),
        upper_source=src.tolist(),layers=[dict(first=int(i[0]),count=len(i),t=(3-j)/4) for j,i in enumerate(d['layers'])],
        triangles=int(d['faceCount']),source_mesh='p_cf_head_02/o_head',native_uv=o['mode4']=='skin')
    if o['mode4']=='skin':
        # Dedicated lower region for the original UVs. The head atlas is copied 1:1,
        # preserving source texels, aspect ratio, and relative sampling derivatives.
        uv=ref['uv'][ids]*[1,-1]+[0,1]
        require(uv[:,1].min()>.58,'原生 UV 与头模图集重叠')
        path=dev/'face.png'
        L=image.width
        full=Image.new('RGB',(2*L,2*L),tuple(map(int,stats['body_rgb'])))
        full.paste(image,(0,0))
        full.save(path,compress_level=1)
        p[:,6:]*=.5
        p[dst,6:]=uv
        o['uv_scale']=.5
        stats.update(nativeUV=True,face_size=2*L,nativeTexels='body occlusion and native-to-flat normals; diffuse harmonized to body')
    np.savez(dev/'native_band.npz',**d,material=np.array(o['mode4']=='skin'))
    stats.update(nativeFaces=int(d['faceCount']),nativeIndices=ids.tolist())
    (dev/'shading.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),'utf8')

def apply_band(dev,skin,V,b,h,F):
    data=dev/'native_band.npz'
    if not data.exists():return
    info=dict(np.load(data));ref=native()
    dst,ids,top,src,layers=[info[k] for k in ['target','source','top','topSource','layers']]
    all_dst=np.r_[dst,top];all_src=np.r_[ids,src]
    original=ref['p'][ids]
    rim=cKDTree(R).query(original)[0]<1.e-6
    assert np.array_equal(V[dst[rim],:3],original[rim])
    assert cKDTree(V[top,:3]).query(V[dst[~rim],:3])[0].max()<1.e-7
    assert np.array_equal(F[int(info['firstFace']):int(info['firstFace'])+int(info['faceCount'])],dst[ref['skirt']])
    for attr,key in [('m_Normals','n'),('m_BoneWeights','wt'),('m_BoneIndices','bone'),('m_Tangents','tangents'),('m_UV0','uv')]:
        assert np.array_equal(np.asarray(getattr(h,attr))[all_src],ref[key][all_src])
    V[dst[rim],3:6]=ref['n'][ids[rim]]
    skin['w'][all_dst]=ref['wt'][all_src]
    skin['i'][all_dst]=ref['bone'][all_src]
    if bool(info['material']):
        assert np.array_equal(b['uv'][dst,:2],ref['uv'][ids])
        tv=ref['tangents'][ids].copy()
        nn=V[dst,3:6].astype(float)
        tv[:,:3]=unit(tv[:,:3]-(nn*tv[:,:3]).sum(1)[:,None]*nn)
        tv[rim]=ref['tangents'][ids[rim]]
        V[dst,6:10]=tv
        b['rgba'][dst]=ref['color'][ids]
        b['uv'][dst,2:4]=ref['uv1'][ids]
        b['uv'][dst,4:6]=ref['uv2'][ids]
        # Copy the physical rim frame to both sides of the UV split. Even
        # flat normal maps can leak a tangent discontinuity at glancing angles.
        parent=dst[~rim][cKDTree(V[dst[~rim],:3]).query(V[top,:3])[1]]
        assert np.max(abs(V[parent,:3]-V[top,:3]))<1.e-6
        V[top,6:10]=V[parent,6:10]
        b['rgba'][top]=b['rgba'][parent]
        b['uv'][top,2:]=b['uv'][parent,2:]
        # The upper chart border has an independent diffuse UV. Keep the
        # normal/tangent pair of the actual source edge, including on D5 meshes.
        import json
        chart=json.loads((dev/'vertex_map.json').read_bytes())['generated']['upper']
        start=int(chart['first'])
        copied=start+np.arange(int(chart['cut_count']))
        d,src_id=cKDTree(V[:start,:3]).query(V[copied,:3])
        assert d.max()<1.e-5
        aligned=np.linalg.norm(V[copied,3:6]-V[src_id,3:6],axis=1)<1.e-5
        V[copied[aligned],6:10]=V[src_id[aligned],6:10]
    # Blend off the native secondary chin influences toward the rigid face.
    for j,layer in enumerate(layers):
        a=(j+1)/(len(layers)+1.)
        skin['i'][layer]=ref['bone'][src]
        w=ref['wt'][src]*a;w[:,0]+=1-a
        skin['w'][layer]=w
