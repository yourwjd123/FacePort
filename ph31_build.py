"""Ritsuko-calibrated PlayHome port. Inputs and output files are confined to one build."""
from pathlib import Path
import json, tempfile, shutil, threading
import numpy as np
from PIL import Image
import bridge, geometry, importer, capture, size24, preview, landmarks
import ph31_neck as neck, ph31_hair as hair, ph31_color as color, ph31_eyes as eyes, ph31_streams as streams
from ph31_neck import body

_lock=threading.RLock()

def _source(model,opt):
    A,t,T,tags=model.data
    A=geometry.transform(A,opt)
    p,n,uv=A[:,:3],A[:,3:6],A[:,6:]
    ref=capture.propose(A,t,opt)
    delta=geometry.height(A,opt)-geometry.height(A,ref)
    mask=np.zeros(len(t),bool)
    stats=dict(warnings=[],faces=0,vertices=0,dynamic=0)
    if opt['kind']=='hair':
        from strand import select,prune
        from hair26 import infer
        mask,explicit=select(A,t,T,tags,opt,stats['warnings'])
        prune(A,t,mask,explicit)
        if not mask.any() or mask.all():raise ValueError('没有有效分组，请涂选发束、标记皮肤或使用光头模式。')
        extra,stats['completion26']=infer(A,t,T,tags,opt,mask,{})
        mask|=extra
        for key,wanted in [('hair',True),('skin',False)]:
            assert np.all(mask[opt.get('paint',{}).get(key,[])]==wanted)
        stats['faces']=int(mask.sum())
        if len(np.unique(t[mask]))>=180000 and not opt['trimHair']:
            raise ValueError('发束超过 18 万顶点，请减少所选面数或截断下缘。')
    profile=size24.profile(p,t,importer.sample(T,uv).astype(float))
    center,w=landmarks.frame(p)
    img=preview.draw(p,t,0,sz=480,attrs=uv,mode='source',zoom=1/w,center=center,
                     ns=n,light=(0,.1,.94),texture=T)
    marks,notes=landmarks.landmarks(img)
    # Registration uses eye points on the measured source, without inventing an eye
    # socket when an automatic landmark lies over an open eyelid.
    coords=center[:2]+(marks[:8]-.5)*[w,-w]
    try:points=neck.cast(p,t[~mask],coords)
    except ValueError:
        from scipy.spatial import cKDTree
        nose=np.asarray(profile['nose'])
        eligible=np.unique(t[~mask])
        front=p[eligible][p[eligible,2]>nose[2]-profile['noseChin']]
        if not len(front):raise ValueError('眼区没有可用皮肤，请校对朝向或发束选择。')
        d,ids=cKDTree(front[:,:2]).query(coords)
        if d.max()>.09*w:raise ValueError('双眼超出皮肤范围，请校对朝向或发束选择。')
        points=front[ids]
    return dict(A=A,p=p,n=n,uv=uv,t=t,T=T,tone=bridge.palette(A,T),opt=opt,
                nose=np.array(profile['nose']),jaw=profile['jaw'],mask=mask,landmarks=points,
                marks=marks,delta=delta,profile=profile),stats

def _assemble(a,r,reg):
    # Every trial fits the same protected jaw and body, and applies the user's
    # actual twelve-point displacement at every vertex.
    best=None;errors=[]
    for gap,slope,throat in ((.043,1.,.10),(.026,1.,.07),(.034,.95,.06),(.046,.85,.06),
                             (.060,1.03,.10),(.040,.74,.06),(.072,1.,.10),(.036,.62,.08)):
        o=neck.options(gap,slope,throat)
        try:
            m=neck.build(r,a,o,reg)
        except ValueError as e:
            errors.append(str(e));continue
        n=m.info
        score=n['bridgeIntersections']+n['sourceBodyIntersections']+n['bridgeReversed']
        if best is None or score<best[0]:best=score,m,o
        if score==0:break
    if best is None:raise ValueError(errors[0] if errors else '无法定位颈部，请点选颈部皮肤或调整截面。')
    if best[0]>0:
        raise ValueError('颈部接合仍有穿插或反面，请点选前颈皮肤、调整发束或裁线。')
    return best[1:]

def _clearance(m,r,stats):
    h=m['hair_p'];w=m['hair_w'];t=m['hair_t']
    tr=neck.torso()
    quality={}
    if np.any(w>0):
        for key,fn in [('body',hair.conform),('garment',hair.fit)]:
            original=h.copy();normals=m['hair_n'].copy()
            try:
                if key=='body':quality[key]=fn(m,tr)
                else:quality[key],_,_=fn(m,tr,r.cloth)
            except (ValueError,AssertionError,np.linalg.LinAlgError):
                h[:]=original;m['hair_n'][:]=normals
                quality[key]=dict(fitted=False)
                # Use the continuous field only after the component solve failed.
                # Preserve the baseline when the import already clears the torso.
                if key=='body':
                    from ph31_surface import resolve
                    points,faces,_=hair.sheets(r.cloth,h[:,1].min()-r.metrics['radius'])
                    solved=resolve(m,tr,points,faces)
                    if solved:
                        quality['surface']=solved
                        break
                elif key=='garment':
                    from ph31_partial import reduce_contacts
                    points,faces,_=hair.sheets(r.cloth,h[:,1].min()-r.metrics['radius'])
                    partial=reduce_contacts(m,tr,points,faces)
                    if partial:quality['partial']=partial
    n,g=hair.field(m,tr)
    v,f,_=hair.sheets(r.cloth,h[:,1].min()-r.metrics['radius'])
    if np.any(w>0):n,g=hair.limit(m,v,f,n,g)
    collar=m['t'][np.isin(m['t'],m['guard']).all(1)]
    hits=dict(shoulder=len(hair.overlaps(h,t,tr.b['v'],tr.b['f'])),
              collar=len(hair.overlaps(h,t,m['p'],collar)),cloth=len(hair.overlaps(h,t,v,f)))
    quality.update(hits=hits)
    if sum(hits.values()):
        stats['warnings'].append('发束与领口或肩颈仍有相交，请核对侧面和背面。')
    stats.update(vertices=len(h),dynamic=int(np.sum(w>0)),moving=int(np.sum(w>0)))
    return (n,g),quality

def _serial(x):
    if hasattr(x,'tolist'):return x.tolist()
    raise TypeError(type(x).__name__)

def build(model,options,stage,progress=lambda s:None):
    """Use editor.parameters options. Files in stage use Unity coordinates and UV."""
    stage=Path(stage)
    stage.mkdir(exist_ok=True,parents=True)
    opt=options
    if opt.get('drive','') not in ('','generic'):raise ValueError('请选择静态或动态面部。')
    progress('测量源模眼鼻下颌与律子头肩比例')
    a,stats=_source(model,opt)
    r=neck.reference()
    reg,report=neck.pose(a,r)
    rot,s,move,_=reg
    progress('连接律子颈圈并检查接缝')
    m,o=_assemble(a,r,reg)
    seam=m.p[m.line]
    curve=(seam-move)@rot.T/s
    progress('映射脸颊与前颈肤色')
    color.bake(a,r,m,stage,o)
    locks=dict(hair_p=np.empty((0,3)))
    if a['mask'].any():
        locks=hair.hair_mesh(a,m,r,reg)
        if getattr(model,'alpha',False):
            shutil.copyfile(model.dir/'display.png',stage/'hair.png')
        elif getattr(model,'dir',None) and (model.dir/'source.png').is_file():
            shutil.copyfile(model.dir/'source.png',stage/'hair.png')
        else:Image.fromarray(a['T']).save(stage/'hair.png',compress_level=1)
    guard=neck.trim(m,r)
    data=dict(p=m.p,t=m.t,n=m.n,uv=m.u,body=m.j,weight=m.w,guard=guard,
              rot=rot,scale=s,shift=move,cutSlope=m.info['slope'],**locks)
    clear=None;quality={}
    if a['mask'].any():
        progress('计算下缘动态、肩颈与衣物间隙')
        with _lock:clear,quality=_clearance(data,r,stats)
    marks=a['marks'].tolist()
    info={};head=data;eye=None
    if opt.get('drive'):
        progress('拟合独立双眼并验证 39 个表情')
        with tempfile.TemporaryDirectory(prefix='ph_',dir=stage) as tmp:
            work=Path(tmp)
            img=Image.open(stage/'head.png').convert('RGBA')
            try:
                face,frames,spec,info=eyes.solve(data,np.array(img.convert('RGB')),work,opt.get('landmarks'))
                marks=info['marks']
                head,eye=eyes.export(stage,work,data,img,face,frames,spec,info)
            finally:
                for f in ('marks.json','input.png','anchors.png','head.png','eyes.png'):
                    if (work/f).is_file():shutil.copyfile(work/f,stage/f)
    progress('写入 PlayHome 头模与动作数据')
    streams.write(stage,data,head,eye,clear)
    metrics=dict(rig=r.metrics,registration=report,mesh=m.info,settings=vars(o),clearance=quality,
                 kind=opt['kind'],drive=opt.get('drive',''),motion=info,sourceProfile=a['profile'],
                 strength=opt.get('strength',1.),rootHold=opt.get('rootHold',.5),hair=stats)
    raw=json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False,default=_serial)
    (stage/'metrics.json').write_text(raw,'utf8')
    if quality.get('partial'):
        from ph31_neckguard import write as write_neckguard
        write_neckguard(stage)
    return dict(cut=dict(levels=opt['levels'],slope=opt['slope']),cutY=m.target,curve=curve.tolist(),
                hairMask=a['mask'],hairInfo=stats,marks=marks,metrics=json.loads(raw),
                seam=seam.tolist(),rim=r.r.tolist())


