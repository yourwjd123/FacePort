"""Preview the very same PH binary streams as the editor plugin."""
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.spatial.transform import Rotation
import struct,json,hashlib,uuid,base64,shutil,traceback
import editor,capture,geometry,ph_library
import ph31_build as ph_build
from editor import mesh_bytes,packet_bytes
FLIP=np.array([-1,1,1])

def geo(stage,name):
    with (stage/(name+'.bin')).open('rb') as f:
        magic,n,k=struct.unpack('<8sii',f.read(16))
        assert magic==b'FPHEAD01' and 0<n<500001 and 0<k<1000001
        def read(c,d='<f4'):return np.fromfile(f,d,c)
        p=read(n*3).reshape(n,3)
        ns=read(n*3).reshape(n,3)
        u=read(n*2).reshape(n,2)
        t=read(k*3,'<i4').reshape(k,3)
        idx=read(n,'<i4')
        w=read(n)
        assert len(w)==n and not f.read(1) and t.min()>=0 and t.max()<n
    return p*FLIP*10,t[:,::-1],ns*FLIP,u*[1,-1]+[0,1],w

def combined(stage,mode='rest'):
    from d5 import POSE
    from drivers.generic.ocular import GAZE
    if mode not in POSE:raise ValueError('未知的动作类型')
    p,t,n,u,w=geo(stage,'head')
    with (stage/'motion.bin').open('rb') as f:
        magic,num,hair,frames=struct.unpack('<8siii',f.read(20))
        assert magic==b'FPLIVE02' and num==len(p)
        if not frames:return (p,t,n,u,w),0
        centers=np.fromfile(f,'<f4',6).reshape(2,3)*FLIP*10
        f.seek(4*hair,1)
        if POSE[mode]:
            for _ in range(frames):
                motion,count=struct.unpack('<ii',f.read(8))
                if motion!=POSE[mode]:
                    f.seek(count*28,1);continue
                ids=np.fromfile(f,'<i4',count)
                p[ids]+=np.fromfile(f,'<f4',3*count).reshape(-1,3)*FLIP*10
                n[ids]+=np.fromfile(f,'<f4',3*count).reshape(-1,3)*FLIP
                break
            else:raise ValueError('该动作在当前卡中不可用')
    rot=Rotation.from_euler('yx',GAZE.get(mode,(0,0)),degrees=True)
    # The final quarter of the preview atlas holds the two eye UVs.
    u[:,1]*=.75
    for j,center in enumerate(centers):
        ep,et,en,eu,ew=geo(stage,'eye'+str(j))
        eu[:,1]=.75+.25*eu[:,1]
        t=np.vstack((t,et+len(p)));p=np.vstack((p,rot.apply(ep)+center))
        n=np.vstack((n,rot.apply(en)));u=np.vstack((u,eu));w=np.r_[w,ew]
    return (p,t,n,u,w),frames

def atlas(stage):
    face=stage/'face.png'
    if not (stage/'eyes.png').exists():
        shutil.copyfile(stage/'head.png',face);return
    # Preview only. Preserve the native textures and their mipmaps at export.
    with Image.open(stage/'head.png') as src,Image.open(stage/'eyes.png') as eyes:
        a=min(4096,max(src.width,src.height))
        im=Image.new('RGB',(a,a))
        for image,lo,hi in [(src,0,3*a//4),(eyes,3*a//4,a)]:
            im.paste(image.convert('RGB').resize((a,hi-lo),Image.Resampling.LANCZOS),(0,lo))
        im.save(face,compress_level=1)

def thumbnail(stage):
    import preview
    temp=not (stage/'face.png').exists()
    if temp:atlas(stage)
    try:
        (p,t,n,u,_),_=combined(stage)
        with Image.open(stage/'face.png') as image:
            im=image.convert('RGB').resize((1536,1536))
        bv,bt,bu,bn=ph_build.body()
        t=np.vstack((t,bt[:,::-1]+len(p)))
        p=np.vstack((p,bv*FLIP*10));n=np.vstack((n,bn*FLIP))
        u=np.vstack((u,bu*[1,-1]+[0,2]))
        tiles=3 if (stage/'hair.bin').is_file() else 2
        full=Image.new('RGB',(1536,1536*tiles));full.paste(im)
        with Image.open(stage/'body.png') as body:
            full.paste(body.convert('RGB').resize((1536,1536)),(0,1536))
        if tiles==3:
            hp,ht,hn,hu,hw=geo(stage,'hair')
            t=np.vstack((t,ht+len(p)));p=np.vstack((p,hp));n=np.vstack((n,hn))
            u=np.vstack((u,hu+[0,2]))
            with Image.open(stage/'hair.png') as h:
                full.paste(h.convert('RGB').resize((1536,1536)),(0,3072))
        u[:,1]/=tiles
        pic=preview.draw(p,t,.10,sz=480,mode='source',center=(0,.54,0),zoom=.336,ns=n,attrs=u,texture=np.array(full))
        return Image.fromarray(pic)
    finally:
        if temp:(stage/'face.png').unlink(missing_ok=True)

def hints(stage,o):
    if not (stage/'marks.json').is_file() or not (stage/'input.png').is_file():return None
    marks=json.loads((stage/'marks.json').read_bytes())
    marks.update(manual=bool(o.get('landmarks')),image='data:image/png;base64,'+base64.b64encode((stage/'input.png').read_bytes()).decode())
    return marks

def rig(hair,o):
    p,t,n,u,w=hair
    sector=np.floor(5*(np.arctan2(p[:,0],p[:,2])+np.pi)/(2*np.pi)).clip(0,4)
    mask=w>0
    weight=(w*o['strength']).clip(0,1)
    zeros=np.zeros(len(w))
    # Preview matches fixed / free sets, approximating the inertia with 5 sectors.
    groups=sector*3+np.where(w>.61,1,2)
    return np.c_[weight,1-weight,zeros,zeros,groups,zeros+15,zeros,zeros].astype('<f4').tobytes()

def preview(model,raw):
    o=editor.parameters(model,raw)
    model.ph_state=None
    a,f,T,tags=model.data
    A=geometry.transform(a,o)
    point=raw.get('resetPoint')
    if raw.get('suggest') or point is not None:
        pick=capture.propose(A,f,o)
        if point is None:o.update(levels=pick['levels'],slope=pick['slope'])
        elif type(point)==int and 0<=point<12:o['levels'][point]=float(pick['levels'][point])
        else:raise ValueError('控制点编号错误')
    tag=uuid.uuid4().hex
    stage=ph_library.safe(model.dir,'ph-current')
    if stage.is_dir():
        import projects
        existing=list(stage.iterdir())
        for file in existing:
            ph_library.safe(stage,file.name)
            if not file.is_file() or not projects._owned(file.relative_to(model.dir),False,{},True):
                raise ValueError('预览目录中有未登记内容，已保留，请重新导入。')
        for file in existing:file.unlink()
    stage.mkdir(exist_ok=True)
    meta=dict(error='',issue='',warning='',drive=o['drive'],reuseSource=False,sourcePose=tag,
              tri=0,hair=False,ticket='',fit=o.get('shift',0),auto=model.auto,raw=len(f),
              levels=o['levels'],slope=o['slope'],seam=[],rim=[])
    mask=np.zeros(len(f),bool);chunks=[];bone=b''
    try:
        info=ph_build.build(model,o,stage,model.progress)
        mask=info['hairMask'];curve=np.asarray(info['curve']);delta=A[:,1]-info['cutY']
        model.progress('按游戏插件数据核对预览与人物卡')
        atlas(stage)
        head,count=combined(stage)
        b,bt,bu,bn=ph_build.body()
        body=(b*FLIP*10,bt[:,::-1],bn*FLIP,bu*[1,-1]+[0,1],np.zeros(len(b)))
        chunks=[mesh_bytes(*head),mesh_bytes(*body)]
        stats=info['hairInfo']
        if mask.any():
            hair=geo(stage,'hair')
            chunks.append(mesh_bytes(*hair));bone=rig(hair,o)
            stats['fringe']=dict(active=int((hair[-1]>0).sum()),below=int((hair[-1]>0).sum()))
        m=info['metrics']['mesh']
        meta['tone29']=m.get('tone29')
        meta['depth28']=info['metrics'].get('motion',{}).get('depth28')
        rig_ref=info['metrics']['rig']
        meta['neckFit']=dict(method='manual' if 'shift' in o else 'uncut_profile',
            gameBody=dict(targetGap=10*(m['chinM']-rig_ref['shoulderY']),nativeGap=10*rig_ref['gap']))
        meta.update(hair=bool(mask.any()),tri=m['tris'],driveTri=len(head[1]),driveFrames=count,
                    hairInfo=stats,hairFaces=int(mask.sum()),seam=np.array(info['seam'])*FLIP*10,
                    rim=np.array(info['rim'])*FLIP*10,ticket=tag)
        warnings=list(stats.get('warnings',[]))
        clearance=info['metrics']['clearance']
        adjusted=clearance.get('surface') or clearance.get('partial')
        if adjusted:
            warnings.append(f"发尾已局部避让肩颈和衣领，最大位移 {adjusted['maxMM']:.1f} mm，请核对侧面轮廓。")
        hits=clearance.get('hits')
        if hits and sum(hits.values()):
            meta['hairContact']=True
            warnings.insert(0,f"静止时发束仍与肩部 {hits['shoulder']} 对、颈圈 {hits['collar']} 对、衣物 {hits['cloth']} 对三角面相交。请检查发尾或试用沿裁线截断。")
        if warnings:meta['warning']=' '.join(warnings)
        state=dict(ticket=tag,stage=stage,options=o,hashes={p:hashlib.sha256(p.read_bytes()).digest() for p in stage.iterdir() if p.is_file()})
        model.ph_state=state
    except Exception as ex:
        traceback.print_exc()
        meta.update(error=str(ex) or '当前裁线或五官定位未通过，请调整源模方向、发束或截取位置。',ticket='',hair=False,tri=0)
        chunks=[];bone=b''
        q=np.arange(96)*np.pi/48
        curve=np.c_[.45*np.sin(q),q,.45*np.cos(q)-.045];curve[:,1]=editor.height(curve,o)
        delta=A[:,1]-editor.height(A,o)
        if o['kind']=='hair':
            try:
                from strand import select
                mask,_=select(A,f,T,tags,o,[])
            except Exception:pass
    meta['d5']=hints(stage,o)
    meta['curve']=curve
    meta['ctrl']=[curve[np.argmin(1-np.cos(editor.angle(curve)-x))] for x in np.arange(12)*np.pi/6]
    src=mesh_bytes(A[:,:3],f,A[:,3:6],A[:,6:],delta)
    return packet_bytes(meta,src+b''.join(chunks)+mask.astype('u1').tobytes()+bone)

def checked(model,raw):
    o=editor.parameters(model,raw)
    state=getattr(model,'ph_state',None)
    if not state or raw.get('ticket')!=state['ticket'] or state['options']!=o:
        raise ValueError('模型或选项已变更，请重新计算 PlayHome 预览。')
    editor.validate(state)
    return state

def pose(model,raw):
    state=checked(model,raw)
    if not state['options']['drive']:raise ValueError('当前为静态头模')
    return mesh_bytes(*combined(state['stage'],raw['pose'])[0])

def generate(model,raw):
    state=checked(model,raw);card=raw['card']
    model.progress('生成独立的 PlayHome 人物卡与配套文件')
    return ph_library.export(state['stage'],card['name'],card.get('cover'),model.sha,state['options'])
