"""A preview ticket binds geometry, art and hair selections to a single export."""
from bridge import *
import hashlib,json,uuid,shutil
import native_skin,neckshade,sleeve,longcut,geometry
import nape_art,capture,miwa24,size24
from provenance import save_map
from quality import verify

def parameters(model,raw):
    require(model is not None and raw.get('key')==model.key,'模型已变更，请在本页重新导入')
    o={'kind':raw.get('kind'),'sample':'Workbench18','mode4':'skin','key':model.key}
    require(o['kind'] in ('hair','bald'),'请选择源模类型')
    o['drive']=raw.get('drive','')
    require(o['drive'] in ('','generic'),'请选择静态或动态面部驱动。')
    require(raw.get('capture','force')=='force','截取方式已更新，请重新载入方案。')
    trim=raw.get('trimHair',False)
    require(type(trim)==bool and (o['kind']=='hair' or not trim),'请检查发束截断选项。')
    o.update(capture='force',trimHair=trim)
    seed=raw.get('skinSeed')
    if seed is not None:
        require(type(seed) is int and 0<=seed<len(model.data[1]),'主体皮肤定位已失效，请重新点选。')
        o['skinSeed']=seed
    if o['drive']=='generic':
        import landmarks
        o['landmarks']=landmarks.validate(raw.get('landmarks'))
    for name,n in [('levels',12),('angles',3),('offset',3)]:
        a=np.array(raw[name],dtype=float)
        require(a.shape==(n,) and np.isfinite(a).all(),'请检查姿态及闭合裁线')
        o[name]=a.tolist()
    o.update(scale=float(raw['scale']),slope=float(raw['slope']))
    require(.01<o['scale']<50 and abs(o['slope'])<=.85,'缩放或倾斜超出可调整范围')
    trim=float(raw.get('neckTrim',0.))
    require(np.isfinite(trim) and abs(trim)<=.2,'颈长微调范围为 ±20%。')
    if trim:o['neckTrim']=trim
    if raw.get('shift') is not None:
        o['shift']=float(raw['shift'])
        require(np.isfinite(o['shift']) and abs(o['shift'])<=.35901,'请检查头部高度')
    o.update(strength=float(raw.get('strength',1)),rootHold=float(raw.get('rootHold',.5)))
    require(0<=o['strength']<=1.5 and 0<=o['rootHold']<=1,'发束参数超出范围')
    parts={str(x['id']) for x in model.info['parts']}
    o['parts']=dict(raw.get('parts',{}))
    require(all(k in parts and v in ('skin','hair') for k,v in o['parts'].items()),'方案中的部件已失效')
    o['paint']={}
    for mode in ['hair','skin']:
        ids=raw.get('paint',{}).get(mode,[])
        require(isinstance(ids,list) and all(type(i)==int and 0<=i<len(model.data[1]) for i in ids),'涂选与当前模型不匹配')
        o['paint'][mode]=sorted(set(ids))
    require(not set(o['paint']['skin']).intersection(o['paint']['hair']),'同一面不能兼属两组')
    return o

def key_of(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def packet_bytes(meta,body):
    head=json.dumps(meta,allow_nan=False,default=lambda v:v.tolist()).encode()
    return len(head).to_bytes(4,'little')+head+bytes(-len(head)%4)+body

def mesh_bytes(v,t,n,uv,m):
    return b''.join([np.array([len(v),t.size],'<u4').tobytes(),
                     np.c_[v,n,uv,m].astype('<f4').tobytes(),t.astype('<u4').tobytes()])

def preview(model,raw):
    import recut28
    original=_registered(model,raw)
    if model.final or raw.get('exactCut') is True:return original
    n=int.from_bytes(original[:4],'little')
    meta=json.loads(original[4:4+n])
    o=parameters(model,raw)
    if not (meta.get('issue') or meta.get('error')) or 'd5' in meta:return original
    slot,visible=model.cursor,model.visible
    attempted=set()
    for method,levels,slope in recut28.candidates(transform(model.data[0],o),model.data[1],o,meta):
        candidate=dict(o,levels=levels,slope=slope,sourcePose=raw.get('sourcePose'))
        key=key_of(candidate)
        if key in attempted or max(abs(a-b) for a,b in zip(levels,meta['levels']))+abs(slope-meta['slope'])<1.e-5:continue
        attempted.add(key)
        model.progress('复核邻近颈部截面，第 %d 次'%len(attempted))
        model.cursor=slot
        # Keep the original failed stage available for diagnostics. Pose
        # refinement can be applied again on the next explicit preview.
        answer=_preview(model,candidate,{})
        if model.final:
            m=int.from_bytes(answer[:4],'little');result=json.loads(answer[4:4+m])
            change=dict(method=method,levels=meta['levels'],slope=meta['slope'],
                        reason=meta['issue'] or meta['error'],trials=len(attempted))
            result['cut28']=model.final['params']['cut28']=change
            label='已微调冲突区域的裁线' if method=='local' else '原裁线未通过检查，已重新选取颈部截面'
            result['warning']=label+'。请核对新裁线，可撤销。'+result['warning']
            return packet_bytes(result,answer[4+((m+3)//4)*4:])
    model.cursor,model.visible=slot,visible
    return original

def _registered(model,raw):
    # Only the specific native eye-pivot error enters this path. Keep the
    # original diagnostic view available if no alternative passes all checks.
    from binocular27 import trial_angles,eye_anchor
    failure={}
    first=_preview(model,raw,failure)
    if not failure:return first
    o=failure['options']
    if o.get('landmarks') or any(o['angles']):return first
    import pose27
    model.progress('测量两侧眼眶、鼻梁和面颊的朝向')
    A,f,T,tags=model.data
    facts=failure['facts']
    try:
        estimate=pose27.estimate(transform(A,o),f,T,failure['mask'],o,facts)
        candidates=trial_angles(o,facts,estimate)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError):
        return first
    if not candidates:return first
    slot,visible=model.cursor,model.visible
    # Reuse only the other staging slot. Source positions and normals are
    # derived from the original GLB every time. No accumulated transforms.
    queue=[(a,None) for a in candidates]
    for i in range(1,4):
        if not queue:break
        angles,rebase=queue.pop(0)
        model.progress(f'自动精校头部朝向，第 {i} 次验证')
        model.cursor=slot
        adjustment=dict(angles=angles,original=o['angles'],initialRatio=facts['ratio'],
                        confidence=float(estimate['confidence']),attempt=i)
        opt=dict(o,angles=angles,sourcePose=raw.get('sourcePose'))
        if rebase is not None:opt['offset']=adjustment['offset']=rebase
        status={}
        answer=_preview(model,opt,status,adjustment)
        if model.final is not None:return answer
        del answer
        if i==1 and not status.get('neckPassed'):
            # Equivalent orientation, alternative pivot. The cut, all user
            # selections, seam checks and every D5 guard remain in force.
            anchored=[(a,eye_anchor(o,facts,a)) for a in candidates[:2]]
            queue[:0]=[row for row in anchored if row[1] is not None]
    model.cursor,model.visible=slot,visible
    return first


def _preview(model,raw,failure,adjustment=None):
    o=parameters(model,raw)
    model.final=None
    a,F,*_=model.data
    A=transform(a,o)
    pose=key_of({k:o[k] for k in ('key','angles','offset','scale')})
    reused=raw.get('sourcePose')==pose
    def source():
        return b'' if reused else mesh_bytes(A[:,:3],F,A[:,3:6],A[:,6:],np.zeros(len(A)))
    # Only a matching, validated ticket can be exported. Cache two immutable
    # recent results so Undo and Redo need no new fit or atlas bake.
    def restore(key):
        if key not in model.recent:return
        meta,state,payload=model.recent.pop(key)
        model.recent[key]=(meta,state,payload)
        model.final=state
        return packet_bytes(dict(meta,reuseSource=reused,cached=True),source()+payload)
    point=raw.get('resetPoint')
    require(point is None or (type(point)==int and 0<=point<12),'控制点编号错误')
    if adjustment is None and point is None and not raw.get('suggest') and key_of(o) in model.recent:
        return restore(key_of(o))
    H=None
    trace={}
    meshes=[]
    mask=np.zeros(len(F),'u1')
    meta=dict(tri=0,raw=len(F),auto=model.auto,hair=False,seam=[],rim=R.tolist(),
              error='',warning='',issue='',ticket='',fit=None,reuseSource=reused,sourcePose=pose)
    try:
        model.progress('识别发束与固定区域')
        if raw.get('suggest') is True or point is not None:
            pick=capture.propose(A,F,o)
            if point is None:o.update(levels=pick['levels'],slope=pick['slope'])
            else:o['levels'][point]=float(pick['levels'][point])
            if key_of(o) in model.recent:return restore(key_of(o))
        hairKey=key_of({k:v for k,v in o.items() if k not in ('shift','neckTrim','drive','landmarks','skinSeed')})
        if hairKey not in model.groups:
            prepared=geometry.prepare(model.data,o)
            model.groups.clear()
            model.groups[hairKey]=prepared
        data=(*model.data,model.groups[hairKey])
        mask,_,hair_info=data[-1]
        meta.update(hairInfo=hair_info,hairFaces=int(mask.sum()),hairClearance=trace.get('hairClearance'))
        meta['capture']=capture.counts(A,F,mask,o)
        meta['capture']['keptHair']=int(len(data[-1][1][1])) if data[-1][1] is not None else 0
        stage=model.dir/('v'+str(model.cursor))
        model.cursor=(model.cursor+1)%2
        # Reusing the scratch location invalidates only the older ticket for it.
        for k,(_,prev,_) in list(model.recent.items()):
            if prev['stage']==stage:del model.recent[k]
        stage.mkdir(exist_ok=True)
        model.visible=stage
        model.progress('计算裁切与颈部接合')
        original=data
        def solve(typed,record,settings):
            _,line,pos,tri,idx,b,u,hair,_=result(typed,settings,record)
            before=(pos.copy(),tri,idx,b,u)
            collar=sleeve.sleeve(pos,tri,idx,b,u,hair,settings,record)
            return line,before,hair,longcut.complete(*collar,hair,settings,record)
        model.progress('按选区截取头部并连接身体接口')
        H,rest,locks,mesh=solve(original,trace,o)
        meta['attachment']=trace.get('attachment')
        meta['capture']['fill']=trace['fill']
        move=trace['fit']['translation']
        meta['fitTranslation']=move
        if max(abs(move[0]),abs(move[2]))>.01:
            meta['warning']=f'已整体对齐头部，左右 {move[0]:+.3f}，上下 {move[1]:+.3f}，前后 {move[2]:+.3f}。请检查侧面。'

        p,f,r,band,U=mesh
        mask,_,hair_info=data[-1]
        meta.update(hairInfo=hair_info,hairFaces=int(mask.sum()),hairClearance=trace.get('hairClearance'))
        fit=trace['fit']
        method=fit.get('anchor22',{}).get('method')
        meta['neckFit']=dict(method='manual' if fit.get('manual') else method,
                             gameBody=fit.get('gameBody'),coverage=fit.get('native22',{}).get('coverage'),
                             compressedPoints=int(fit.get('compressedPoints',0)))
        meta['throatAdjusted']=fit['throat']['active']
        meta.update(fit=fit['dy'],hair=locks is not None,tri=len(f),seam=U.tolist())
        P0,F0,R0,B0,U0=rest
        shading=dict(bald=o['kind']=='bald',connectedFade=True)
        # The original UV ring lives in the pre-sleeve chart, while the skin and
        # its upper edge must be measured *after* shortening and throat repair.
        chart=P0.copy()
        end=int(np.flatnonzero(B0)[0])+len(U0)
        chart[:end]=p[:end]
        model.progress("生成贴图与过渡区")
        face=neckshade.color(model.base.copy(),chart,F0,B0,U,R0,trace['eligible'],shading,stage,p[trace['native']['top'],6:8])
        nape_art.diffuse(face,p,f,band,U,trace,shading)
        import tone29,checks29
        with Image.open(model.dir/'body.png') as template:
            torso29=tone29.body_map(template,shading,stage/'body.png')
        meta['tone29']=checks29.evaluate(model.data[2],face,torso29,p,f,band,U,trace,shading)
        del torso29
        params=dict(o,fit4=fit,rear_patch=trace.get('rear_patch'))
        params['selection']=meta['capture']
        meta['patched']=bool(params['rear_patch'])
        native_skin.make_atlas(stage,trace,p,params,shading,Image.fromarray(face))
        comparison=size24.compare(model,A,F,o,fit,p,f,band,shading)
        (stage/'comparison24.json').write_text(json.dumps(comparison,ensure_ascii=False,allow_nan=False,indent=2),'utf8')
        params['comparison24']=comparison
        if comparison['status']=='manual_review':
            meta['warning']+='当前选区未能完整测量下颌，请在侧面核对头部比例。'
        np.save(stage/'rigid.npy' ,trace['rigid'])
        np.savez(stage/'A.npz',p=p[:,:3],t=f,uv=p[:,6:],n=p[:,3:6],ring=r,
                 group=longcut.groups(f,band,trace),use=np.arange(len(p)))
        save_map(stage,model.raw,data,dict(params,_auto=model.auto,_flankRepair=bool(trace.get("flankRepair"))),p,f,r,band,U)
        body,bodyFaces,bodyUV,bodyNormals=miwa24.body()
        meshes=[(p[:,:3],f,p[:,3:6],p[:,6:],band),(body,bodyFaces,bodyNormals,bodyUV,np.zeros(len(body)))]
        if locks is not None:
            np.savez(stage/'locks.npz',*locks)
            v,t,u,n,*_=locks;meshes.append((v,t,n,u,np.zeros(len(v))))
        try:
            model.progress("检查穿插与接缝")
            report=verify(stage,P0,trace)
        except ValueError as exc:
            meta['issue']=str(exc)
        else:
            if report['sourcePairs']:
                meta['warning']+='源模颈部附近已有面片相交，建议用白模检查下颌。'
            extra=[]
            if o['drive']:
                import d5
                if adjustment is not None:failure['neckPassed']=True
                model.progress('定位眼口并生成表情动作')
                try:
                    info=d5.build(stage,o,meta,validate_pose=adjustment is not None)
                except ValueError as exc:
                    from binocular27 import PairOffset
                    if isinstance(exc,PairOffset) and adjustment is None:
                        failure.update(facts=dict(exc.facts,translation=move),mask=mask,options=o)
                    meta['issue']=str(exc)
                    info=None
            if o['drive'] and info is not None:
                if meta.get('depth28',{}).get('mode')=='filtered':
                    meta['warning']+='已按三维深度排除五官前方遮挡。'
                params['depth28']=meta.get('depth28')
                meta['expression40']=params['expression40']={k:v for k,v in info['expression40'].items() if k!='layers'}
                if info['expression40']['mode']=='d5':
                    meta['warning']+=info['expression40']['reason']+'已保留 D5 面部动作。可重新核对眼口定位后预览。'
                meta.update(drive=o['drive'],driveFrames=len(info['motion']),driveTri=info['triangles'])
                extra=list((stage/'drive').iterdir())
                audit=info['gaze'].get('audit27')
                if audit:
                    note=dict(adjustment or dict(angles=o['angles'],attempt=0),**audit)
                    meta['pose27']=params['pose27']=note
                    if adjustment:
                        yaw,pitch,roll=o['angles']
                        meta['warning']+=f'已自动精校朝向，左右转向 {yaw:+g}°，俯仰 {pitch:+g}°，侧倾 {roll:+g}°。'
                        if 'offset' in adjustment:meta['warning']+='已绕双眼中心调整位置，请核对颈部。'
                    if audit['joint']:meta['warning']+='已联合校正双眼深度。'
                    meta['warning']+='请核对闭眼和四向视线。'
            reference=None
            if locks is not None and not meta['issue']:
                from hairtone26 import route
                model.progress('核对五官动作并补全发束材质')
                mask,locks,hair_info,reference=route(stage,A,F,model.data[2],model.data[3],
                    o,mask,locks,hair_info,meta,params,face,shading)
                meta.update(hairInfo=hair_info,hairFaces=int(mask.sum()))
                if reference is not None:
                    with np.load(stage/'A.npz') as routed:f=routed['t']
                    meshes[0]=(p[:,:3],f,p[:,3:6],p[:,6:],band)
                    v,t,u,n,*_=locks
                    meshes[2]=(v,t,n,u,np.zeros(len(v)))
                    verify(stage,P0,trace)
            if not meta['issue']:
                meta['ticket']=uuid.uuid4().hex
            # The validated mesh, UVs and colour atlas are immutable until a new preview.
            files=['A.npz','rigid.npy','native_band.npz','vertex_map.npz','vertex_map.json',
                   'quality.json','comparison24.json','shading.json','face.png','collar.png','body.png']
            if locks is not None: files.append('locks.npz')
            if reference is not None:files.append('hair_reference26.npy')
            files=[stage/n for n in files]+[model.dir/'source.png']
            if model.alpha:files.append(model.dir/"alpha.png")
            if meta['ticket']:model.final=dict(stage=stage,options=o,ticket=meta['ticket'],params=params,curve=H.tolist(),
                             hashes={path:hashlib.sha256(path.read_bytes()).digest() for path in files+extra})
        if 'diagnostics' in trace:
            meta['diagnostics']=trace['diagnostics']
    except (ValueError,IndexError,RuntimeError,ArithmeticError,AssertionError) as e:
        meta.update(error=str(e) or '无法构建连续颈圈，请移动裁线并检查头模朝向。',seam=[],hair=False,tri=0)
        meshes=[]
    if meta['error'] and 'diagnosticMask' in trace:
        mask=trace['diagnosticMask']
        meta.update(hairInfo=trace['diagnosticInfo'],hairFaces=int(mask.sum()))
    if 'nape' in trace:
        meta['nape']=dict(trace['nape'])
        if meta['error'] or (meta['issue'] and 'd5' not in meta):
            meta['nape'].update(state='blocked',message=meta['error'] or meta['issue'])
        if H is None and len(trace['nape']['source']):
            H=np.asarray(trace['nape']['source']+trace['nape']['fill'])
    # The bald registration step can translate H. Always draw the actual
    # cut on the unseated source mesh. Never present fallback geometry as skin.
    if 'sourceSection' in trace:H=trace['sourceSection']
    if H is None or not len(H):
        try:
            from boundary20 import context
            rec={}
            pts,_,ids,*_=geometry.split(A,F[~mask.astype(bool)],height(A,o),rec,True,
                                        context(mask.astype(bool),o,model.data[2]))
            H=capture.guide(pts[ids,:3].copy(),o,rec,rec['completeBoundary'])
            trace['attachment']=rec.get('attachment')
        except (ValueError,IndexError,ArithmeticError,AssertionError):
            H=R.copy();H[:,1]=height(H,o)
            trace['attachment']=None
    meta['attachment']=trace.get('attachment')
    meta['realCount']=min(len(H),int((meta['attachment'] or {}).get('realVertices',0)))
    ctrl=[H[np.argmin(1-np.cos(angle(H)-x))].tolist() for x in np.arange(12)*np.pi/6]
    meta.update(ctrl=ctrl,curve=H.tolist(),levels=o['levels'],slope=o['slope'])
    chunks=[mesh_bytes(*row) for row in meshes]
    chunks.append(mask.astype('u1').tobytes())
    if meta['hair']:
        chunks.append(np.column_stack((locks[4],locks[5])).astype('<f4').tobytes())
    payload=b''.join(chunks)
    if model.final:
        model.recent[key_of(o)]=(meta,model.final,payload)
    return packet_bytes(meta,source()+payload)

def checked(model,raw):
    o=parameters(model,raw)
    state=model.final
    require(state and state['ticket']==raw.get('ticket') and o==state['options'],
            '模型或参数已改变，请先更新预览并完成颈部检查。')
    return state

def validate(state):
    for source,expected in state['hashes'].items():
        require(hashlib.sha256(source.read_bytes()).digest()==expected,'预览文件发生变化，请重新计算')

def materials(state,game):
    from neckchannels import bake_channels
    validate(state)
    stage=state['stage']
    if not state.get('materials'):
        info=json.loads((stage/'shading.json').read_bytes())
        bake_channels(game,stage,info)
        state['hashes'].update({stage/n:hashlib.sha256((stage/n).read_bytes()).digest()
                               for n in ('shading.json','normal.png','occlusion.png','native_edges.npz')})
        state['materials']=True

def export(state,dev,game):
    materials(state,game)
    for source,expected in state['hashes'].items():
        if source.parent==state['stage']/'drive':continue
        dest=dev/source.name
        shutil.copyfile(source,dest)
        require(hashlib.sha256(dest.read_bytes()).digest()==expected,'预览文件发生变化，请重新计算')
    shutil.copyfile(ROOT/'assets/outer.npz',dev/'outer.npz')

