"""Local snapshots and conservative, cross-process collection of owned scratch files."""
import hashlib, json, os, re, stat, threading, uuid
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parent
_mutex=threading.Lock()
_SHA='[a-f0-9]{64}'
_ID='[a-f0-9]{32}'
_STAMP='[0-9]{8}-[0-9]{6}-[0-9]{6}'

def keep_cache():
    """Explicit QA opt-in only, never read this setting from the web API."""
    return os.environ.get('FACEPORT_QA_KEEP_CACHE')=='1'

def _stat(p):
    s=p.lstat()
    if (getattr(s,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode) and s.st_nlink==1)):
        raise ValueError('缓存包含链接或特殊文件，已跳过。')
    return (s.st_mode,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def _trusted(p):
    if p.resolve()!=p:raise ValueError('缓存路径异常，已停止清理。')
    _stat(p)
    return p

def _child(parent,name):
    p=parent/name
    p.mkdir(exist_ok=True)
    return _trusted(p)

def _file(p):
    try:_trusted(p)
    except FileNotFoundError:return False
    if not p.is_file():raise ValueError('缓存文件路径异常。')
    return True
def put(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    fh=tmp.open('xb')
    try:
        with fh as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    # An extensionless payload stored through this API is also owned scratch.
    # A file copied into the same folder by hand has no matching receipt.
    if not path.suffix and path.parent.name in ('v0','v1') and path.parent.parent.parent.name=='imports':
        d=path.parent.parent
        with guard(d.parents[2]):
            marker=_trusted(d/'.wb18')
            info=load(marker)
            if info.get('version')==25 and info.get('id')==d.name:
                info.setdefault('payloads',{})[path.relative_to(d).as_posix()]=_stat(path)
                dump(marker,info)

def dump(path,data):
    put(path,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8'))

def load(path):
    return json.loads(path.read_bytes())

def valid(value,pattern):
    if not isinstance(value,str) or not re.fullmatch(pattern,value):
        raise ValueError('记录标识不正确，请刷新列表。')
    return value

def blob(root,digest):
    return root/'dev'/'models'/(valid(digest,'[a-f0-9]{64}')+'.glb')

@contextmanager
def guard(root):
    """Serialize source references and cleanup between multiple local processes."""
    d=_child(_trusted(root),'dev')
    lock=d/'cache.lock'
    _file(lock)
    with _mutex,lock.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX)
        yield

def _start(root,base,key,digest,**extra):
    folder=_child(root/'dev',base)/key
    folder.mkdir()
    dump(folder/'.wb18',dict(version=25,id=key,sha=digest,pid=os.getpid(),keep=keep_cache(),**extra))
    return folder

def begin(root,key,digest,raw):
    valid(key,_ID)
    b=blob(root,digest)
    with guard(root):
        _child(root/'dev','models')
        if not _file(b):
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('GLB 校验失败')
            proof=b.with_suffix('.wb25')
            if _file(proof):
                receipt=load(proof)
                if not isinstance(receipt,dict) or set(receipt)!={'sha','identity'} or receipt['sha']!=digest:
                    raise ValueError('模型缓存归属记录异常，请检查 '+str(proof))
            put(b,raw)
            dump(proof,dict(sha=digest,identity=_stat(b)))
        elif _digest(b)!=digest:
            raise ValueError('缓存模型校验失败，请检查 '+str(b))
        return _start(root,'imports',key,digest)

def begin_run(root,stamp,model,file,mod):
    with guard(root):
        run=_start(root,'runs',valid(stamp,_STAMP),model.sha,state='building',
                   source=model.key,outputs=[file+'.png',mod+'.zipmod'])
        (run/'dev').mkdir()
    return run

def _finish(folder,digest,state):
    root=folder.parents[2]
    with guard(root):
        _trusted(folder.parent)
        _trusted(folder)
        mark=_trusted(folder/'.wb18')
        info=load(mark)
        if info.get('id')!=folder.name or info.get('sha')!=digest or info.get('pid')!=os.getpid():
            return False
        info.update(state=state,pid=os.getpid() if state=='failed' else 0)
        dump(mark,info)
        if state=='saved' and not info['keep']:
            row=_tree(folder,True,False,set())
            if row and row[1]:_remove(row[1])
    return not info['keep']

def finish_run(run,model,ok):
    # A cleanup error must never replace the original build error or hide a saved pair.
    try:
        _finish(run,model.sha,'saved' if ok else 'failed')
    except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError):pass

def release(model):
    if not model:return
    try:
        if _finish(model.dir,model.sha,'released') and getattr(model,'auto_cache',False):
            sweep(model.dir.parents[2])
    except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError):pass

def active(pid):
    if not pid:return False
    if os.name=='nt':
        import ctypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.restype=ctypes.c_void_p
        h=kernel.OpenProcess(0x1000,False,int(pid))
        if h:kernel.CloseHandle(ctypes.c_void_p(h));return True
        return ctypes.get_last_error()!=87
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return True

def plan_path(root,key):
    return root/'方案'/(valid(key,'last|[a-f0-9]{32}')+'.json')

def list_plans(root):
    rows=[]
    for p in (root/'方案').glob('*.json'):
        try:
            item=load(p);key=p.stem
            plan_path(root,key)
            rows.append(dict(id=key,name=item['name'],file=item['file'],time=item['time'],target=item.get('target','hs2'),
                             kind=item['options']['kind'],available=blob(root,item['sha']).is_file()))
        except (OSError,ValueError,KeyError,TypeError):continue
    return sorted(rows,key=lambda row:(row['id']=='last',row['time']),reverse=True)

def save(root,model,o,params):
    auto=o.get('auto') is True
    name='上次编辑' if auto else str(o.get('title','')).strip()
    if not 1<=len(name)<=80:raise ValueError('请输入方案名，最多 80 字')
    key='last' if auto else uuid.uuid4().hex
    card={k:str(o.get(k,'')) for k in ('file','mod','name','cover','coverName')}
    if len(card['cover'])>24*1024**2:raise ValueError('保存方案时封面应小于 18 MiB')
    record=dict(version=1,sha=model.sha,file=model.filename,time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                name=name,options={k:v for k,v in params.items() if k!='key'},card=card,
                target='ph' if o.get('target')=='ph' else 'hs2')
    with guard(root):
        _child(root,'方案')
        if not _file(blob(root,model.sha)):raise ValueError('模型缓存已失效，请重新导入后再保存。')
        dest=plan_path(root,key)
        existed=_file(dest)
        replaced=auto and existed and load(dest).get('sha')!=model.sha
        dump(dest,record)
    if replaced and getattr(model,'auto_cache',False):sweep(root,models_only=True)
    return key

def read_plan(root,key):
    doc=load(plan_path(root,key))
    if doc['version']!=1:raise ValueError('不支持此版本的方案')
    path=blob(root,doc['sha'])
    if not path.is_file():raise ValueError('源模缓存缺失，请重新导入同一个 GLB 后再载入方案。')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=doc['sha']:raise ValueError('方案与 GLB 校验值不一致')
    return doc,raw

def retire(root,key):
    with guard(root):
        p=plan_path(root,key)
        dest=root/'方案'/'已移除'/(uuid.uuid4().hex+'.json')
        _child(_trusted(root/'方案'),'已移除')
        _trusted(p).rename(dest)

def _digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def _files(d):
    # scandir propagates access errors. Never follow a reparse point, even while
    # checking references in deleted/archived plan folders.
    for p in d.iterdir():
        s=_stat(p)
        yield p,s
        if stat.S_ISDIR(s[0]):yield from _files(p)


def _plans(root):
    base=root/'方案'
    try:_trusted(base)
    except FileNotFoundError:return set()
    refs=set()
    for p,s in _files(base):
        if stat.S_ISREG(s[0]) and p.suffix.lower()=='.json':
            record=load(p)
            refs.add(valid(record.get('sha') if isinstance(record,dict) else None,_SHA))
    return refs


_TEXTURES={'body.png','source.png','alpha.png','display.png'}
_DRIVE={'A.npz','native_band.npz','generic.npz','d5.json','d5map.npz','ocular.npz'}
_PREVIEW={'body.png','A.npz','native_band.npz','vertex_map.npz','vertex_map.json','quality.json',
          'comparison24.json','shading.json','rigid.npy','face.png','collar.png','locks.npz','hair_reference26.npy','tinted26.png',
          'normal.png','occlusion.png','native_edges.npz','d5face.png'}
_BAKE=_TEXTURES|_DRIVE|_PREVIEW|{'AHD.png','outer.npz','eyeballs.npz','mips.json','binding40.json','skin40.npz',
                               'grain.json','grain_check.png'}
_BUILD={'bald.py','bald_verify.py','build.py','color.py','custom.py','grain24.py',
        'hairbundle.py','hp.py','rig.py','skin3.py','source.py','verifyA.py'}
_PAIR={'W18Hair.png','W18Hair.zipmod','W18Bald.png','W18Bald.zipmod'}


def _owned(relative,is_dir,meta,imports):
    """Use exact producer layouts, never suffix-only authority over user files."""
    parts=relative.parts
    parent,name=parts[:-1],parts[-1]
    if imports:
        if not parent:return name in ({'v0','v1','ph-current'} if is_dir else _TEXTURES)
        if parent==('ph-current',):
            return not is_dir and name in {
                'anchors.png','body.png','clear.bin','eye0.bin','eye1.bin','eyes.png','face.png',
                'hair.bin','hair.png','head.bin','head.png','head_spec.png','input.png',
                'marks.json','metrics.json','motion.bin','neckguard.bin'}
        if parent[0] not in ('v0','v1'):return False
        if len(parent)==1:
            return name=='drive' if is_dir else name in _PREVIEW
        return not is_dir and parent[1:]==('drive',) and name in _DRIVE
    if not parent:
        return name in ({'dev','成品','verified'} if is_dir else _BUILD|{'curve.json','hashes.json','build.log'})
    if parent==('verified',):
        return not is_dir and name in meta.get('outputs',[])
    if parent[0]=='成品':
        if len(parent)==1:return is_dir and name=='A'
        if parent==('成品','A'):return is_dir and re.fullmatch(_STAMP,name)
        return not is_dir and len(parent)==3 and name in _PAIR
    if parent[0]!='dev':return False
    if len(parent)==1:
        return (name=='neutral' or re.fullmatch(_STAMP,name)) if is_dir else name in _BAKE
    if parent[1]=='neutral':
        return len(parent)==2 and not is_dir and name in ('A.npz','native_band.npz')
    if len(parent)==2:
        if is_dir:return name in {'src','inputs','verified'}
        return name in {'report.json','preview.png','fo_head_00.bin','ft_skin_f_00.bin',
                        'FacePort03.png','FacePort03.zipmod'} or re.fullmatch('[0-9a-f]{10}[.]unity3d',name)
    return (not is_dir and len(parent)==3 and
            name in {'src':{'package.py','verify.py'},'inputs':{'cards.zip'},'verified':_PAIR}.get(parent[2],()))


def _busy_log(path):
    # A worker can outlive a killed parent. Every build subprocess and its
    # subprocesses inherit this same writable stdout file on Windows.
    if os.name!='nt' or not _file(path):return False
    import ctypes
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateFileW.restype=ctypes.c_void_p
    handle=k.CreateFileW(str(path),0x80000000,1,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:return True
    k.CloseHandle(ctypes.c_void_p(handle))
    return False


def _tree(d,auto,exiting,protected,leases=None,models_only=False):
    imports=d.parent.name=='imports'
    mark=d/'.wb18'
    if not _file(mark):return None
    info=load(mark)
    if not isinstance(info,dict):raise ValueError('缓存标记损坏')
    sha=valid(info.get('sha'),_SHA)
    pid=info.get('pid')
    if type(pid)!=int or not 0<=pid<=0xffffffff:raise ValueError('缓存进程标记损坏')
    ours=(info.get('version')==25 and info.get('id')==d.name and
          re.fullmatch(_ID if imports else _STAMP,d.name))
    legacy=set(info)=={'sha','pid'}
    busy=active(pid) and not (exiting and pid==os.getpid() and info.get('state')=='failed')
    if imports and leases is not None and d.name in leases:busy=True
    if not imports and not busy and info.get('state')!='saved':
        busy=_busy_log(d/'build.log')
    if not imports and busy and leases is not None and info.get('state')=='building':
        leases.add(info.get('source'))
    if busy or info.get('keep') or not (ours or legacy):
        protected.add(sha)
        if auto:return None
    if models_only or (auto and not ours):return None
    tree={d:_stat(d),**dict(_files(d))}
    size=sum(s[3] for p,s in tree.items() if stat.S_ISREG(s[0]))
    if busy or info.get('keep') or not (ours or legacy):return size,{}
    purge={}
    for p,s in tree.items():
        if p==d or p==mark:continue
        is_dir=stat.S_ISDIR(s[0])
        relative=p.relative_to(d)
        if not _owned(relative,is_dir,info,imports) and not (
                imports and not is_dir and info.get('payloads',{}).get(relative.as_posix())==list(s)):
            # Unknown files make this entire item ineligible.
            return size,{}
        if auto and not imports and not is_dir and p.suffix in ('.json','.log'):continue
        purge[p]=s
    if auto and not imports:
        # Keep the light receipt and its parent directories. Algorithms and QA
        # can locate comparison24.json and the checksums in their original place.
        for p in tree.keys()-purge.keys():
            for parent in p.parents:
                if parent==d:break
                purge.pop(parent,None)
    else:
        purge[mark]=tree[mark]
        purge[d]=tree[d]
    return size,purge


def _scan(root,auto,exiting,models_only):
    dev=root/'dev'
    protected=_plans(root)
    total=0
    actions=[]
    leases=set()
    for base in ('runs','imports'):
        folder=dev/base
        try:_trusted(folder)
        except FileNotFoundError:continue
        for d in folder.iterdir():
            if not stat.S_ISDIR(_stat(d)[0]):continue
            row=_tree(d,auto,exiting,protected,leases,models_only)
            if not row:continue
            size,purge=row
            total+=size
            if purge:actions.append(purge)
    folder=dev/'models'
    try:_trusted(folder)
    except FileNotFoundError:return total,actions
    for b in folder.iterdir():
        if b.suffix!='.glb' or not re.fullmatch(_SHA,b.stem):continue
        data=_stat(b)
        if not stat.S_ISREG(data[0]):continue
        total+=data[3]
        if b.stem in protected:continue
        proof=b.with_suffix('.wb25')
        if not _file(proof):continue
        if load(proof)!=dict(sha=b.stem,identity=list(data)):continue
        if _digest(b)==b.stem:actions.append({b:data,proof:_stat(proof)})
    return total,actions


def _remove(group):
    # Never recursively delete. Check each ancestor again at the point of use.
    # Marker last makes a partial attempt retryable after a sharing violation.
    key=lambda p:(p.name=='.wb18',-len(p.parts))
    for p in sorted((p for p,s in group.items() if stat.S_ISREG(s[0])),key=key):
        if p.resolve()!=p or _stat(p)!=group[p]:raise ValueError('缓存文件已变化，已停止清理。')
        p.unlink()
    for p in sorted((p for p,s in group.items() if stat.S_ISDIR(s[0])),key=lambda p:-len(p.parts)):
        if p.resolve()!=p or _stat(p)[:3]!=group[p][:3]:raise ValueError('缓存目录已变化，已停止清理。')
        p.rmdir()


def _collect(root,token=None,auto=False,exiting=False,models_only=False):
    with guard(root):
        total,actions=_scan(root,auto,exiting,models_only)
        snapshot=sorted((str(p.relative_to(root)),s) for group in actions for p,s in group.items())
        key=hashlib.sha256(repr((str(root),snapshot)).encode()).hexdigest()
        value=dict(total=total,bytes=sum(s[3] for name,s in snapshot
            if stat.S_ISREG(s[0]) and not name.endswith('.wb25')),count=len(actions),token=key)
        if token is not None and token!=key:raise ValueError('缓存已变更，请重新查看后再清理。')
        if auto or token is not None:
            for group in actions:
                try:_remove(group)
                except (OSError,ValueError):
                    if not auto:raise
        return value


def cache(root,token=None):
    """Manual preview and confirmation share the same protected set and ownership checks."""
    return _collect(root,token)


def sweep(root,*,exiting=False,models_only=False):
    """Best effort on startup, save, successful generation, switch and orderly shutdown."""
    if keep_cache() or not (root/'dev').is_dir():return
    try:return _collect(root,auto=True,exiting=exiting,models_only=models_only)
    except (OSError,ValueError,KeyError,AttributeError,TypeError,OverflowError,RecursionError):
        # Incomplete plan indexes or unavailable files must never block editing.
        return

