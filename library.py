"""Workbench18. Independent local library and confirmed, checked game writes."""
import base64,csv,hashlib,io,json,os,re,shutil,struct,sys,uuid,zipfile
from copy import copy
from contextlib import contextmanager
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime/src'))
from package import parse,pack,unpack,RES
from datetime import datetime
OUT=ROOT/'成品'
CAT={}
def stamp():return datetime.now().strftime('%Y%m%d-%H%M%S-%f')
def safe(s,limit=70):
    if not isinstance(s,str) or not s.strip() or len(s)>limit or re.search(r'[<>:"/\\|?*\x00-\x1f]',s) or s.endswith(('.',' ')) or re.match(r'^(con|prn|aux|nul|com\d|lpt\d)(\.|$)',s,re.I):
        raise ValueError('文件名为空、过长或包含 Windows 禁用字符')
    return s
def decode(s):return base64.b64decode(s,validate=True) if s else None
def validate(raw):
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('需要 HS2 PNG 人物卡')
    try:
        prefix,h,b=parse(raw)
        param=unpack(b['Parameter'])
        name=param['fullname']
        c=b['Custom']
        face=unpack(c[4:4+int.from_bytes(c[:4],'little')])
        if len(face['shapeValueFace'])!=59:raise ValueError()
        return prefix,h,b,face
    except Exception:raise ValueError('不是兼容的 HS2 人物卡，未修改文件')
def _cover(raw):
    try:
        with Image.open(io.BytesIO(raw),formats=('PNG','JPEG')) as im:
            if im.width*im.height>25000000:raise ValueError('封面超过 2500 万像素，请缩小后重试')
            im.load()
            return ImageOps.exif_transpose(im).convert('RGBA')
    except (OSError,Image.DecompressionBombError) as exc:
        raise ValueError('封面损坏或格式不支持，请使用 PNG 或 JPEG 图片') from exc

def validate_cover(raw):
    """Decode once before any slow build starts, including truncated files."""
    if raw:_cover(raw).close()

def edit_card(raw,name,cover=None):
    prefix,h,b,_=validate(raw)
    pa=unpack(b['Parameter'])
    if pa['fullname']!=name:
        if not isinstance(name,str) or not name.strip() or len(name)>48:raise ValueError('请填写 1–48 字的游戏内姓名')
        pa['fullname']=name
        b['Parameter']=pack(pa)
    elif not cover:return raw
    i=8
    while True:
        tag=raw[i+4:i+8];i+=12+int.from_bytes(raw[i:i+4],'big')
        if tag==b'IEND':break
    if not raw[i:].startswith(prefix):raise ValueError('PNG 尾部无效')
    pic=raw[:i]
    if cover:
        with _cover(cover) as im, Image.open(io.BytesIO(raw)) as card:
            if card.width*card.height>25000000:raise ValueError('原卡封面超过 2500 万像素')
            image=ImageOps.fit(im,card.size)
            buf=io.BytesIO();image.save(buf,format='PNG');pic=buf.getvalue()
    uid=raw[i+len(prefix):i+len(prefix)+36]
    payload=bytearray()
    for item in sorted(h['lstInfo'],key=lambda e:e['pos']):
        block=b[item['name']]
        item.update(pos=len(payload),size=len(block));payload.extend(block)
    head=pack(h)
    out=pic+prefix+uid+struct.pack('<I',len(head))+head+struct.pack('<Q',len(payload))+payload
    if validate(out)[2]!=b:raise ValueError('人物卡读回不一致')
    return out
def _references(blocks):
    if 'KKEx' not in blocks:return []
    extra=unpack(blocks['KKEx']) or {}
    field=extra.get(RES)
    if not field:return []
    return [unpack(r) for r in (field[1] or {}).get('info',[])]

def info(raw):
    _,_,b,f=validate(raw)
    refs=_references(b)
    guid=next((r['ModID'] for r in refs if r.get('Property')=='ChaFileFace.headId'),'')
    slots=[str(r['Slot']) for k in ('ChaFileFace.headId','ChaFileFace.skinId') for r in refs
           if guid and r.get('Property')==k and r.get('ModID')==guid]
    return dict(slots=slots,name=unpack(b['Parameter'])['fullname'],guid=guid,skin=f['skinId'],head=f['headId'])

def manifest(path):
    with zipfile.ZipFile(path) as z:
        if z.namelist().count('manifest.xml')!=1 or z.getinfo('manifest.xml').file_size>131072:raise ValueError()
        x=ET.fromstring(z.read('manifest.xml'))
    registration=x.find('faceSkinInfo')
    slots=[] if registration is None else [registration.get('headID'),registration.get('skinID')]
    return dict(name=x.findtext('name') or getattr(path,'stem',''),guid=x.findtext('guid') or '',slots=slots)
def rename_mod(raw,name):
    safe(name)
    if len(raw)>LIMIT:raise ValueError('Mod 文件超过 200 MiB，请降低贴图分辨率后重试')
    buf=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src,zipfile.ZipFile(buf,'w') as dst:
        if sum(i.file_size for i in src.infolist())>LIMIT:raise ValueError('Mod 解包后超过 200 MiB，请降低贴图分辨率后重试')
        if src.namelist().count('manifest.xml')!=1 or src.getinfo('manifest.xml').file_size>131072:
            raise ValueError('无法核验 Mod 清单')
        for i in src.infolist():
            if i.filename=='manifest.xml':
                xml=ET.fromstring(src.read(i))
                field=xml.find('name')
                if field is None:field=ET.SubElement(xml,'name')
                field.text=name
                data=ET.tostring(xml,encoding='utf-8')
                dst.writestr(copy(i),data)
            else:
                with src.open(i) as source,dst.open(copy(i),'w') as target:
                    shutil.copyfileobj(source,target,1024**2)
    if buf.tell()>LIMIT:raise ValueError('重命名后的 Mod 超过 200 MiB')
    return buf.getvalue()

PROPERTIES={210:'ChaFileFace.headId',211:'ChaFileFace.skinId',
            300:'ChaFileHair.HairBack',231:'ChaFileBody.skinId'}
HAIR=('local.faceport.w18.','local.faceport.w175.')
PREFIXES=HAIR+('local.faceport.w18bald.','local.faceport.w175bald.')
LIMIT=200*1024**2

def _ours(guid):
    return isinstance(guid,str) and guid.startswith('local.faceport.') and len(guid)>len('local.faceport.')

def _direct(p):
    if not p.is_absolute() or p.resolve()!=p or p.is_symlink() or p.is_junction():
        raise ValueError('跳过重定向路径，请选择真实目录')
    return p

def paths(game):
    game=_direct(game)
    card=_direct(game/'UserData/chara/female')
    mod=_direct(game/'mods')
    _direct(mod/'FacePort')
    return card,mod

def _game_idle():
    if os.name!='nt':raise ValueError('游戏写入仅支持 Windows')
    import ctypes as ct
    from ctypes import wintypes as w
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    class Process(ct.Structure):
        _fields_=[('size',w.DWORD),('usage',w.DWORD),('pid',w.DWORD),
                  ('heap',ct.c_size_t),('module',w.DWORD),('threads',w.DWORD),
                  ('parent',w.DWORD),('priority',w.LONG),('flags',w.DWORD),('exe',w.WCHAR*260)]
    snapshot=kernel.CreateToolhelp32Snapshot
    snapshot.argtypes=[w.DWORD,w.DWORD];snapshot.restype=w.HANDLE
    handle=snapshot(0x02,0)
    if handle==ct.c_void_p(-1).value:raise ValueError('无法核实游戏进程，未写入游戏目录')
    try:
        first,nxt=kernel.Process32FirstW,kernel.Process32NextW
        for fn in (first,nxt):
            fn.argtypes=[w.HANDLE,ct.POINTER(Process)];fn.restype=w.BOOL
        row=Process();row.size=ct.sizeof(row)
        if not first(handle,ct.byref(row)):raise ValueError('无法读取游戏进程')
        while True:
            if row.exe.lower() in {'honeyselect2.exe','honeyselect2vr.exe','studioneov2.exe'}:
                raise ValueError('请先退出 HS2 和 Studio，游戏文件未修改')
            if not nxt(handle,ct.byref(row)):
                if ct.get_last_error()!=18:raise ValueError('游戏进程核验未完成')
                break
    finally:kernel.CloseHandle(w.HANDLE(handle))

@contextmanager
def _game_write(game):
    # Hold the same Windows FileShare.None lock as the N and D launchers.
    import ctypes
    from ctypes import wintypes
    lock=_direct(ROOT.parent/'FacePort-HS2.lock')
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        create=kernel.CreateFileW
        create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                         wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype=wintypes.HANDLE
        h=create(str(lock),0xC0000000,0,None,4,0x80,None)
        if h==ctypes.c_void_p(-1).value:raise ValueError('游戏文件正在被其他任务使用或无法加锁，请稍后重试')
        def release():kernel.CloseHandle(wintypes.HANDLE(h))
    else:
        # Portable lock for running isolated directory checks outside Windows.
        import fcntl
        fd=lock.open('a+b')
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            fd.close()
            raise ValueError('游戏文件正在被其他任务使用')
        release=fd.close
    try:
        paths(game)
        if not (game/'HoneySelect2.exe').is_file() or not (game/'UserData').is_dir() or not (game/'mods').is_dir():
            raise ValueError('游戏路径已失效，请重新核验')
        _game_idle()
        yield
    finally:release()

def _file_id(path):
    s=_direct(path).stat()
    return (str(path),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def _items(root,suffix):
    def fail(error):raise error
    if not _direct(root).exists():return
    for folder,dirs,files in os.walk(root,onerror=fail):
        # Do not traverse junctions or symlinks into an unrelated library.
        for name in dirs:
            _direct(Path(folder)/name)
        for name in files:
            if name.lower().endswith(suffix):yield _direct(Path(folder)/name)

def _csv_registrations(z):
    for file in z.infolist():
        key=file.filename.lower().replace('\\','/')
        if not key.endswith('.csv') or 'characustom/' not in key:continue
        if file.file_size>16*1024**2:raise ValueError('Mod 注册表过大，无法检查编号冲突')
        lines=z.read(file).decode('utf-8-sig',errors='replace').splitlines()
        rows=[r for r in csv.reader(lines) if r]
        if len(rows)<5 or not rows[0][0].strip().isdigit():continue
        category=int(rows[0][0])
        if category in PROPERTIES:
            for row in rows[4:]:
                if row[0].strip().isdigit():yield category,int(row[0]),dict(zip(rows[3],row))

def _profile(z):
    regs={}
    for cat,slot,_ in _csv_registrations(z):
        if cat in regs:raise ValueError('Mod 注册表有重复类别')
        regs[cat]=slot
    return regs

def _full_pair(raw,mod):
    card=info(raw)
    pkg=manifest(mod)
    guid=card['guid']
    if not _ours(guid) or guid!=pkg['guid'] or len(card['slots'])!=2 or card['slots']!=pkg['slots']:
        raise ValueError('人物卡与 Mod 的 GUID 或头型、皮肤编号不匹配')
    with zipfile.ZipFile(mod) as z:
        regs=_profile(z)
        if not {210,211}<=set(regs) or [str(regs[c]) for c in (210,211)]!=card['slots']:
            raise ValueError('Mod 头型与皮肤注册不一致')
        if guid.startswith(PREFIXES):
            expected=set(PROPERTIES) if guid.startswith(HAIR) else {210,211,231}
            if set(regs)!=expected:raise ValueError('头型、皮肤、身体或头发的注册项不完整')
            xml=ET.fromstring(z.read('manifest.xml'))
            if xml.find('faceSkinInfo').get('headGUID')!=guid:raise ValueError('Mod 内部头型引用不一致')
            for cat,_,row in _csv_registrations(z):
                if cat==211 and row.get('HeadID')!=card['slots'][0]:raise ValueError('皮肤关联的头型不一致')
                if 'abdata/'+row.get('MainAB','') not in z.namelist():raise ValueError('Mod 缺少注册资源')
        refs=[r for r in _references(validate(raw)[2]) if r.get('ModID')==guid]
        for ref in refs:
            cat=ref.get('CategoryNo')
            if cat in PROPERTIES and (ref.get('Slot')!=regs.get(cat) or ref.get('Property')!=PROPERTIES[cat]):
                raise ValueError('人物卡与 Mod 的身体、头发或皮肤引用不一致')
        if guid.startswith(PREFIXES) and sorted(regs)!=sorted(r['CategoryNo'] for r in refs if r.get('CategoryNo') in PROPERTIES):
            raise ValueError('本版人物卡引用不完整')
        assets={k.lower().replace('\\','/') for k in z.namelist() if k.lower()!='manifest.xml' and not k.endswith('/')}
    return guid,set(regs.items()),assets

def _scoped(folder,scope):
    # Local duplicates are independent exports. Game Mods share a single registry.
    return (scope,str(folder.parent) if scope=='本地' else '')

def scan(game=None):
    root=_direct(OUT)
    rows=[];catalog={};groups={};used={}
    scopes=[(root,'*/*','本地')]
    if game is not None:
        card,mod=paths(game)
        scopes.extend([(card,'**/*.png','游戏'),(mod,'**/*.zipmod','游戏')])
    for folder,pattern,scope in scopes:
        for p in folder.glob(pattern):
            suffix=p.suffix.lower()
            if suffix not in ('.png','.zipmod') or not p.is_file():continue
            try:
                sig=_file_id(p)
                if suffix=='.zipmod':
                    meta=manifest(p)
                    if not _ours(meta['guid']):continue
                else:
                    if sig[3]>160*1024**2:continue
                    meta=info(p.read_bytes())
                if sig!=_file_id(p):continue
            except Exception:continue
            key=hashlib.sha256(repr((sig,str(game),scope)).encode()).hexdigest()
            catalog[key]=(p,game,scope,sig)
            row=dict(key=key,file=p.stem,kind=suffix,scope=scope,size=sig[3],
                     path=str(p.relative_to(OUT if scope=='本地' else game)),**meta)
            own=_ours(row['guid'])
            row.update(related=[],canPair=False,canInstall=False,canDelete=own or scope=='本地',peerKey=None)
            rows.append(row)
            if not own:
                row['state']='其他头模' if row['guid'] else '原生'
                continue
            address=_scoped(p,scope)
            groups.setdefault((address,row['guid']),[]).append(row)
            if suffix=='.zipmod':
                try:
                    with zipfile.ZipFile(p) as z:regs=_profile(z)
                    for c,v in regs.items():used.setdefault((address,c,v),set()).add(row['guid'])
                    row['registered']=list(regs.items())
                except Exception:row['registered']=[]
    for (address,_),group in groups.items():
        mods=[v for v in group if v['kind']=='.zipmod']
        cards=[v for v in group if v['kind']=='.png']
        for row in group:
            png=row['kind']=='.png'
            row['related']=[v['path'] for v in (mods if png else cards)]
            if not png and cards:row['canDelete']=False
        reason=''
        if not mods:reason='缺少 Mod'
        elif len(mods)>1:reason='GUID 重复'
        elif not mods[0]['registered']:reason='注册异常'
        elif any(len(used.get((address,c,v),()))>1 for c,v in mods[0]['registered']):reason='编号冲突'
        elif not cards:reason='未关联人物卡'
        if reason:
            for row in group:row['state']=reason
            continue
        # Check every card independently. A valid shared sibling cannot vouch
        # for another card's body, back-hair or extended references.
        mod=mods[0]
        shared=len(cards)>1
        problems=0
        for row in cards:
            try:
                _full_pair(catalog[row['key']][0].read_bytes(),catalog[mod['key']][0])
                row['state']='共享匹配' if shared else '匹配'
            except Exception as ex:
                problems+=1
                row.update(state='引用不一致',reason=str(ex))
        mod['state']='引用不一致' if problems else ('共享匹配' if shared else '匹配')
        if problems:mod['reason']=f'{len(cards)} 张关联人物卡中有 {problems} 张未通过校验'
        if not shared and not problems:
            for a,b in [(cards[0],mod),(mod,cards[0])]:
                a.update(canPair=True,canInstall=a['scope']=='本地' and game is not None,peerKey=b['key'])
    CAT.clear();CAT.update(catalog)
    return sorted(rows,key=lambda r:r['path'],reverse=True)
def get(key,game):
    if key not in CAT:raise ValueError('请刷新文件列表')
    p,g,scope,sig=CAT[key]
    try:identity=_file_id(p)
    except OSError as exc:raise ValueError('文件已移除或暂无法读取，请刷新') from exc
    if g!=game or identity!=sig:raise ValueError('文件或目录已变化，请刷新')
    if sig[3]>LIMIT:raise ValueError('文件超过 200 MiB，请先降低资源大小')
    return p,scope

def write_new(p,raw):
    _direct(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    try:f=_direct(p).open('xb')
    except FileExistsError:raise ValueError('同名文件已存在，未覆盖：'+str(p))
    try:
        with f:f.write(raw)
        if p.read_bytes()!=raw:raise IOError('写入校验失败')
    except Exception:
        p.unlink(missing_ok=True)
        raise

def _remove_if_same(path,raw):
    if _direct(path).read_bytes()!=raw:raise ValueError('文件已发生变化，操作中止')
    path.unlink()

def _copy(files):
    created=[]
    try:
        for target,payload in files:
            write_new(target,payload)
            created.append((target,payload))
    except Exception:
        for target,payload in reversed(created):_remove_if_same(target,payload)
        raise

def _conflicts(mod,guid,slots,assets):
    for p in _items(mod,'.zipmod'):
        try:
            with zipfile.ZipFile(p) as z:
                paths={n.lower().replace('\\','/') for n in z.namelist()}
                if assets.intersection(paths):raise ValueError('内部资源路径冲突：'+p.name)
                for i in z.infolist():
                    if i.filename.lower().endswith('manifest.xml'):
                        if i.file_size>1024**2:raise ValueError('无法核验 Mod 清单：'+p.name)
                        if guid.lower().encode() in z.read(i).lower():raise ValueError('游戏中已存在相同 GUID：'+p.name)
                if any((cat,slot) in slots for cat,slot,_ in _csv_registrations(z)):
                    raise ValueError('游戏中的注册编号冲突：'+p.name)
        except (OSError,zipfile.BadZipFile) as e:raise ValueError('无法核对游戏 Mod：'+p.name) from e

def install(game,folder):
    """Called directly only by the explicit generation/install checkbox."""
    with _game_write(game):
        matches=list(_direct(folder).glob('*.png'))
        mods=list(folder.glob('*.zipmod'))
        if len(matches)!=1 or len(mods)!=1:raise ValueError('请选择只有一张人物卡和一个 Mod 的成品目录')
        return _install(game,matches[0],mods[0])

def _install(game,png,zipmod):
    card,mod=paths(game)
    raw,payload=_direct(png).read_bytes(),_direct(zipmod).read_bytes()
    guid,slots,assets=_full_pair(raw,io.BytesIO(payload))
    dest=mod/'FacePort'/zipmod.name
    target=card/png.name
    if _direct(target).exists() or _direct(dest).exists():raise ValueError('同名文件已存在，未覆盖')
    _conflicts(mod,guid,slots,assets)
    _game_idle()
    _copy([(dest,payload),(target,raw)])
    return '已安装到游戏目录\n'+str(target)+'\n'+str(dest)

def _backup(files,reason='编辑'):
    folder=_direct(ROOT/'回收站'/stamp())
    folder.mkdir(parents=True,exist_ok=False)
    for p,raw in files:write_new(folder/p.name,raw)
    paths='\n'.join(str(p) for p,_ in files)
    write_new(folder/'原路径.txt',paths.encode('utf8'))
    records=[{'path':str(p),'sha256':hashlib.sha256(raw).hexdigest()} for p,raw in files]
    write_new(folder/'backup.json',json.dumps(dict(reason=reason,files=records),ensure_ascii=False).encode('utf8'))
    return folder

def _target_scope(p,game):
    if not p.is_absolute() or p.suffix.lower() not in ('.png','.zipmod') or '..' in p.parts:
        raise ValueError('原路径无效')
    # A pre-existing card may have a longer name than the editor permits.
    safe(p.stem,255-len(p.suffix))
    if p.parent.parent==OUT:
        _direct(p)
        return '本地'
    if game is not None:
        root=paths(game)[0 if p.suffix.lower()=='.png' else 1]
        if p.is_relative_to(root):
            _direct(p)
            return '游戏'
    return '其他目录'

def _backups(game):
    root=_direct(ROOT/'回收站')
    if not root.exists():return
    for folder in sorted(root.iterdir(),reverse=True):
        if not re.fullmatch(r'\d{8}-\d{6}-\d{6}',folder.name):continue
        try:
            meta=_direct(folder/'backup.json')
            if not meta.is_file() or meta.stat().st_size>65536:continue
            raw=meta.read_bytes()
            note=json.loads(raw)
            records=note['files']
            if len(records) not in (1,2):continue
            paths0=[Path(r['path']) for r in records]
            if len(set(p.suffix.lower() for p in paths0))!=len(records):continue
            scopes={_target_scope(p,game) for p in paths0}
            if len(scopes)!=1:continue
            scope=scopes.pop()
            sigs=[_file_id(folder/p.name) for p in paths0]
            if any(sig[3]>LIMIT for sig in sigs):continue
            key=hashlib.sha256(raw+repr((sigs,str(game))).encode()).hexdigest()
            problem=''
            if scope=='其他目录':problem='请先核验原游戏目录，或将备份复制到本地。'
            elif any(p.exists() for p in paths0):problem='原位置已有同名文件，可另存本地副本。'
            row=dict(key=key,scope=scope,stamp=folder.name,reason=note['reason'],
                     path=' · '.join(p.name for p in paths0),size=sum(i[3] for i in sigs),
                     targets=[str(p) for p in paths0],blocked=problem)
        except (OSError,ValueError,KeyError,TypeError):continue
        yield row,folder,records

def _restore_check(files,game):
    # Never reintroduce a second Mod with the same internal names or slots.
    png=next((b for p,b in files if p.suffix.lower()=='.png'),None)
    mod=next((b for p,b in files if p.suffix.lower()=='.zipmod'),None)
    if game is not None:
        cards,mods=paths(game)
    else:
        cards=mods=files[0][0].parent
        if any(p.parent!=cards for p,_ in files):raise ValueError('配套文件所在目录不一致')
    if png is not None:card=info(png)
    if mod is not None:
        desc=manifest(io.BytesIO(mod))
        guid=desc['guid']
        if not _ours(guid):raise ValueError('仅可恢复 FacePort Mod')
        with zipfile.ZipFile(io.BytesIO(mod)) as z:
            regs=_profile(z)
            if not {210,211}<=set(regs) or [str(regs[c]) for c in (210,211)]!=desc['slots']:
                raise ValueError('备份的 Mod 注册不完整')
            if guid.startswith(PREFIXES):
                expected=set(PROPERTIES) if guid.startswith(HAIR) else {210,211,231}
                if set(regs)!=expected:raise ValueError('备份的 Mod 注册与版本不一致')
            assets={i.lower().replace('\\','/') for i in z.namelist() if i.lower()!='manifest.xml' and not i.endswith('/')}
        if png is not None:_full_pair(png,io.BytesIO(mod))
        _conflicts(mods,guid,set(regs.items()),assets)
        for peer in _items(cards,'.png'):
            other=peer.read_bytes()
            if guid.encode() not in other:continue
            try:meta=info(other)
            except ValueError:continue
            if meta['guid']==guid:_full_pair(other,io.BytesIO(mod))
    elif png is not None and _ours(card['guid']):
        matches=[]
        for peer in _items(mods,'.zipmod'):
            try:pkg=manifest(peer)
            except (ValueError,OSError,zipfile.BadZipFile,ET.ParseError):continue
            if pkg['guid']==card['guid']:matches.append(peer)
        if len(matches)>1:raise ValueError('多个 Mod 使用相同 GUID，请先检查游戏目录。')
        if matches:_full_pair(png,matches[0])
        elif game is not None:raise ValueError('游戏内缺少配套 Mod，请先恢复 Mod。')

def _restore(game,o,verify_game):
    selected=next((x for x in _backups(game) if x[0]['key']==o.get('key')),None)
    if not selected:raise ValueError('备份或目录已变化，请刷新回收站')
    row,folder,records=selected
    local=o.get('asLocal') is True
    if not local and row['blocked']:raise ValueError(row['blocked'])
    files=[]
    dest=_direct(OUT/stamp()) if local else None
    for record in records:
        p=Path(record['path'])
        raw=_direct(folder/p.name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['sha256']:
            raise ValueError('备份校验未通过，未恢复任何文件')
        files.append((dest/p.name if local else p,raw))
    if local or row['scope']=='本地':
        _restore_check(files,None)
        _copy(files)
    else:
        if game is None or str(game)!=o.get('checkedGame'):raise ValueError('请重新核验游戏目录')
        if verify_game:verify_game(game)
        with _game_write(game):
            _restore_check(files,game)
            _game_idle()
            _copy(files)
    return ('已另存到本地' if local else '已还原至原位置')+'\n'+'\n'.join(str(p) for p,_ in files)

def _selected_pair(game,o):
    row=next((r for r in scan(game) if r['key']==o['key']),None)
    if not row or not row['canPair'] or row['peerKey']!=o.get('peerKey'):
        raise ValueError('配套文件已变化、缺失或由多张卡共享，请刷新并重新选择')
    p,_=get(o['key'],game)
    other,_=get(row['peerKey'],game)
    return (p,other) if p.suffix.lower()=='.png' else (other,p)

def _rename_pair(png,mod,name,ingame):
    originals=[(p,p.read_bytes()) for p in (png,mod)]
    _full_pair(originals[0][1],io.BytesIO(originals[1][1]))
    moves=[(p,p.with_name(safe(name)+p.suffix),b) for p,b in originals]
    moves=[(p,t,b) for p,t,b in moves if p!=t]
    if not moves:raise ValueError('两份文件已使用这个名称')
    if any(_direct(t).exists() for _,t,_ in moves):raise ValueError('同名文件已存在，未覆盖')
    backup=_backup(originals,'关联改名')
    if ingame:_game_idle()
    _copy([(t,b) for _,t,b in moves])
    removed=[]
    try:
        for p,_,b in moves:
            _remove_if_same(p,b)
            removed.append((p,b))
    except Exception:
        for p,b in removed:write_new(p,b)
        for _,t,b in moves:_remove_if_same(t,b)
        raise
    return '人物卡与 Mod 已关联改名，内部引用保持不变。备份于 '+str(backup)

def _delete_allowed(game,p,scope,meta):
    if scope=='游戏' and not _ours(meta['guid']):
        raise ValueError('仅可移除游戏中的 FacePort 文件')
    if p.suffix.lower()=='.png':
        if scope=='游戏' and len(meta['slots'])!=2:raise ValueError('人物卡引用不完整，请先核实来源')
        return
    guid=meta['guid']
    if not _ours(guid):raise ValueError('仅可移除 FacePort Mod')
    # Scan every serialized character, including cards using this Mod only for hair or body skin.
    folder=game/'UserData/chara' if scope=='游戏' else OUT
    token=guid.lower().encode()
    for card in _items(folder,'.png'):
        if token not in card.read_bytes().lower():continue
        if scope=='本地' and card.parent!=p.parent:
            # A full copied export owns a separate Mod, even when the GUID is unchanged.
            independent=False
            for other in card.parent.glob('*.zipmod'):
                try:
                    _full_pair(card.read_bytes(),_direct(other))
                    independent=manifest(other)['guid']==guid
                except (OSError,ValueError,KeyError,zipfile.BadZipFile):continue
                if independent:break
            if independent:continue
        raise ValueError('仍有人物卡引用此 Mod，已保留：'+str(card.relative_to(folder)))

def _change(game,o,p,scope):
    action=o['op']
    if action in ('install','pair'):
        png,mod=_selected_pair(game,o)
        if action=='install':
            if scope!='本地':raise ValueError('请先选择本地成品')
            return _install(game,png,mod)
        return _rename_pair(png,mod,o['file'],scope=='游戏')
    raw=p.read_bytes()
    png=p.suffix.lower()=='.png'
    meta=info(raw) if png else manifest(io.BytesIO(raw))
    if not png and not _ours(meta['guid']):raise ValueError('仅管理 FacePort Mod')
    if action=='delete':_delete_allowed(game,p,scope,meta)
    elif action=='edit':
        target=_direct(p.with_name(safe(o['file'])+p.suffix))
        if target!=p and target.exists():raise ValueError('同名文件已存在，未覆盖')
        data=edit_card(raw,o['name'],decode(o.get('cover'))) if png else rename_mod(raw,o['name'])
        after=info(data) if png else manifest(io.BytesIO(data))
        if (meta['guid'],meta['slots'])!=(after['guid'],after['slots']):raise ValueError('编辑改变了内部引用，取消写入')
    else:raise ValueError('未知操作')
    backup=_backup([(p,raw)],'移除' if action=='delete' else '编辑')
    if scope=='游戏':_game_idle()
    get(o['key'],game)
    if action=='delete':
        _remove_if_same(p,raw)
        return '已移至 '+str(backup)
    if target==p:
        temp=p.with_name(uuid.uuid4().hex+'.tmp')
        write_new(temp,data)
        try:
            if _direct(p).read_bytes()!=raw:raise ValueError('文件已变化，请刷新')
            os.replace(temp,p)
        finally:
            if temp.exists():_remove_if_same(temp,data)
    else:
        write_new(target,data)
        try:_remove_if_same(p,raw)
        except Exception:
            _remove_if_same(target,data)
            raise
    return '编辑已保存，原件备份于 '+str(backup)

def _card_details(raw):
    meta=info(raw)
    with Image.open(io.BytesIO(raw),formats=('PNG',)) as im:
        if im.width*im.height>25000000:raise ValueError('原卡封面超过 2500 万像素')
        im.thumbnail((175,225))
        buf=io.BytesIO()
        im.save(buf,format='PNG')
        meta['pic']=base64.b64encode(buf.getvalue()).decode()
    return meta

def manage(game,o,verify_game=None):
    op=o['op']
    if op=='list':return scan(game)
    if op=='backups':return [row for row,_,_ in _backups(game)]
    if op=='inspect':return _card_details(decode(o['raw']))
    if op!='read' and o.get('confirmed') is not True:raise ValueError('请先确认本次文件操作')
    if op=='restore':return _restore(game,o,verify_game)
    if op=='import':
        raw=decode(o['raw'])
        f=_direct(OUT)/stamp()/(safe(o['file'])+'.png')
        data=edit_card(raw,o.get('name',info(raw)['name']),decode(o.get('cover')))
        write_new(f,data)
        return '已另存 '+str(f)
    p,scope=get(o['key'],game)
    if op=='read':
        if p.suffix.lower()=='.zipmod':return manifest(p)
        return _card_details(p.read_bytes())
    if op=='copy':
        files=_selected_pair(game,o) if o.get('paired') is True else (p,)
        dest=_direct(OUT)/stamp()
        dest.mkdir(parents=True,exist_ok=False)
        _copy([(dest/q.name,q.read_bytes()) for q in files])
        return '已复制到 '+str(dest)
    if op=='install' or scope=='游戏':
        if game is None or str(game)!=o.get('checkedGame'):raise ValueError('游戏路径已变，请重新核验')
        if verify_game:verify_game(game)
        with _game_write(game):
            p,scope=get(o['key'],game)
            return _change(game,o,p,scope)
    return _change(game,o,p,scope)
