"""Additive PlayHome female editor deployment. Never replace native game files."""
import hashlib,os,re,json,shutil,subprocess,uuid,io
from pathlib import Path
from PIL import Image,ImageOps
import library as lib
from datetime import datetime
ROOT=Path(__file__).resolve().parent
from phconfig31 import PINS,PLUGINS
OUT=ROOT/'PlayHome作品'
CFG=ROOT/'ph_game.txt'
_last=[]
_material=None
BASE='UserData/Chara/female/律子.png'
DIR='UserData/FacePort3'
PLUG=('FacePort.PH.FemaleMaker.dll','FacePort.PH.M3.dll')
R=ROOT/'runtime/ph31'/''.join(PLUGINS[n][:16] for n in PLUG)
COMMON={'head.bin','head.png','head_spec.png','body.png','motion.bin'}
HAIR={'hair.bin','hair.png','clear.bin'}
EYES={'eye0.bin','eye1.bin','eyes.png'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(cond,err):
    if not cond:raise ValueError(err)
def ident(i):
    check(isinstance(i,str) and re.fullmatch('[a-f0-9]{16}',i),'未选择有效的 PlayHome 作品')
    return i
def card(i):return 'FacePort3_'+ident(i)+'.png'
def safe(root,rel):
    p=root
    for part in Path(rel).parts:
        check(part not in ('..','.') and ':' not in part and '/' not in part and '\\' not in part,'无效的相对路径')
        p=p/part
        check(not p.is_symlink() and not p.is_junction(),'不能写入链接或目录联接 '+str(p))
    return p
def diagnostics():return list(_last)
def material_check(g):
    global _material
    _material=None
    from ph31_tone31 import BODY_PATH,BODY_HASH,_stamp
    path=safe(g,BODY_PATH)
    ok=False
    if path.is_file():
        stamp=_stamp(path)
        with path.open('rb') as stream:ok=hashlib.file_digest(stream,'sha256').hexdigest()==BODY_HASH and stamp==_stamp(path)
        if ok:_material=path,stamp
    _last[:]=[x for x in _last if x['name']!=BODY_PATH]
    _last.append(dict(name=BODY_PATH,status='exact' if ok else 'incompatible'))
    check(ok,'PlayHome 身体材质版本不匹配，请核对游戏目录。')
def checked(value):
    _last.clear()
    v=str(value).strip().strip('"')
    check(re.match(r'^[A-Za-z]:[\\/]',v),'请先选择本机 PlayHome 根目录')
    g=Path(v).resolve(strict=True)
    check(g.is_dir() and (g/'Plugins').is_dir(),'需要 PlayHome 64 位和已启用的 IPA')
    for p,h in PINS.items():
        f=safe(g,p)
        valid=f.is_file() and sha(f)==h
        _last.append(dict(name=p,status='exact' if valid else 'incompatible'))
        check(valid,'PlayHome 游戏版本或律子底卡不一致 '+p)
    # Keep the last explicit material result only for the same unchanged file.
    # The texture reader always validates a new file independently.
    if _material:
        from ph31_tone31 import BODY_PATH,_stamp
        body=safe(g,BODY_PATH)
        if body==_material[0] and body.is_file() and _stamp(body)==_material[1]:
            _last.append(dict(name=BODY_PATH,status='exact'))
    for n in PLUG:
        check(safe(ROOT,'runtime/ph31/'+R.name+'/'+n).is_file() and sha(R/n)==PLUGINS[n],'PlayHome 组件不完整，请双击 FacePort.exe 重新启动。')
        f=safe(g,'Plugins/'+n)
        check(not f.exists() or (f.is_file() and sha(f)==sha(R/n)),'同名插件版本不同，已保护 '+n)
    return g
def default():return CFG.read_text('utf8').strip() if CFG.is_file() else ''
def guard_running():
    for exe in ('PlayHome64bit.exe','PlayHome32bit.exe','PlayHomeStudio64bit.exe','PlayHomeStudio32bit.exe'):
        found=subprocess.check_output(['tasklist.exe','/FO','CSV','/NH','/FI','IMAGENAME eq '+exe],creationflags=subprocess.CREATE_NO_WINDOW)
        check(exe.lower().encode() not in found.lower(),'请先退出 PlayHome 和影棚再操作。')
def make_card(stage,cover,dest):
    template=safe(checked(default()),BASE)
    check(sha(template)==PINS[BASE],'律子底卡校验失败')
    b=template.read_bytes()
    with Image.open(template) as im:size=im.size
    off=b.index(b'\0\0\0\0IEND\xaeB\x60\x82')+12
    if cover:img=lib._cover(lib.decode(cover))
    else:
        import ph31_view as ph_view
        img=ph_view.thumbnail(stage)
    img=ImageOps.fit(img.convert('RGBA'),size,method=Image.Resampling.LANCZOS)
    buf=io.BytesIO();img.save(buf,format='PNG')
    dest.write_bytes(buf.getvalue()+b[off:])
def json_bytes(obj):return json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode()
def export(stage,name,cover=None,source='',options=None):
    name=name.strip()
    check(0<len(name)<=48,'请填写 1 到 48 字人物姓名')
    met=json.loads((stage/'metrics.json').read_bytes())
    dyn=bool(met['drive']);hair=met['kind']=='hair'
    i=uuid.uuid4().hex[:16];dest=safe(ROOT,'PlayHome作品/'+i)
    dest.mkdir(parents=True)
    try:
        files=COMMON|(HAIR if hair else set())|(EYES if dyn else set())
        if hair and (stage/'neckguard.bin').is_file():
            files=files|{'neckguard.bin'}
        for f in files:shutil.copyfile(stage/f,dest/f)
        make_card(stage,cover,dest/card(i))
        text=f"{i}\nhair={int(not hair)}\nstatic={int(not dyn)}\nstrength={float(met['strength']):.7f}\nbody=1\nshader=body\n"
        (dest/'reload.txt').write_bytes(text.encode('ascii'))
        hashes={f:sha(dest/f) for f in sorted(files|{card(i),'reload.txt'})}
        shutil.copyfile(stage/'metrics.json',dest/'metrics.json')
        data=dict(id=i,name=name,created=datetime.now().isoformat(timespec='seconds'),source=source,files=hashes,
                  dynamic=dyn,hair=hair,options=options or {},version='M3.1')
        (dest/'record.json').write_bytes(json_bytes(data))
        return item(data)
    except BaseException:
        shutil.rmtree(dest);raise
def record(i):
    data=json.loads(safe(ROOT,'PlayHome作品/'+ident(i)+'/record.json').read_bytes())
    check(data['id']==i,'本地作品记录不一致')
    names=COMMON|{card(i),'reload.txt'}|(HAIR if data['hair'] else set())|(EYES if data['dynamic'] else set())
    if data['hair'] and 'neckguard.bin' in data['files']:names=names|{'neckguard.bin'}
    check(names==set(data['files']),'作品文件清单不完整')
    return data
def item(r,g=None):
    i=ident(r['id']);d=OUT/i
    installed=bool(g and (g/DIR/i/'installed.json').is_file() and (g/'UserData/Chara/female'/card(i)).is_file())
    return dict(id=i,dir=str(d),card=str(d/card(i)),name=r['name'],installed=installed,created=r['created'],dynamic=r['dynamic'],hair=r['hair'])
def pair(g,r):
    i=r['id']
    files={safe(g,DIR+'/'+i+'/'+k):h for k,h in r['files'].items()}
    files[safe(g,'UserData/Chara/female/'+card(i))]=r['files'][card(i)]
    return files
def manifest(g,r):
    # Keep the v3.0 installation record schema for old works and uninstall.
    return json_bytes(dict(id=r['id'],version='M3.0',paths={str(p.relative_to(g)):h for p,h in pair(g,r).items()}))
def owned(g):
    base=safe(g,DIR);path=safe(g,DIR+'/owned.json')
    if not path.exists():return {}
    d=json.loads(path.read_bytes())
    check(set(d)<=set(PLUG) and all(v==sha(R/k) for k,v in d.items()),'插件登记不一致，已停止')
    return d
def install(g,r):
    guard_running()
    i=r['id'];base=safe(g,DIR);dest=base/i
    paths=pair(g,r)
    check(not dest.exists() and not any(p.exists() for p in paths),'已存在同名卡或资源，未覆盖。')
    for p,h in paths.items():check(sha(safe(OUT,i+'/'+p.name))==h,'作品文件校验不符 '+p.name)
    plugins={k:sha(R/k) for k in PLUG if not (g/'Plugins'/k).exists()}
    owned(g)
    if base.exists() and not (base/'owned.json').exists():
        check(not any(base.iterdir()),'同名资源目录已有未登记文件，未写入。')
    if (base/'owned.json').exists():check(not plugins,'缺少已登记的插件，请核对游戏文件。')
    made=[];created=not base.exists()
    def add(p,data):
        with p.open('xb') as out:
            made.append(p);out.write(data)
    base.mkdir(exist_ok=True);dest.mkdir()
    try:
        for name,h in plugins.items():
            payload=(R/name).read_bytes()
            check(hashlib.sha256(payload).hexdigest()==h==PLUGINS[name],'安装组件校验失败')
            add(g/'Plugins'/name,payload)
        if not (base/'owned.json').exists():add(base/'owned.json',json_bytes(plugins))
        for path,h in paths.items():
            add(path,(OUT/i/path.name).read_bytes())
            check(sha(path)==h,'复制后校验失败 '+path.name)
        add(dest/'installed.json',manifest(g,r))
    except BaseException:
        for p in reversed(made):p.unlink(missing_ok=True)
        dest.rmdir()
        if created and not any(base.iterdir()):base.rmdir()
        raise
def verify(g,r):
    i=r['id'];dest=safe(g,DIR+'/'+i)
    check(safe(dest,'installed.json').read_bytes()==manifest(g,r),'安装登记与本地作品不符')
    for path,h in pair(g,r).items():
        check(path.is_file() and sha(path)==h,'游戏内副本有改动，已保护 '+path.name)
    for n in PLUG:check(sha(g/'Plugins'/n)==sha(R/n),'插件未安装或不匹配 '+n)
def remove(g,r):
    guard_running();verify(g,r)
    i=r['id'];base=safe(g,DIR);dest=base/i
    check({p.name for p in dest.iterdir()}==set(r['files'])|{'installed.json'},'目录中有未登记文件，已停止移除。')
    registered=owned(g)
    last=not any(p!=dest and p.is_dir() for p in base.iterdir())
    for p in pair(g,r):p.unlink()
    (dest/'installed.json').unlink();dest.rmdir()
    if last:
        for name in registered:(g/'Plugins'/name).unlink()
        (base/'owned.json').unlink(missing_ok=True)
        for n in ['session.log','session.ready']:
            f=safe(base,n)
            if f.is_file():f.unlink()
        if not any(base.iterdir()):base.rmdir()
def launch(g,r):
    guard_running();verify(g,r)
    subprocess.Popen([str(g/'PlayHome64bit.exe'),'-fpPHFemaleMaker','-fp3='+r['id']],cwd=g,
                     stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
def action(op,o):
    value=o.get('checkedGame','')
    if op=='list':
        try:g=checked(value)
        except (OSError,ValueError):g=None
        items=[]
        for p in OUT.glob('*/record.json'):
            try:items.append(item(record(p.parent.name),g))
            except (OSError,KeyError,ValueError):pass
        return dict(items=sorted(items,key=lambda x:x['created'],reverse=True),game=str(g or ''),verified=bool(g))
    r=record(o['id'])
    if op=='open':
        os.startfile(OUT/r['id']);return dict(message='已打开 PlayHome 作品目录。')
    g=checked(value)
    handlers={'install':(install,'已安装。可启动女编。'),'remove':(remove,'已移除游戏内副本，工作台作品保留。'),'launch':(launch,'正在启动律子女编并载入人物。')}
    fn,msg=handlers[op]
    fn(g,r)
    return dict(message=msg)
