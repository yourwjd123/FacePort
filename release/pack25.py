"""Build the Windows x64 distribution from explicit, reviewable paths only."""
from pathlib import Path
import re,sys,struct,zipfile,hashlib,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from integrity25 import check_resources
from pins25 import PINS
from updates25 import version
if not __debug__:raise RuntimeError('assertions required')
check_resources()
v=(root/'setup/version.txt').read_text('ascii').strip()
assert version(v)==(4,0,0)
dist=root/'release'/'win-x64'
dist.mkdir(exist_ok=True)
assert dist==dist.resolve()
target=dist/f'FacePort-{v}-win-x64.zip'
modules="""binding40 mapping40 expression40 ph_library phconfig31 ph31_build ph31_clear ph31_color ph31_eyes ph31_hair ph31_neck ph31_neckguard ph31_partial ph31_streams ph31_surface ph31_tone31 ph31_view tone29 checks29 compat28 depth28 recut28 density28 anchor22 audit bald_band body boundary20 bridge capture collar22 cutplan d5 diagnostic20
editor engine fair fit4 flanks fringe front_merge front24 fusion geometry hairclear21 hairfield24 importer inspect_mesh
inspect_pose integrity25 landmarks library lockgroups longcut mesh11 mips miwa24 nape nape23 nape_art native_skin
native09 native22 neck_angles neck_intersections neck16 neck20 neckchannels neckshade physics24 pins25 posterior preview projects proportion23
provenance quality roof seam21 size24 sleeve strand throat updates25 workbench"""
hair_modules=['hair26.py','hairguard26.py','hairtone26.py']
pose_modules=['pose27.py','binocular27.py']
paths=['FacePort.exe','faceport.ico','README.txt','app.js','live28.js','manage.js','renderer.js','desk.css','library.css',
       'index.html','manage.html','launcher/runtime.py','setup/version.txt','setup/probe.py','setup/win64.lock',
       *(m+'.py' for m in modules.split()),*hair_modules,*pose_modules,*PINS]
from phconfig31 import PLUGINS
assert len(PLUGINS)==2
assert {'assets/bind40.npz','assets/expr40.npz'} <= PINS.keys()
assert len(paths)==len(set(i.lower() for i in paths))
# The M2.5 and M2.7 launchers validate all entries before applying a release.
managed = re.compile(r'(?:FacePort\.exe|faceport\.ico|README\.txt|[\w-]+\.(?:py|css|html|js)|launcher/runtime\.py|setup/(?:probe\.py|version\.txt|win64\.lock|files\.sha256)|runtime/src/(?:package|verify)\.py|assets/[\w-]+\.(?:npz|png|npy)|(?:drivers/generic|templates)/[\w-]+\.py)')
assert all(managed.fullmatch(name) for name in paths),[n for n in paths if not managed.fullmatch(n)]
sha=lambda b:hashlib.sha256(b).hexdigest()
def get(n):
    f=root/n
    assert f.resolve()==f and not f.is_symlink() and f.is_file()
    assert not re.search(r'(?i)(\.glb|\.zipmod|\.dpapi|\.cs|\.zip|\.xml|\.pyc|\.log|\.pdb)$|(^|/)(qa|private|dev|game.txt|H\d+|inputs|reference|calibrations|\.venv|py312)(/|$)',n)
    b=f.read_bytes()
    if f.suffix.lower() in ('.js','.html','.css','.txt','.lock','.py'):
        s=b.decode('utf8')
        assert not re.search(r'(?i)([A-Z]:[\\/]Users[\\/]|[A-Z]:[\\/]AI_Work[\\/]|F:[\\/]games[\\/]|<RSAKeyValue>|gh[pousr]_[a-zA-Z0-9]{25})',s),n
    return b
content={n:get(n) for n in sorted(paths)}
exe=content['FacePort.exe']
for name,digest in PLUGINS.items():
    plugin=(root/'ph_runtime'/name).read_bytes()
    assert sha(plugin)==digest and plugin in exe
pe=struct.unpack_from('<I',exe,60)[0]
assert exe[pe:pe+6]==b'PE\0\0\x64\x86' and struct.unpack_from('<H',exe,pe+24+68)[0]==2
key=(root/'launcher/updates.xml').read_bytes()
assert sha(key)=='283f1f7bee5e55ce10833b666732f749d1558c005bc4d24ddd6660789870aabf'
assert key in exe and b'<D>' not in exe
assert b'version="4.0.0.0"' in exe and 'FacePort M4.0'.encode('utf-16le') in exe
for name in ('index.html','README.txt'):
    assert 'FacePort M4.0' in content[name].decode(),name
assert len(content['setup/win64.lock'].splitlines())==18
assert 'PENDING' not in (root/'launcher/Bootstrap.cs').read_text('utf8')
for path,payload in content.items():
    if path.endswith('.py'):compile(payload,path,'exec')
for n in ['setup/win64.lock','setup/probe.py']:
    assert sha(content[n]).encode('utf-16le') in exe
manifest=''.join(sha(b)+'  '+n+'\n' for n,b in content.items()).encode()
(root/'setup/files.sha256').write_bytes(manifest)
content['setup/files.sha256']=manifest
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for n,b in content.items():
        entry=zipfile.ZipInfo(n,date_time=(2026,1,1,0,0,0))
        entry.create_system=0
        z.writestr(entry,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None and set(z.namelist())==set(content)
    assert all(z.read(n)==b for n,b in content.items())
report=dict(archive=target.name,files=len(content),unpacked=sum(map(len,content.values())),bytes=target.stat().st_size,
    version=v,hairModules=hair_modules,poseModules=pose_modules,updatePublicKey=sha(key),
    sha256=sha(target.read_bytes()),exe=sha(exe),downloads=sum(int(line.split(b'|')[1]) for line in content['setup/win64.lock'].splitlines()))
print(report)
(root/'H40/pack.json').write_text(json.dumps(report,indent=2),'utf8')
