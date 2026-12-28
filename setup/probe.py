"""Private runtime bootstrap and smoke test. Called by the Windows GUI only."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name('win64.lock')
RUNTIME = ROOT / 'runtime'

# Embeddable Python deliberately ignores process-wide PYTHONPATH. In addition
# to the workbench root, expose only a workbench-owned entry script's siblings.
# For example a generated build.py needs its own custom.py and source.py.
CUSTOM = '''import sys
from pathlib import Path
def _faceport_entry():
    if not sys.argv or not sys.argv[0].lower().endswith(".py"):
        return
    root = Path(__file__).resolve().parents[2]
    script = Path(sys.argv[0]).resolve()
    if script.is_relative_to(root) and script.is_file():
        sys.path.insert(0, str(script.parent))
_faceport_entry()
del _faceport_entry
'''
PTH = "python312.zip\n.\nLib\\site-packages\n..\\..\nimport site\n"

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def digest(f):
    with f.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()

def entries():
    for line in LOCK.read_text('ascii').splitlines():
        sha, size, url, name, version = line.split('|')
        yield sha, int(size), url.rsplit('/', 1)[1], name, version

def target(base, name):
    segments = name.split('/')
    check(not any(s in ('', '.', '..') or ':' in s or '\\' in s or s.endswith((' ', '.'))
                  for s in segments), '压缩包内路径无效')
    dst = base.joinpath(*segments)
    check(dst.resolve().is_relative_to(base), '压缩包内路径越界')
    return dst

def write(base, rel, stream):
    dst = target(base, rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('xb') as out:
        shutil.copyfileobj(stream, out, 256 * 1024)

def wheel(base, file):
    # These exact wheels are installed without pip. Do not execute entry points
    # or arbitrary installation logic from a package.
    with zipfile.ZipFile(file) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            check(item.external_attr >> 28 != 10, '压缩包不允许符号链接')
            name = item.filename
            if name.split('/', 1)[0].endswith('.data'):
                _, area, name = name.split('/', 2)
                if area in ('headers', 'scripts', 'data'):
                    continue
                check(area in ('purelib', 'platlib'), '不支持此 wheel 布局')
            with z.open(item) as stream:
                write(base, name, stream)

def tpk(base, file):
    # PyPI publishes 0.2.4 as source only. Keep exactly its 8 pure Python
    # modules, metadata and license. No source build, compiler or setup hook.
    files = {n: n for n in ('tpk_ar/' + stem + '.py' for stem in (
        '__init__', 'blob', 'enums', 'file', 'string', 'unity', 'unityversion', 'utils'))}
    files.update({'LICENSE': 'tpk_ar-0.2.4.dist-info/LICENSE',
                  'PKG-INFO': 'tpk_ar-0.2.4.dist-info/METADATA'})
    with tarfile.open(file, 'r:gz') as t:
        for original, destination in files.items():
            member = t.getmember('tpk_ar-0.2.4/' + original)
            check(member.isfile(), 'tpk_ar 缺少必要模块')
            with t.extractfile(member) as stream:
                write(base, destination, stream)

def install():
    here = Path(sys.executable).resolve().parent
    check(here.parent == RUNTIME and re.fullmatch(r'\.py312-[a-f0-9]{32}', here.name),
          '安装目录校验失败')
    libs = here / 'Lib/site-packages'
    libs.mkdir(parents=True)
    for sha, size, filename, name, version in entries():
        if name == 'python':
            continue
        src = RUNTIME / '.downloads' / filename
        check(src.stat().st_size == size and digest(src) == sha,
              '安装文件校验失败 ' + filename)
        print('Installing', name, version, flush=True)
        if filename == 'tpk_ar-0.2.4.tar.gz':
            tpk(libs, src)
        else:
            check(filename.endswith('.whl'), '不支持的安装文件')
            wheel(libs, src)
    (here/'sitecustomize.py').write_bytes(CUSTOM.encode('ascii'))
    (here/'python312._pth').write_bytes(PTH.encode('ascii'))
    # Persist a deterministic manifest. The launcher validates it before reuse.
    paths = sorted((p for p in here.rglob('*') if p.is_file()),
                   key=lambda p: p.relative_to(here).as_posix())
    records = [digest(p)+'|'+p.relative_to(here).as_posix() for p in paths]
    (here/'faceport.manifest').write_bytes(('\n'.join(records)+'\n').encode('utf8'))

def verify():
    prefix = Path(sys.prefix).resolve()
    check(prefix.is_relative_to(RUNTIME), '必须使用工作台自有运行环境')
    for _, _, _, name, version in entries():
        if name == 'python':
            continue
        d = importlib.metadata.distribution(name)
        check(d.version == version and Path(d.locate_file('')).resolve().is_relative_to(prefix),
              name+' 版本或安装目录不匹配')
    import numpy
    import scipy.spatial
    import scipy.optimize
    import PIL.Image
    import cv2
    import UnityPy
    import msgpack
    import texture2ddecoder
    import astc_encoder
    import etcpak
    check(len(scipy.spatial.cKDTree(numpy.eye(3)).data) == 3, '数值库不可用')
    # Match an engine worker, including a non-script working directory.
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE='1')
    child = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--child'],
        cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW, timeout=45)
    check(child.returncode == 0 and b'child ok' in child.stdout,
          '导出子进程检查失败 '+child.stdout.decode('utf-8', 'replace')[-800:])

if __name__ == '__main__':
    check(__debug__ and sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8,
          '需要未关闭断言的 64 位 Python 3.12')
    if sys.argv[1:] == ['--unpack']:
        install()
    elif sys.argv[1:] == ['--verify']:
        verify()
    elif sys.argv[1:] == ['--child']:
        import importlib.util
        check(importlib.util.find_spec('probe').origin == str(Path(__file__).resolve()), '脚本目录不可用')
        check(Path(importlib.util.find_spec('engine').origin).resolve() == ROOT/'engine.py', '工作台路径不可用')
        print('child ok')
    else:
        raise RuntimeError('未知参数')
    print('FP25_OK', flush=True)
