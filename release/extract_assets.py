"""Recover eleven assets and two PlayHome build inputs from the official M4.0 ZIP."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).absolute().parents[1]
if ROOT.resolve() != ROOT:
    raise ValueError('Use a checkout without directory redirection.')
sys.path.insert(0, str(ROOT))
from pins25 import PINS
from integrity25 import check_resources
from phconfig31 import PLUGINS

SHA256 = 'ed847039001a59c11ee2b4b3cd7122726878d689bccbe735d6387eb1ab6b9c03'
DLLS = ('FacePort.PH.FemaleMaker.dll', 'FacePort.PH.M3.dll')


def plain(path, directory=False):
    """Disallow redirection, including junctions, dangling links and file hard links."""
    if path.resolve() != path:
        raise ValueError('Refusing a redirected path: ' + str(path))
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or (not directory and info.st_nlink != 1)):
        raise ValueError('Expected a plain, unlinked path: ' + str(path))
    return True


def plugin_inputs(exe):
    """Ask only the pinned release EXE to materialize its embedded resources offline."""
    if set(PLUGINS) != set(DLLS):
        raise ValueError('Unexpected plugin table.')
    version = ''.join(PLUGINS[name][:16] for name in DLLS)
    with tempfile.TemporaryDirectory(prefix='faceport-build-', dir=ROOT) as tmp:
        work = Path(tmp)
        if work.parent != ROOT or not plain(work, True):
            raise ValueError('Unexpected temporary directory.')
        program = work / 'FacePort.exe'
        with program.open('xb') as out:
            out.write(exe)
        if not plain(program) or program.read_bytes() != exe:
            raise ValueError('Release executable changed before resource extraction.')
        subprocess.run([str(program), '--prepare-playhome'], cwd=work,
                       stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
                       timeout=60, check=True)
        directory = work / 'runtime' / 'ph31' / version
        if not plain(directory, True) or {p.name for p in directory.iterdir()} != set(DLLS):
            raise ValueError('Unexpected PlayHome component directory.')
        files = {}
        for name in DLLS:
            source = directory / name
            if not plain(source):
                raise FileNotFoundError(name)
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != PLUGINS[name]:
                raise ValueError('Plugin digest mismatch: ' + name)
            files[ROOT / 'ph_runtime' / name] = data
        return files


def prepare(archive):
    if not __debug__ or os.name != 'nt':
        raise RuntimeError('Run on Windows x64 with Python assertions enabled.')
    archive = Path(os.path.abspath(archive))
    if not plain(archive):
        raise FileNotFoundError(archive)
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('Expected the original FacePort-4.0.0-win-x64.zip. Check its SHA-256.')
    assets = sorted(n for n in PINS if n.startswith('assets/'))
    if len(assets) != 11 or any(Path(n).parent != Path('assets') for n in assets):
        raise ValueError('Unexpected resource table.')
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        for member in assets:
            body = package.read(member)
            if hashlib.sha256(body).hexdigest() != PINS[member]:
                raise ValueError('Asset digest mismatch: ' + member)
            files[ROOT / member] = body
        files.update(plugin_inputs(package.read('FacePort.exe')))

    # Check all output locations before creating files. An identical, plain file can be reused.
    for folder in (ROOT, ROOT / 'assets', ROOT / 'ph_runtime', ROOT / 'setup',
                   ROOT / 'release', ROOT / 'release/win-x64', ROOT / 'H40'):
        plain(folder, True)
    for name in ('FacePort.exe', 'faceport.ico', 'setup/files.sha256', 'H40/pack.json',
                 'release/win-x64/FacePort-4.0.0-win-x64.zip',
                 'release/win-x64/LICENSE.md', 'release/win-x64/NOTICE.md'):
        plain(ROOT / name)
    pending = {}
    for path, body in files.items():
        if not plain(path):
            pending[path] = body
        elif path.read_bytes() != body:
            raise FileExistsError('Existing build input differs: ' + str(path))
    for path, body in pending.items():
        path.parent.mkdir(exist_ok=True)
        if not plain(path.parent, True):
            raise FileNotFoundError(path.parent)
        with path.open('xb') as out:
            out.write(body)
    check_resources()
    for path, body in files.items():
        if not plain(path) or path.read_bytes() != body:
            raise ValueError('Build input changed: ' + str(path))
    print('Verified eleven assets, both PlayHome plugins and all pinned modules.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    prepare(parser.parse_args().archive)
