"""Recover the six pinned runtime assets from a local, verified M2.8 ZIP."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pins25 import PINS
from integrity25 import check_resources

SHA256 = '300e59c627dadb13cd81d1c0e4e4fb4ce2059b4c8621d6f3e465fb9105a52d29'
NAMES = ('cf_body_00_t.png', 'miwa24.npz', 'neck.npz', 'occlusion.npy',
         'outer.npz', 'reference.npz')


def prepare(archive):
    if not __debug__:
        raise RuntimeError('Enable Python assertions before building.')
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('Expected the original FacePort-2.8.0-win-x64.zip. Check its SHA-256.')
    dest = ROOT / 'assets'
    if dest.resolve() != dest:
        raise ValueError('Refusing a redirected resource directory.')
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        for name in NAMES:
            member = 'assets/' + name
            body = package.read(member)
            if hashlib.sha256(body).hexdigest() != PINS[member]:
                raise ValueError('Asset digest mismatch: ' + name)
            path = dest / name
            if path.is_symlink() or path.resolve() != path:
                raise ValueError('Refusing redirected file: ' + name)
            if path.exists():
                if path.read_bytes() != body:
                    raise FileExistsError('Existing asset differs: ' + name)
            else:
                files[path] = body
    dest.mkdir(exist_ok=True)
    for path, body in files.items():
        with path.open('xb') as out:
            out.write(body)
    check_resources()
    print('Verified all six assets and pinned modules.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    prepare(parser.parse_args().archive)
