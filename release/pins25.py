from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parents[1]
files=[p for d in ('templates','drivers/generic') for p in (root/d).glob('*.py')]
files.append(root/'profiles28.py')
files += [root/'assets'/n for n in ['bind40.npz','expr40.npz']]
files+=[root/'assets'/s for s in 'cf_body_00_t.png miwa24.npz neck.npz occlusion.npy outer.npz reference.npz ph31_calibration.npz ph31_ritsuko.npz ph31_material31.npz'.split()]
files+=[root/'runtime/src'/s for s in ['package.py','verify.py']]
pins={p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(root/'pins25.py').write_text('# Pinned at build time, independent of the local workspace and game.\nPINS={\n'+''.join(f'    {n!r}: {h!r},\n' for n,h in pins.items())+'}\n','utf8')
