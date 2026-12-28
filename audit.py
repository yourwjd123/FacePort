from pathlib import Path
import sys,json,hashlib,zipfile,library as lib
game=Path(sys.argv[1]);guids=set();slots=set();paths=set()
for m in ['A']:
 out=max((Path('成品')/m).iterdir())
 report=json.loads((Path('dev')/out.name/'report.json').read_bytes())
 for k,v in report['products'].items():
  assert hashlib.sha256((out/k).read_bytes()).hexdigest()==v
 card=next(out.glob('*.png'));mod=next(out.glob('*.zipmod'))
 guid=lib.info(card.read_bytes())['guid']
 assert guid==lib.manifest(mod)['guid'] and guid not in guids
 guids.add(guid)
 with zipfile.ZipFile(mod) as z:
  assert not paths.intersection(z.namelist()[1:])
  paths.update(z.namelist()[1:])
  for k in z.namelist():
   if k.endswith('.csv'):
    a=z.read(k).decode().splitlines()
    item=a[4].split(',')[0];assert item not in slots;slots.add(item)
 print(out,report['guid'],mod.stat().st_size)
count=0;skip=0;conf=[]
for f in (game/'mods').rglob('*.zipmod'):
 try:
  with zipfile.ZipFile(f) as z:
   if paths.intersection(z.namelist()):conf.append(str(f))
   for k in z.namelist():
    if k.endswith('manifest.xml'):
     if any(g.encode() in z.read(k) for g in guids):conf.append(str(f))
    if k.lower().endswith('.csv') and any(v in k.lower() for v in ('fo_head','ft_skin_f','ft_skin_b','so_hair_b')):
     if any(l.split(b',')[0].decode('ascii','ignore') in slots for l in z.read(k).splitlines()):conf.append(str(f))
   count+=1
 except Exception:skip+=1
print('checked',count,'unread',skip,'conflicts',conf)
assert not conf





