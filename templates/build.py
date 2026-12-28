from pathlib import Path
import json,sys,uuid,zipfile,os,shutil,subprocess
from datetime import datetime
import library as lib,native09
from mesh11 import rebuild,sha
import numpy as np
root=Path(__file__).resolve().parent
base=Path(os.environ['FP_BASE'])
assert __debug__ and not os.getenv('PYTHONOPTIMIZE')
game=Path(sys.argv[1]).resolve()
# GUI processes do not automatically forward the parent's build log.
child_io=dict(stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=subprocess.STDOUT,
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
from integrity25 import check_resources
check_resources()
if (base/'build.py').is_file():
 subprocess.run([sys.executable,'-B','-X','utf8','build.py','--check'],cwd=base,check=True,**child_io)
files=native09.read(game);raw=native09.initial(files)
assert lib.info(raw)['head']==2 and lib.info(raw)['skin']==20
uid=uuid.uuid4().hex;slot=20000000+int(uid[:8],16)%9000000*4
guid='local.faceport.w18.'+uid
key='chara/fp/'+uid[:10]+'.unity3d'
work=root/'dev'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
work.mkdir(parents=True);print(work,flush=True)
from custom import disable,hairfile
from skin3 import skin
prepared=disable(raw,slot+2)
dynamic=(root/'dev/generic.npz').is_file()
if dynamic:
 from drivers.generic.mesh11 import rebuild
 from drivers.generic.eye_iris import apply as apply_iris
 prepared=apply_iris(prepared,root/'dev')
sk='chara/fp/'+uid[10:20]+'.unity3d';sc='CAB-'+sha(('skin'+uid).encode())[:32]
tex=skin(game,sk,sc)
from hairbundle import buildhair,hairfile
hk='chara/fp/'+sha(('hairfile'+uid).encode())[:12]+'.unity3d';hc='CAB-'+sha(('hair'+uid).encode())[:32]
hairname,haircsv=hairfile(game,slot+2,hk)
hairblob=buildhair(game,hk,hc)
blob,exp=rebuild(files['extra','chara/38/fo_head_38'],key,uid,'A')
print('bundle',len(blob),exp['delta'],flush=True)
(work/'src').mkdir()
(work/'inputs').mkdir()
with zipfile.ZipFile(work/'inputs/cards.zip','w') as z:z.writestr('HS2ChaF_20200620160650375.png',prepared)
for name in ('verify.py','package.py'):shutil.copyfile(base/'src'/name,work/'src'/name)
native09.configure(work,files,2)
f=work/'src/package.py'
s=f.read_text('utf8')
if dynamic:
 assert s.count('MainAB=AB)')==1
 s=s.replace('MainAB=AB)',"MainAB=AB,ShapeAnime='cf_anmShapeHead_02')")
for a,b in [('local.faceport.f3bf9a.tripo03',guid),('782031',str(slot)),('782032',str(slot+1)),('fp_head_03',uid[:10]),('faceport03','faceport'+uid),('FacePort 03','FacePort Workbench18'),('FP03','FP18S'),('0.3.0','0.18.0'),("skin['dictList'][11]","skin['dictList'][20]"),('BASE PORTRAIT','DIRECT HEAD')]:s=s.replace(a,b)
name='fp'+uid[10:20]
s=s.replace(" b['KKEx']=pack(x)", """ lst.append(pack(dict(ModID=GUID,Slot=SLOT+2,LocalSlot=100000002+SLOT,Property='ChaFileHair.HairBack',CategoryNo=300)))
 lst.append(pack(dict(ModID=GUID,Slot=SLOT+3,LocalSlot=100000003+SLOT,Property='ChaFileBody.skinId',CategoryNo=231)))
 b['KKEx']=pack(x)
 r=c[4+n:];length=int.from_bytes(r[:4],'little')
 body=unpack(r[4:4+length]);assert body['skinId']==0
 body['skinId']=SLOT+3;new=pack(body)
 b['Custom']=struct.pack('<I',len(f))+f+struct.pack('<I',len(new))+new+r[4+length:]""")
s=s.replace("  lines=['211'",f"  row.update(MainAB='{sk}',MainTex='{name}_t',OcclusionMapTex='{name}_o',NormalMapTex='{name}_n')\n  lines=['211'")
f.write_text(s,'utf8')
(work/Path(key).name).write_bytes(blob)
subprocess.run([sys.executable,'-B','-X','utf8',str(f)],cwd=work,check=True,**child_io)
png=lib.edit_card((work/'FacePort03.png').read_bytes(),'Workbench18 动态发型')
mod=work/'FacePort03.zipmod'
import body
bk='chara/fp/'+uid[20:]+'.unity3d';bc='CAB-'+sha(('body'+uid).encode())[:32]
bn,lines=body.csv(game,bk,uid,slot+3)
bt=body.skin(game,bk,bc,'Tone')
with zipfile.ZipFile(mod,'a',compression=zipfile.ZIP_STORED) as z:
 z.writestr('abdata/list/characustom/00/'+hairname+'.csv',haircsv)
 z.writestr('abdata/'+sk,tex)
 z.writestr('abdata/'+hk,hairblob)
 z.writestr('abdata/list/characustom/00/'+bn+'.csv',lines)
 z.writestr('abdata/'+bk,bt)
exp.update(bk=bk,bc=bc,hk=hk,hc=hc,sk=sk,sc=sc,name=name)
from verifyA import verify
report=verify(png,mod,prepared,exp,guid,key,slot)
from source import glbHash
report.update(bodySlot=slot+3,bodyKey=bk,bodyCab=bc,hairKey=hk,hairCab=hc,cut=exp["meta"],hair=slot+2,texturePath=sk,textureCab=sc,glb=glbHash,inputs={k:sha(v) for (_,k),v in files.items()},initial=sha(raw),guid=guid,slot=slot,skin=slot+1,path=key,cab=exp['cab'],products={'W18Hair.png':sha(png),'W18Hair.zipmod':sha(mod.read_bytes())})
(work/'report.json').write_text(json.dumps(report,indent=2),'utf8')
stage=work/'verified';stage.mkdir()
lib.write_new(stage/'W18Hair.png',png);lib.write_new(stage/'W18Hair.zipmod',mod.read_bytes())
out=root/'成品'/'A'/work.name;out.parent.mkdir(parents=True,exist_ok=True);stage.rename(out)
print(out,flush=True)







