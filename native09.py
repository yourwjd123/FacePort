"""Pinned native Maker defaults, read from the selected game only."""
import hashlib,struct,zipfile
import library as lib
import numpy as np
from pathlib import Path
PIN={
 'custom/00/presets_f_00':'534e67866fd2fabea3698933f0f8cd56ad17b5862a4cc5b5eec1f4d822e5a700',
 'list/characustom/30':'d9d1f2e87f354942c8e2e284ec06e258f8b8311b30f209c72ddbf961050466bb',
 'chara/38/fo_head_38':'66ba2ef7f95fa4d79ad87b3d1e11e90e8f1f78ed79e0dc7cb1e4e2969f100edf',
 'chara/00/st_eyebrow_00':'3c218cc82bc6a2e3446dd83baf9cbb4aad04e6167b48230c825791a3441aedbd',
 'chara/30/st_eyebrow_30':'7ee2ae1b0a6cf2b296578b48da06fad9957a48af7199aac98a4cae956e61c1b5'}
def read(game):
 out={}
 for key,digest in PIN.items():
  b=(game/'abdata'/(key+'.unity3d')).read_bytes()
  if hashlib.sha256(b).hexdigest()!=digest:raise ValueError('资源校验失败 '+key)
  out['extra',key]=b
 return out
def asset(blob,name):
 import UnityPy
 e=UnityPy.load(blob)
 v=next(o for k,o in e.container.items() if k.endswith('/'+name+'.bytes'))
 return v.read().m_Script.encode('utf8','surrogateescape')
def initial(files):
 raw=asset(files['extra','custom/00/presets_f_00'],'ill_default_female')
 assert hashlib.sha256(raw).hexdigest()=='6222b7f303eb11ce6041b6428659ab34bfeba7366a3f5821369b535bb6b18e2a'
 return raw
def rewrite(raw,update,hairBlock=None):
 prefix,h,b,face=lib.validate(raw)
 c=b['Custom'];n=int.from_bytes(c[:4],'little')
 f=lib.pack(dict(face,**update))
 b['Custom']=struct.pack('<I',len(f))+f+c[4+n:]
 if hairBlock is not None:
  c=b['Custom'];i=4+int.from_bytes(c[:4],'little');i+=4+int.from_bytes(c[i:i+4],'little');b['Custom']=c[:i]+hairBlock
 if 'KKEx' not in b:
  h['lstInfo'].append(dict(name='KKEx',version='1.0.0'))
  b['KKEx']=lib.pack({lib.RES:[0,{'info':[]}]})
 else:
  x=lib.unpack(b['KKEx']);x.setdefault(lib.RES,[0,{'info':[]}])[1].setdefault('info',[])
  b['KKEx']=lib.pack(x)
 payload=bytearray()
 for item in h['lstInfo']:
  block=b[item['name']];item.update(pos=len(payload),size=len(block));payload.extend(block)
 i=8
 while raw[i+4:i+8]!=b'IEND':i+=12+int.from_bytes(raw[i:i+4],'big')
 header=lib.pack(h)
 out=raw[:i+12+len(prefix)+36]+struct.pack('<I',len(header))+header+struct.pack('<Q',len(payload))+payload
 assert lib.validate(out)[2]==b
 return out
def configure(work,files,head):
 if head==1:return
 for name in ('fo_head','ft_skin_f'):
  (work/(name+'_00.bin')).write_bytes(asset(files['extra','list/characustom/30'],name+'_30'))
 p=work/'src/package.py'
 s=p.read_text('utf8').replace("['headId']==1","['headId']==2").replace("pack('headId')+pack(1)","pack('headId')+pack(2)").replace("d['dictList'][1]","d['dictList'][2]").replace("['HeadID']=='1'","['HeadID']=='2'").replace('p_cf_head_01','p_cf_head_02')
 p.write_text(s,'utf8')
 p=work/'src/verify.py'
 s=p.read_text('utf8').replace("'p_cf_head_01':4438","'p_cf_head_02':4439,'p_cf_head_02_hit':9811,'p_cf_head_01':4438")
 p.write_text(s,'utf8')


