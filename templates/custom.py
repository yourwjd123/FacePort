import library as lib,native09 as nat,struct,hashlib
def disable(raw,hair):
 _,_,b,f=lib.validate(raw)
 update=dict(detailPower=0.,eyebrowId=0,eyebrowColor=[0.,0.,0.,0.],moleId=0)
 m=f['makeup']
 for k in ['eyeshadow','cheek','lip']:
  m[k+'Id']=0;m[k+'Color']=[0.,0.,0.,0.];m[k+'Gloss']=0.
 update['makeup']=m
 raw=nat.rewrite(raw,update)
 c=lib.validate(raw)[2]['Custom']
 for _ in range(2):c=c[4+int.from_bytes(c[:4],'little'):]
 n=int.from_bytes(c[:4],'little');h=lib.unpack(c[4:4+n])
 assert [j['id'] for j in h['parts']]==[19,5,0,0]
 if hair is None:return raw
 h['parts'][0]['id']=hair;h['parts'][1]['id']=0
 from color import tint
 for part in h['parts']:
  for k in ('baseColor','topColor','underColor'):part[k]=list(tint)+[1.]
  part['specular']=[.048,.042,.04,1.];part['metallic']=0.
 new=lib.pack(h)
 assert len(new)==n+4 and raw.count(c[:4+n])==1
 # Adjust the block header using the same native card encoder.
 return nat.rewrite(raw,{},hairBlock=struct.pack('<I',len(new))+new+c[4+n:])
def hairfile(game,slot,key):
 data=(game/'abdata/list/characustom/00.unity3d').read_bytes()
 assert hashlib.sha256(data).hexdigest()=='83e777a8945575f21ccbbca1d6a13822ff3549c540ff8375cd3d4573daf7aa3a'
 d=lib.unpack(nat.asset(data,'so_hair_b_00'))
 f=lib.unpack(nat.asset(data,'so_hair_f_00'))
 r=dict(zip(d['lstKey'],d['dictList'][9]))
 r.update(ID=str(slot),Name='C45 Source Hair',MainAB=key)
 assert r['MainData']=='p_c_hair_b_10_00' and d['categoryNo']==300
 name='so_hair_b_fp'+str(slot)
 return name,'\r\n'.join(['300','0','Assets/Illusion/assetbundle/list/characustom/00/'+name+'.bytes',','.join(d['lstKey']),','.join(r[k] for k in d['lstKey'])])+'\r\n'





