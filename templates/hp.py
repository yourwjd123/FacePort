from compat28 import require_bundle
from mesh11 import *
import native09,library as lib,sys
game=Path(__import__('os').environ['FP_GAME'])
data=(game/'abdata/list/characustom/00.unity3d').read_bytes()
require_bundle('list/characustom/00',data)
db=lib.unpack(native09.asset(data,'so_hair_b_00'))
blob=(game/'abdata/chara/00/so_hair_b_00.unity3d').read_bytes()
require_bundle('chara/00/so_hair_b_00',blob)
e=UnityPy.load(blob)
def root(o):
 tf=o.m_GameObject.read().m_Component[0].component.read()
 while tf.m_Father.path_id:tf=tf.m_Father.read()
 return tf.m_GameObject.read().m_Name
def renderers():
 for o in e.objects:
  if o.type.name=='SkinnedMeshRenderer':
   r=o.read()
   if r.m_Mesh.path_id:yield root(r),r,r.m_Mesh.read()
if __name__=='__main__':
 print(db['lstKey'])
 for k,row in db['dictList'].items():
  D=dict(zip(db['lstKey'],row));print(k,D['MainData'],D['Name'])
 for key,r,m in renderers():
  h,p,t=arrays(m)
  if p[:,1].min()<-.73:print(key,m.m_Name,len(p),p.min(0).round(2),len(r.m_Bones),len(r.m_Materials))


