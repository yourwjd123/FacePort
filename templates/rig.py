from hp import *
key=db['dictList'][8][9]
_,r,m=next(z for z in renderers() if z[0]==key and len(z[1].m_Bones)>5)
h,V,F=arrays(m)
if __name__=='__main__':
 print(m.m_VertexData.m_Channels,len(m.m_VertexData.m_DataSize),m.m_IndexFormat,m.m_LocalAABB,r.m_AABB)
 for i,b in enumerate(r.m_Bones):
  tf=b.read();mat=m.m_BindPose[i];print(i,tf.m_GameObject.read().m_Name,(-np.array([mat.e03,mat.e13,mat.e23])@np.array([[getattr(mat,'e%d%d'%(j,k)) for k in range(3)] for j in range(3)])).round(2))
 for o in e.objects:
  if o.type.name=='MonoBehaviour':
   b=o.read()
   if root(b)==key:print(b.m_Script.read().m_ClassName, list(o.read_typetree().keys())[:12])
 mat=r.m_Materials[0].read()
 print(mat.m_Name,[(k,v.m_Texture.path_id) for k,v in mat.m_SavedProperties.m_TexEnvs])


