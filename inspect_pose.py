"""Head-space inspection. Native shader, eye tracking and game collisions require live testing."""
import numpy as np
from fusion import arr,need
def packet(state,mode):
 from editor import mesh_bytes,validate
 validate(state)
 need(state['options']['drive'],'当前为静态模式')
 root=state['stage']/'drive'
 if state['options']['drive']=='generic':
  import d5
  return d5.pose(root,mode)
 base=arr(root/'A.npz')
 p,t,n=base['p'],base['t'],base['n']
 eyes=arr(root/'eyeballs.npz');mouth=arr(root/'oral.npz')
 poses={'rest':None,'blink':('close',''),'open':('mouth_pose',''),'smile':('expressions','f26_')}
 if state['options']['drive']=='full':poses.update(brow=('brows','f16_'),squint=('squint','f4_'))
 need(mode in poses,'当前标注没有此动作')
 if poses[mode]:
  key,pre=poses[mode]
  z=arr(root/(key+'.npz'))
  p=p+z[pre+'delta'];n=z[pre+'n']
 for tag in ['eyes','tooth','tang']:
  if tag=='eyes':x,f,normal=eyes['p'],eyes['t'],eyes['n']
  else:
   prefix=tag+'_'
   x=mouth[prefix+('open' if mode=='open' else 'close')]
   if mode=='smile':x=mouth[prefix+'p']+z[pre+tag]
   f=mouth[prefix+'t'];normal=mouth[prefix+'stream'][:,3:6]
  t=np.vstack([t,f+len(p)]);p=np.vstack([p,x]);n=np.vstack([n,normal])
 assert np.isfinite(p).all() and 0<=t.min()<=t.max()<len(p)
 return mesh_bytes(p,t,n,np.zeros((len(p),2)),np.zeros(len(p)))

