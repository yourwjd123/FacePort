from geometry import *
from scipy.optimize import isotonic_regression
def strip(a,b,x,y):
 i=np.argsort(x);j=np.argsort(y);a=a[i];b=b[j];x=x[i];y=y[j]
 i=j=0;tri=[]
 while i<len(a) or j<len(b):
  if j==len(b) or (i<len(a) and x[i]+(x[i-1] if i else x[-1]-2*np.pi)<y[j]+(y[j-1] if j else y[-1]-2*np.pi)):
   tri.append([a[i],a[i-1],b[j-1]]);i+=1
  else:
   tri.append([a[i-1],b[j-1],b[j]]);j+=1
 return tri
def connect(P,F,H,kind,o):
 # Work in a local circumferential chart. The upper anchor is the actual source cut.
 q=np.unwrap(angle(H));tau=2*np.pi
 require(q.max()-q.min()>4.,'当前切面没有包住颈部中心，请调整裁切高度或头部位置')
 phase=isotonic_regression(np.r_[q-tau,q,q+tau]).x[len(q):2*len(q)]
 phase=(.997*phase+.003*(phase[0]+np.arange(len(H))*tau/len(H)))%tau
 J=around(R,phase,R);h=len(H)
 # Retain jaw and compress only the narrow collar below it.
 start=len(P);dist,near=cKDTree(H).query(P[:,:3])
 # Use a monotonic vertical mapping from cut to the jaw plane. Move all UV duplicates together.
 rise=np.clip(.065+.07*(H[:,1]-J[:,1]),.038,.10)
 guide=J.copy();guide[:,1]+=rise;guide[:,[0,2]]*=1.002
 U=guide
 # Diffuse the constrained displacement through the original surface, not across nearby disconnected strands.
 from scipy.sparse import diags
 un,ix=np.unique(P[:,:3].round(6),axis=0,return_inverse=True);ix=ix.ravel()
 faces=ix[F];i=faces.ravel();j=np.roll(faces,1,axis=1).ravel()
 M=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(un),)*2).tocsr();M=M+M.T
 G=diags(1/np.maximum(M.sum(1).A1,1))@M
 ds,nn=cKDTree(H).query(un)
 rho=np.hypot(un[:,0],un[:,2]+.045)
 # A nearly coincident source vertex is not a cut point. Collapsing
 # the two would delete the short triangle on the retained side.
 close=ds<(1.e-6 if o.get('capture')=='force' else .00001)
 if kind!='bald':close&=(rho<.64)
 z=un[:,2];plane=un[:,1]+.557*z
 free=(plane<.08)&(rho<.62)&(z<.49)&~close
 free|=(ds<.072)&~close&(rho<.64)
 V=un.copy();V[close]=U[nn[close]]
 fix=np.where(free)[0];W=G[fix]
 for _ in range(56):V[fix]=.3*V[fix]+.7*(W@V)
 # A slanted native back rim can sit above the original neck. Enforce height order
 # in the collar, leaving the upper jaw and disconnected hair outside the chart.
 if len(H):
  theta=angle(un);dest=around(R,theta,R)
  floor=height(un,o);top=.16-.53*z
  base=dest[:,1]+np.clip(.065+.07*(floor-dest[:,1]),.038,.10)
  u=np.clip((un[:,1]-floor)/np.maximum(.035,top-floor),0,1)
  radius=smooth((.66-rho)/.115)*smooth((.57-z)/.095)
  region=(u<1)&(radius>0)&~close
  target=un.copy()
  target[:,1]+=((base-floor)*(1-u)**1.12)
  target[:,[0,2]]+=((dest[:,[0,2]]*1.002-un[:,[0,2]])*(1-smooth(u/.87))[:,None])
  V[region]=un[region]+(target[region]-un[region])*radius[region,None]
  free|=region
  if o.get('capture')=='force':
   near=(ds>=1.e-6)&(ds<1.e-5)&free
   V[near]=U[nn[near]]+[0.,2.e-5,0.]
 P[free[ix]|close[ix],:3]=V[ix[free[ix]|close[ix]]]
 Q=normals(V,faces);sel=(free[ix]|close[ix])&(np.linalg.norm(Q[ix],axis=1)>.1)
 # Fade into the native tangent frame, then back to untouched source normals.
 blend=smooth((u[ix]-.02)/.53)[:,None]
 Q0=unit(around(R,angle(P),N))
 Q1=unit(Q0*(1-blend)+blend*Q[ix])
 orig=smooth((u[ix]-.6)/.4)[:,None]
 P[sel,3:6]=unit(Q1*(1-orig)+P[:,3:6]*orig)[sel]
 P[close[ix],3:6]=unit(around(R,angle(P[close[ix]]),N))
 ring=start+h+np.arange(len(R));points=[U,R];tri=[];a=start+np.arange(h);prev=phase
 z=angle(R);high=around(R,phase,N)
 normal=[unit(high),N];values=[np.ones(h),np.zeros(len(R))]
 for j in range(7,0,-1):
  t=j/8;count=28;theta=angle(R)
  src=np.stack([np.interp(theta,phase,v,period=tau) for v in U.T],axis=1)
  dst=around(R,theta,R);ns=unit(around(R,theta,N));d=src-dst
  pt=dst+d*t-ns*(ns*d).sum(1)[:,None]*t*(1-t)**2
  b=start+sum(map(len,points))+np.arange(count)
  points.append(pt);normal.append(ns);values.append(np.full(count,t))
  tri+=strip(a,b,prev,theta);prev=theta;a=b
 tri+=strip(a,ring,prev,z)
 V=np.vstack(points);nr=np.vstack(normal);v=np.concatenate(values)
 UV=np.c_[.5+.042*np.sin(angle(V))*(.43+.57*v),.938+.042*np.cos(angle(V))*(.43+.57*v)]
 out=np.vstack([P,np.c_[V,nr,UV]])
 ff=np.vstack([F,tri]).astype(int)
 require(len(out)<200000,'裁后头部超过当前 20 万顶点上限，请降低源网格密度')
 assert np.array_equal(out[ring,:3],R) and np.isfinite(out).all()
 out[:,3:6]=unit(out[:,3:6])
 bad=np.linalg.norm(out[:,3:6],axis=1)<.9
 if bad.any():out[bad,3:6]=out[~bad,3:6][cKDTree(out[~bad,:3]).query(out[bad,:3])[1]]
 return out,ff,ring,np.r_[np.zeros(len(P)),np.ones(len(V))],U
def palette(A,T):
 # Only the imported albedo votes. Balance both cheeks so dense eyes and
 # dark brows cannot outvote the skin. Preserve any original skin colour.
 x,y,z=A[:,:3].T
 medial=(abs(x)<.34)&(y>-.04)&(y<.49)
 if not medial.any():return np.median(sample(T,A[:,6:8]),0)
 tip=A[medial][z[medial].argmax(),:3]
 x,y,z=(A[:,:3]-tip).T
 r=np.ptp(R[:,0])*.5
 zones=[]
 for side in (-1,1):
  c=sample(T,A[(x*side>.38*r)&(x*side<.94*r)&(y>-.37*r)&(y<.30*r)&(z>-.87*r),6:8])
  if len(c)>=6:zones.append(np.median(c,0))
 if zones:return np.mean(zones,0)
 return np.median(sample(T,A[medial,6:8]),0)
def bake(T,tone):
 C=T.copy();l=len(T);a=int(l*.88)
 y,x=np.mgrid[a:l,0:l]
 fade=smooth((np.hypot(x/l-.5,y/l-.938)-.024)/.018)
 C[a:]=np.rint(tone-fade[:,:,None]*[13,15,16]).clip(0,255)
 O=np.empty_like(C);O[:]=[184,244,0]
 q=np.arctan2(x/l-.5,y/l-.938)
 occ=around(R,q,np.load(ROOT/'assets/occlusion.npy')).transpose(0,2,1)
 O[a:]=np.rint(occ+(O[a:].astype(float)-occ)*fade[:,:,None])
 body=np.asarray(Image.open(ROOT/'assets/cf_body_00_t.png').convert('RGBA')).copy()
 base=sample(body,BU[BI])[:,:3].mean(0)
 for i in range(3):
  p=body[:,:,i].astype('f');body[:,:,i]=np.rint(p+(tone[i]-base[i])*np.minimum(1,p/148)).clip(0,255)
 yy,xx=np.mgrid[:270,:2100]
 w=(1-smooth((yy-32)/220))*(1-smooth((xx-1870)/225))
 pix=body[:270,:2100,:3];pix[:]=np.rint(pix+(tone-pix)*w[:,:,None])
 return C,O,body
def result(data,o,trace=None):
 A,H,P,F,locks,loops,raw=calculate(data,o,trace)
 if o.get('capture')=='force':
  require(trace is not None,'请通过工作台执行强制截取。')
  # The selected triangles are final. A complete bare neck can use the
  # established dual-sided physical fit after selection (no new crop).
  trace['nativeSurface']=bool(o['kind']=='bald' and trace['completeBoundary']
                              and trace.get('attachment',{}).get('mode','cut')=='cut')
  from capture import prepare as prepare_cut,anchor
  trace['anchor']=anchor(A,data[1],data[1][~data[4][0]],o)
  if not trace['nativeSurface']:
   p,f,r,band,U=prepare_cut(P,F,H,o,trace)
   return A,H,p,f,r,band,U,locks,[raw[k,:3] for k in loops if len(k)>9]
  # Stage the rigid translation before forming the native sleeve so the
  # remaining local motion fits in the safe area-preserving transition.
  from fit4 import radius
  fit,move=trace['anchor']
  pre=float(move[1]-np.clip(move[1],-.245*radius(),.245*radius()))
  if pre:
   fit['preSeat']=pre
   P=P.copy();P[:,1]+=pre
   H=H+[0.,pre,0.]
   o=dict(o,levels=[x+pre for x in o['levels']])
 prior=P[:,:6].copy() if trace is not None else None
 p,f,r,band,U=connect(P,F,H,o['kind'],o)
 if trace is not None:
  trace['hair_alpha']=getattr(data[3],'alpha',None)
  trace['eligible']=np.max(np.abs(prior-p[:len(P),:6]),axis=1)>1e-10
 return A,H,p,f,r,band,U,locks,[raw[k,:3] for k in loops if len(k)>9]
