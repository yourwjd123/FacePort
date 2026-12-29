/* Camera-independent section of the source triangles. The server alone
   can issue a ticket after the precise topology and seam verification. */
function createSection28(data,indices){
  const size=data.length/9,verts=new Float32Array(3*size),knots=new Float32Array(size)
  const tau=2*Math.PI,N=144,dt=tau/N
  const at=(x,z)=>(Math.atan2(x,z)+tau)%tau
  const faceIds=indices.slice(),dist=new Float64Array(size)
  for(let i=0;i<size;i++){
    const x=verts[3*i]=data[9*i],z=verts[3*i+2]=data[9*i+2]+.045
    verts[3*i+1]=data[9*i+1]
    knots[i]=at(x,z)*12/tau
  }
  let lastMask=null,subset=[],used=[],lastKey='',last=null,parent,weight
  function find(i){
    while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}
    return i
  }
  function join(a,b){
    a=find(a);b=find(b)
    if(a===b)return
    if(weight[a]<weight[b]){const tmp=a;a=b;b=tmp}
    parent[b]=a;weight[a]+=weight[b]
  }
  function select(mask){
    parent=new Int32Array(size);weight=new Float32Array(size)
    parent.fill(-1)
    const keep=[],ids=[],weld=new Map()
    for(let j=0;j<faceIds.length;j+=3){
      if(mask?.[j/3])continue
      const a=faceIds[j],b=faceIds[j+1],c=faceIds[j+2]
      // Skip parts wholly outside the registered head and upper torso.
      const y1=verts[3*a+1],y2=verts[3*b+1],y3=verts[3*c+1]
      if(Math.min(y1,y2,y3)>2.4||Math.max(y1,y2,y3)<-2.6)continue
      for(let k=j;k<j+3;k++){
        const i=faceIds[k]
        if(parent[i]>=0)continue
        parent[i]=i
        const x=verts[3*i],y=verts[3*i+1],z=verts[3*i+2]
        // Sew position-coincident UV chart edges for layer ranking only.
        const hash=Math.round(x*50000)+','+Math.round(y*50000)+','+Math.round(z*50000)
        weight[i]=Math.abs(x)<.74&&y>.06&&y<1.4&&z>.12?2:.04
        const p=weld.get(hash)
        if(p!==undefined)join(i,p)
        else weld.set(hash,i)
        ids.push(i)
      }
      join(a,b);join(a,c);keep.push(j)
    }
    used=Uint32Array.from(ids);subset=Uint32Array.from(keep);lastMask=mask;last=null
  }
  function cut(level,slope,mask,seed,rim,height){
    if(mask!==lastMask||!parent)select(mask)
    const key=[...level,slope,seed].join(',')
    if(last&&key===lastKey)return last
    lastKey=key
    const root=seed!=null&&seed>=0&&seed*3<faceIds.length&&!mask?.[seed]&&parent[faceIds[seed*3]]>=0?find(faceIds[seed*3]):-1
    for(let k=0;k<used.length;k++){
      const i=used[k],v=verts[3*i+1]-height(level,knots[i]%12)+slope*verts[3*i+2]
      dist[i]=Math.abs(v)<1e-6?1e-6:v
    }
    const bins=Array.from({length:N},()=>[]),reference=new Float64Array(N)
    for(let j=0;j<N;j++){
      const a=j*dt
      let low=Infinity
      for(const p of rim){
        const r=Math.hypot(p[0],p[2]+.045),delta=1-(Math.sin(a)*p[0]+Math.cos(a)*(p[2]+.045))/r
        if(delta<low){low=delta;reference[j]=r}
      }
    }
    function point(a,b){
      const u=dist[a]/(dist[a]-dist[b])
      return [0,1,2].map(k=>verts[3*a+k]+(verts[3*b+k]-verts[3*a+k])*u)
    }
    for(let k=0;k<subset.length;k++){
      const j=subset[k],a=faceIds[j],b=faceIds[j+1],c=faceIds[j+2]
      const ab=dist[a]*dist[b]<0,ac=dist[a]*dist[c]<0
      if(!ab&&!ac)continue
      const group=find(a)
      if(root>=0&&group!==root)continue
      const p=point(a,ab?b:c),q=ab&&ac?point(a,c):point(b,c)
      const first=at(p[0],p[2])/dt
      const v=((at(q[0],q[2])/dt-first+1.5*N)%N)-N*.5
      if(Math.abs(v)>N/6)continue
      const last=first+v
      for(let i=Math.ceil(Math.min(first,last));i<=Math.floor(Math.max(first,last));i++){
        const bin=(i+N)%N,dx=Math.sin(i*dt),dz=Math.cos(i*dt)
        const l=p[0]*dz-p[2]*dx,r=q[0]*dz-q[2]*dx
        if(Math.abs(l-r)<1e-10)continue
        const t=l/(l-r),u=p.map((e,k)=>e+t*(q[k]-e))
        const radius=u[0]*dx+u[2]*dz
        if(!(radius>.40*reference[bin]&&radius<1.82*reference[bin]))continue
        bins[bin].push({radius,group,pt:[u[0],u[1],u[2]-.045]})
      }
    }
    // Prefer the connected cheek sheet and continuous neighbouring depths.
    // A lone ring from a collar, earring or forelock is a poor candidate.
    const support=new Map()
    for(const b of bins)for(const id of new Set(b.map(e=>e.group)))support.set(id,(support.get(id)||0)+1)
    let best=-1,score=-1
    for(const [id,n] of support){
      const value=n**.44*Math.log1p(weight[id])**2
      if(value>score){score=value;best=id}
    }
    const chosen=bins.map((b,i)=>{
      let value=Infinity,hit=null
      for(const x of b){
        if(x.group!==best)continue
        let cost=Math.abs(x.radius/reference[i]-1)
        for(const j of [(i+1)%N,(i+N-1)%N]){
          let least=.17
          for(const y of bins[j])if(y.group===best)least=Math.min(least,Math.abs(x.radius-y.radius)/reference[i])
          cost+=2*least
        }
        if(cost<value){value=cost;hit=x}
      }
      return hit
    })
    const real=chosen.map((e,i)=>!!e&&[chosen[(i+1)%N],chosen[(i+N-1)%N]].some(n=>n&&Math.abs(n.radius-e.radius)<.18*reference[i]))
    const curve=chosen.map((e,i)=>{
      if(real[i])return e.pt
      let total=1,r=reference[i]
      for(const dir of [-1,1])for(let j=1;j<=N/5;j++){
        const k=(i+N+j*dir)%N
        if(!real[k])continue
        const gain=8*Math.exp(-j/5)
        r+=gain*chosen[k].radius;total+=gain;break
      }
      r/=total
      const z=r*Math.cos(i*dt)
      return [r*Math.sin(i*dt),height(level,i*12/N)-slope*z,z-.045]
    })
    const ctrl=level.map((_,i)=>curve[i*N/12])
    const edges=real.map((e,i)=>e&&real[(i+1)%N]&&Math.abs(chosen[i].radius-chosen[(i+1)%N].radius)<.18*reference[i])
    return last={curve,ctrl,edges,measured:edges.filter(Boolean).length}
  }
  return cut
}
if(typeof module!=='undefined')module.exports=createSection28
