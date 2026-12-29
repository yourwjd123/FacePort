using System;
using System.IO;
using System.Threading;
using UnityEngine;
namespace FacePort.PlayHome {
 public sealed partial class LiveHead {
  sealed partial class Binding {
   // Curved displacement along the free length of a lock. The shoulder frame
   // follows the torso rather than world axes. Root weights are identically zero.
   Transform chest;
   Matrix4x4 chestBind,previousFrame;
   Quaternion lastRotation;
   Vector3 lastPosition;
   Vector3 lag,velocity,shift,slide,oldLag,oldShift;
   // Keep rigid and deforming triangles in separate meshes. The triangle order
   // within both groups is stable, and shared boundary vertices retain rest UVs,
   // tangents, positions and normals. Splitting precedes the 16-bit index limit.
   void BuildLocks(){
    var material=Surface("hair",.32f);
    var indices=hair.faces;var w=hair.weight;
    var mobile=new bool[indices.Length/3];int dynamicSize=0;
    for(int k=0;k<indices.Length;k+=3){
     if(w[indices[k]]>0||w[indices[k+1]]>0||w[indices[k+2]]>0){
      mobile[k/3]=true;dynamicSize+=3;
     }
    }
    var rigid=new int[indices.Length-dynamicSize];var moving=new int[dynamicSize];
    int r=0,m=0;
    for(int k=0;k<indices.Length;k+=3){
     if(mobile[k/3]){
      moving[m++]=indices[k];moving[m++]=indices[k+1];moving[m++]=indices[k+2];
     }else{
      rigid[r++]=indices[k];rigid[r++]=indices[k+1];rigid[r++]=indices[k+2];
     }
    }
    try{
     hair.faces=rigid;BuildParts(hair,material,"FP_LiveHair",locks);
     hair.faces=moving;BuildParts(hair,material,"FP_LiveHair",locks);
    }finally{hair.faces=indices;}
    PrepareHair();
   }

   // Immutable, computed once on the main thread. Lanes write disjoint ranges
   // of plain managed arrays. Only the main thread may use Unity APIs or meshes.
   struct Particle {
    internal int index;
    internal float x,y,z,nx,ny,nz,follow,flex,w,mix;
    internal float ux,uy,uz,clearance,radius;
   }
   struct Collar {
    internal float x,y,z,travel,fade;
   }
   sealed class Batch {
    internal int start;
    internal Particle[] items;
    internal Collar[] collar;
    internal Vector3[] points,normals;
   }
   struct Pose {
    internal float a,b,c,d,e,f,g,h,j,k,l,m;
    internal float ax,ay,az,px,py,pz;
    internal bool measure;
   }
   Batch[] batches;
   int movingCount;
   Lane[] lanes;
   sealed class Lane {
    readonly Batch[] batches;
    readonly int start,end;
    readonly AutoResetEvent ready=new AutoResetEvent(false),done=new AutoResetEvent(false);
    readonly Thread thread;
    volatile bool stopping;
    Pose input;
    float peak;
    Exception error;
    internal Lane(Batch[] source,int from,int to){
     batches=source;start=from;end=to;
     thread=new Thread(Run);thread.IsBackground=true;
     try{thread.Start();}catch{ready.Close();done.Close();throw;}
    }
    internal void Dispatch(Pose p){input=p;ready.Set();}
    internal float Collect(){
     done.WaitOne();return peak;
    }
    internal Exception Error {get{return error;}}
    internal void Stop(){
     stopping=true;ready.Set();thread.Join();
     ready.Close();done.Close();
    }
    void Run(){
     for(;;){
      ready.WaitOne();if(stopping)return;
      try{peak=Integrate(batches,start,end,input);}
      catch(Exception e){error=e;}
      finally{done.Set();}
     }
    }
   }
   void StopWorkers(){
    if(lanes!=null)foreach(var lane in lanes)if(lane!=null)lane.Stop();
    lanes=null;
   }
   // Optional second contact frame for partially fitted locks. Each plane
   // uses the closest point on the fitted neck, in head-local metres. Keep
   // the old shoulder stream intact and resolve all source ids before dispatch.
   void PrepareCollar(){
    string path=Local("neckguard.bin");
    if(!File.Exists(path))return;
    int size=hair.pos.Length,active=0;
    var planes=new Collar[size];
    using(var input=new BinaryReader(File.OpenRead(path))){
     if(input.BaseStream.Length!=4L+16L*size||input.ReadInt32()!=size)
      throw new IOException("neck guard length");
     for(int i=0;i<size;i++){
      Vector3 axis=V(input,1.01f);
      planes[i].x=axis.x;planes[i].y=axis.y;planes[i].z=axis.z;
     }
     for(int i=0;i<size;i++){
      float gap=Get(input,.02501f);
      if(gap==0)continue;
      Collar c=planes[i];
      float norm=c.x*c.x+c.y*c.y+c.z*c.z;
      if(gap<0||hair.weight[i]<=0||Math.Abs(norm-1)>.001f)
       throw new IOException("neck guard plane");
      float fade=Mathf.Clamp01((.025f-gap)/.009f);
      planes[i].fade=fade*fade*(3-2*fade);
      planes[i].travel=.70f*gap;
      active++;
     }
    }
    for(int q=0;q<locks.Count;q++){
     var batch=batches[q];var part=locks[q];
     for(int k=0;k<batch.items.Length;k++){
      Collar c=planes[part.ids[batch.items[k].index]];
      if(c.fade<=0)continue;
      if(batch.collar==null)batch.collar=new Collar[batch.items.Length];
      batch.collar[k]=c;
     }
    }
    Log("head-local neck guard points="+active);
   }
   void Pack(Vector3[] outward,float[] gap,float top,float range){
    batches=new Batch[locks.Count];
    for(int q=0;q<locks.Count;q++){
     var part=locks[q];
     var stream=new Particle[part.dyn.Count];
     batches[q]=new Batch{start=movingCount,items=stream,points=part.vertices,normals=part.normals};
     movingCount+=stream.Length;
     for(int i=0;i<stream.Length;i++){
      int index=part.dyn[i],id=part.ids[index];
      Vector3 v=hair.pos[id],n=hair.normal[id];
      float depth=len[id],w=hair.weight[id],amount=Math.Min(depth*1.63f,1f);
      float mix=gap==null?0:Mathf.Clamp01((top-v.y)/range);
      Particle s=new Particle{index=index,x=v.x,y=v.y,z=v.z,nx=n.x,ny=n.y,nz=n.z,
       follow=w*amount*amount*(3-2*amount)*.78f,flex=w*(.13f+.87f*depth),w=w,
       mix=mix*mix*(3-2*mix),clearance=-1};
      if(mix>0){
       if(gap[id]<.085f){
        var u=outward[id];s.ux=u.x;s.uy=u.y;s.uz=u.z;s.clearance=gap[id]*.76f;
       }
       s.radius=Math.Max(gap[id]*.78f,.00025f);
      }
      stream[i]=s;
     }
    }
    PrepareCollar();
    int count=Math.Max(1,Math.Min(Math.Min(Environment.ProcessorCount-1,4),movingCount/12000));
    lanes=new Lane[count-1];
    try{
     for(int i=1;i<count;i++)lanes[i-1]=new Lane(batches,movingCount*i/count,movingCount*(i+1)/count);
    }catch(Exception ex){
     StopWorkers();lanes=new Lane[0];Log("hair scalar fallback="+ex.GetType().Name);
    }
    Log("hair moving="+movingCount+" lanes="+(lanes.Length+1));
   }
   float Solve(Pose pose){
    int issued=0;float result=0;Exception failure=null;
    try{
     for(;issued<lanes.Length;issued++)lanes[issued].Dispatch(pose);
     result=Integrate(batches,0,movingCount/(lanes.Length+1),pose);
    }finally{
     for(int i=0;i<issued;i++){
      result=Math.Max(result,lanes[i].Collect());
      if(lanes[i].Error!=null)failure=lanes[i].Error;
     }
    }
    if(failure!=null)throw new InvalidOperationException("hair lane failed",failure);
    return result;
   }
   static float Integrate(Batch[] batches,int start,int end,Pose p){
    float a=p.a,b=p.b,c=p.c,d=p.d,e=p.e,f=p.f,g=p.g,h0=p.h;
    float j=p.j,k0=p.k,l=p.l,m=p.m,ax=p.ax,ay=p.ay,az=p.az;
    float px=p.px,py=p.py,pz=p.pz,best=0;
    for(int block=0;block<batches.Length;block++){
     Batch batch=batches[block];Particle[] items=batch.items;
     Collar[] planes=batch.collar;
     Vector3[] points=batch.points,normals=batch.normals;
     int from=Math.Max(0,start-batch.start),to=Math.Min(items.Length,end-batch.start);
     for(int k=from;k<to;k++){
      Particle s=items[k];
      float x=s.x,y=s.y,z=s.z,follow=s.follow,flex=s.flex,w=s.w;
      float dx=a*x+b*y+c*z+d,dy=e*x+f*y+g*z+h0,dz=j*x+k0*y+l*z+m;
      float rho=dx*dx+dy*dy+dz*dz;
      float dr=rho>.0196f?follow*(.14f/(float)Math.Sqrt(rho)):follow;
      float sx=px+ay*z-az*y,sy=py+az*x-ax*z,sz=pz+ax*y-ay*x;
      rho=sx*sx+sy*sy+sz*sz;
      float sr=rho>.000676f?flex*(.026f/(float)Math.Sqrt(rho)):flex;
      float tx=dx*dr+sx*sr,ty=dy*dr+sy*sr,tz=dz*dr+sz*sr;
      if(s.mix>0){
       float oldX=tx,oldY=ty,oldZ=tz;
       if(s.clearance>=0){
        float nx=s.ux+a*s.ux+b*s.uy+c*s.uz,ny=s.uy+e*s.ux+f*s.uy+g*s.uz,nz=s.uz+j*s.ux+k0*s.uy+l*s.uz;
        float penetration=(dx-tx)*nx+(dy-ty)*ny+(dz-tz)*nz-s.clearance;
        if(penetration>0){
         float limit=(penetration>.05f?.05f:penetration)*w;
         tx+=limit*nx;ty+=limit*ny;tz+=limit*nz;
        }
       }
       // Tangent plane plus conservative travel relative to the moving shoulder.
       float rx=tx-dx,ry=ty-dy,rz=tz-dz;
       float r2=rx*rx+ry*ry+rz*rz,maxR=s.radius;
       if(r2>maxR*maxR){
        float ratio=w*(maxR/(float)Math.Sqrt(r2)-1f);
        tx+=ratio*rx;ty+=ratio*ry;tz+=ratio*rz;
       }
       if(s.mix<1){
        tx=oldX+(tx-oldX)*s.mix;ty=oldY+(ty-oldY)*s.mix;tz=oldZ+(tz-oldZ)*s.mix;
       }
      }
      // The upper neck remains near the head while the shoulder turns.
      // Limit only inward travel. Outward and tangential motion are free.
      if(planes!=null && planes[k].fade>0){
       Collar plane=planes[k];
       float excess=-(tx*plane.x+ty*plane.y+tz*plane.z)-plane.travel;
       if(excess>0){
        float push=excess*plane.fade;
        tx+=push*plane.x;ty+=push*plane.y;tz+=push*plane.z;
       }
      }
      int i=s.index;
      points[i].x=x+tx;points[i].y=y+ty;points[i].z=z+tz;
      float ux=s.nx+follow*(a*s.nx+b*s.ny+c*s.nz)+flex*(ay*s.nz-az*s.ny);
      float uy=s.ny+follow*(e*s.nx+f*s.ny+g*s.nz)+flex*(az*s.nx-ax*s.nz);
      float uz=s.nz+follow*(j*s.nx+k0*s.ny+l*s.nz)+flex*(ax*s.ny-ay*s.nx);
      float n2=ux*ux+uy*uy+uz*uz;
      float inv=n2>1e-16f?1f/(float)Math.Sqrt(n2):0;
      normals[i].x=ux*inv;normals[i].y=uy*inv;normals[i].z=uz*inv;
      if(p.measure){float q=tx*tx+ty*ty+tz*tz;if(q>best)best=q;}
     }
    }
    return best;
   }
   int framesSeen;
   float peak,nextReport;
   bool instrument;
   void PrepareHair(){
    float hi=float.MinValue,lo=float.MaxValue;
    for(int i=0;i<data.body.Length;i++)if(data.body[i]>=0){
     float y=data.pos[i].y;hi=Math.Max(y,hi);lo=Math.Min(y,lo);
    }
    float guardRange=Math.Max(.0001f,(hi-lo)*.71f);float guardTop=hi+.06f*(hi-lo);
    chest=Ancestor(joint,"cf_J_Spine03");
    if(!chest)chest=human.transform;
    chestBind=chest.worldToLocalMatrix*joint.localToWorldMatrix;
    previousFrame=Matrix4x4.identity;
    lastRotation=joint.rotation;lastPosition=joint.position;
    Vector3[] outward=null;float[] gap=null;
    if(File.Exists(Local("clear.bin")))using(var input=new BinaryReader(File.OpenRead(Local("clear.bin")))){
     int size=input.ReadInt32();if(size!=hair.pos.Length)throw new IOException("hair field");
     outward=new Vector3[size];gap=new float[size];
     for(int i=0;i<size;i++)outward[i]=V(input,1.01f);
     for(int i=0;i<size;i++)gap[i]=Mathf.Max(0,Get(input,1));
    }
    Pack(outward,gap,guardTop,guardRange);len=null;
    Log("upper body reference="+chest.name+" motion guard="+(outward!=null));
   }
   void Swing(bool first){
    if(movingCount==0)return;
    // Driven by the actual frame-to-frame displacement of the head and torso.
    Matrix4x4 torso=joint.worldToLocalMatrix*chest.localToWorldMatrix*chestBind;
    float dt=Mathf.Max(1f/240f,Time.deltaTime);
    Vector3 step=(Quaternion.Inverse(joint.rotation)*lastRotation).eulerAngles;
    step=new Vector3(Mathf.DeltaAngle(0,step.x),Mathf.DeltaAngle(0,step.y),Mathf.DeltaAngle(0,step.z))*Mathf.Deg2Rad;
    Vector3 move=joint.InverseTransformVector(lastPosition-joint.position);
    lastRotation=joint.rotation;lastPosition=joint.position;
    if(first||dt>.3f||move.sqrMagnitude>.025f){
     lag=velocity=shift=slide=Vector3.zero;
    }else{
     lag=Vector3.ClampMagnitude(lag+.74f*step,.23f);
     shift=Vector3.ClampMagnitude(shift+.66f*move,.022f);
     int loops=Mathf.CeilToInt(dt*100);
     float h=dt/loops;
     for(int k=0;k<loops;k++){
      velocity-=h*(115f*lag+9.8f*velocity);lag+=h*velocity;
      slide-=h*(138f*shift+11f*slide);shift+=h*slide;
     }
    }
    float diff=0;
    for(int k=0;k<12;k++)diff=Mathf.Max(diff,Mathf.Abs(previousFrame[k]-torso[k]));
    if(!first && diff<.00047f && (lag-oldLag).sqrMagnitude<2.8e-7f && (shift-oldShift).sqrMagnitude<2.6e-9f)return;
    oldLag=lag;oldShift=shift;previousFrame=torso;
    var pose=new Pose{a=torso.m00-1,b=torso.m01,c=torso.m02,d=torso.m03,
     e=torso.m10,f=torso.m11-1,g=torso.m12,h=torso.m13,
     j=torso.m20,k=torso.m21,l=torso.m22-1,m=torso.m23,
     // Strength affects inertial motion only. Shoulder guidance and contact
     // constraints continue to protect the full hair length even at zero.
     ax=lag.x*cfg.Strength,ay=lag.y*cfg.Strength,az=lag.z*cfg.Strength,
     px=shift.x*cfg.Strength,py=shift.y*cfg.Strength,pz=shift.z*cfg.Strength,measure=instrument};
    long stamp=instrument?System.Diagnostics.Stopwatch.GetTimestamp():0;
    peak=Math.Max(peak,Solve(pose));
    long solved=instrument?System.Diagnostics.Stopwatch.GetTimestamp():0;
    foreach(var p in locks){
     if(p.dyn.Count==0)continue;
     p.mesh.vertices=p.vertices;p.mesh.normals=p.normals;
    }
    framesSeen++;
    if(instrument&&Time.realtimeSinceStartup>=nextReport){
     long completed=System.Diagnostics.Stopwatch.GetTimestamp();
     double ms=1000.0/System.Diagnostics.Stopwatch.Frequency;
     nextReport=Time.realtimeSinceStartup+.18f;
     Log("motion frame="+Time.frameCount+" updates="+framesSeen+" cpuMs="+((completed-stamp)*ms).ToString("F3",Ci)+" peakMM="+(Mathf.Sqrt(peak)*1000).ToString("F3",Ci)+" lag="+lag.ToString("F4")+" shift="+shift.ToString("F5")+" head="+joint.rotation.eulerAngles.ToString("F3")+" calcMs="+((solved-stamp)*ms).ToString("F3",Ci)+" uploadMs="+((completed-solved)*ms).ToString("F3",Ci));
     peak=0;
    }
   }
  }
 }
}
