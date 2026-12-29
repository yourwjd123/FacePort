using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Reflection;
using UnityEngine;
namespace FacePort.PlayHome {
 public sealed partial class LiveHead {
  sealed partial class Binding {
   sealed class Morph {
    internal int[] index;
    internal Vector3[] d,dn;
   }
   readonly List<Part> locks=new List<Part>();
   readonly List<Part> eyes=new List<Part>();
   readonly Data hair=new Data();
   readonly Morph[] frames=new Morph[57];
   readonly float[] weights=new float[57],prev=new float[57];
   readonly Vector3[] centers=new Vector3[2];
   readonly Transform[] gaze=new Transform[2];
   readonly Quaternion[] eyeBase=new Quaternion[2];
   readonly FieldInfo eyeState=typeof(Human).GetField("eyeState",BindingFlags.Instance|BindingFlags.NonPublic);
   readonly FieldInfo mouthState=typeof(Human).GetField("mouthState",BindingFlags.Instance|BindingFlags.NonPublic);
   Animator animator;
   AnimatorCullingMode culling;
   bool cullSaved,wasClosed;
   float[] len;
   Vector3[] pos,normal;
   int eyeParam=Animator.StringToHash("EyeOpen"),mouthParam=Animator.StringToHash("MouthOpen");
   int lips;
   static float Get(BinaryReader r,float limit){
    float f=r.ReadSingle();if(!(Math.Abs(f)<=limit))throw new IOException("motion range");return f;
   }
   static Vector3 V(BinaryReader r,float l){return new Vector3(Get(r,l),Get(r,l),Get(r,l));}
   Material Surface(string name,float gloss,Texture2D atlas=null){
    Shader shader=Shader.Find("Standard");
    var mat=Keep(shader&&shader.isSupported?new Material(shader):new Material(skin));
    mat.name="FP_Live_"+name;
    mat.mainTexture=atlas?atlas:Texture(name+".png",false,true);
    if(mat.HasProperty("_Glossiness"))mat.SetFloat("_Glossiness",gloss);
    if(mat.HasProperty("_Metallic"))mat.SetFloat("_Metallic",0);
    if(mat.HasProperty("_Color"))mat.SetColor("_Color",Color.white);
    if(mat.HasProperty("_SpecTex"))mat.SetTexture("_SpecTex",Flat(new Color32(65,65,100,80)));
    if(mat.HasProperty("_EmissionMap")&&mat.HasProperty("_EmissionColor")){
     mat.SetTexture("_EmissionMap",mat.mainTexture);
     mat.SetColor("_EmissionColor",Color.white*(name=="eyes"?.165f:.032f));
     mat.EnableKeyword("_EMISSION");
    }
    Log(name+" shader="+mat.shader.name);return mat;
   }
   // The engine supplies two square tiles, each with a canonical iris radius
   // of .305 * tileSize. This is the eye chart convention, not a head landmark.
   // Preserve the measured iris colour, dark pupil, limbus and sclera. Introduce
   // a diffuse floor for the shadowed iris only; the main globe remains lit.
   static byte OpticalByte(float x){return (byte)(x>=255?255:x+.5f);}
   static float Ramp(float x){return x<=0?0:x>=1?1:x*x*(3-2*x);}
   Texture2D EyeAtlas(out Material highlight){
    highlight=null;
    var tex=Keep(new Texture2D(2,2,TextureFormat.RGBA32,true,false));
    string path=Local("eyes.png");
    if(new FileInfo(path).Length>16*1024*1024 || !tex.LoadImage(File.ReadAllBytes(path),false)
       ||tex.width!=tex.height*2 || tex.height>2048)throw new IOException("eye chart");
    tex.name="FP_eyes.png";tex.wrapMode=TextureWrapMode.Clamp;
    tex.filterMode=FilterMode.Trilinear;tex.anisoLevel=4;tex.mipMapBias=-.4f;
    var shader=Shader.Find("Unlit/Transparent");
    if(!shader||!shader.isSupported){
     tex.Apply(true,true);Log("cornea unavailable; using lit globe");return tex;
    }
    int side=tex.height,width=tex.width;
    var color=tex.GetPixels32();
    float radius=.305f*side;
    int[] count={0,0};
    // Estimate the area of each primary reflection from this atlas. Restrict
    // to the iris interior so that scleral whites are not counted as glints.
    for(int y=0;y<side;y++){
     float v=(y+.5f-.5f*side)/radius;
     for(int x=0;x<width;x++){
      float u=(x%side+.5f-.5f*side)/radius;
      var q=color[y*width+x];
      if(u*u+v*v<.75f*.75f && q.r+q.g+q.b>=610)count[x/side]++;
     }
    }
    float[] spot=new float[2];
    for(int i=0;i<2;i++)
     spot[i]=Mathf.Clamp((float)Math.Sqrt(count[i]/Math.PI)/radius*1.25f,.093f,.14f);
    for(int y=0;y<side;y++){
     float v=(y+.5f-.5f*side)/radius;
     for(int x=0;x<width;x++){
      int id=y*width+x;
      float u=(x%side+.5f-.5f*side)/radius;
      Color32 q=color[id];
      float luma=(q.r+q.g+q.b)/765f;
      float iris=1-Ramp((u*u+v*v-.85f)/.32f);
      float gain=1+.45f*iris*Ramp((luma-.042f)*12f)*(1-Ramp((luma-.22f)*4));
      // A reflected softbox slightly inside the painted highlight survives
      // minification and upper-lid occlusion at the main camera's resolution.
      float r=spot[x/side],du=u+.30f,dv=v-.19f;
      float d=(du*du+dv*dv)/(r*r);
      float spec=.94f*(1-Ramp((d-.22f)/1.3f))+.06f*(1-Ramp(d/8));
      float alpha=.16f+.49f*iris;
      float shine=Ramp((luma-.62f)/.24f)*iris;
      float glint=spec>shine?spec:shine;
      q.a=OpticalByte(255*(alpha+(1-alpha)*glint));
      q.r=OpticalByte(q.r*gain*(1-spec)+255*spec);
      q.g=OpticalByte(q.g*gain*(1-spec)+248*spec);
      q.b=OpticalByte(q.b*gain*(1-spec)+240*spec);
      color[id]=q;
     }
    }
    tex.Apply(true,true);
    var overlay=Keep(new Texture2D(width,side,TextureFormat.RGBA32,true,false));
    overlay.SetPixels32(color);overlay.Apply(true,true);overlay.name="FP_reflection";
    overlay.filterMode=FilterMode.Trilinear;overlay.wrapMode=TextureWrapMode.Clamp;
    overlay.anisoLevel=4;overlay.mipMapBias=-.5f;
    highlight=Keep(new Material(shader));highlight.name="FP_CornealLight";
    highlight.mainTexture=overlay;highlight.renderQueue=3001;
    Log("cornea "+shader.name+" iris fill+glint "+spot[0].ToString("F3",Ci)+"/"+spot[1].ToString("F3",Ci));
    return tex;
   }
   void PrepareMotion(){
    foreach(string a in Environment.GetCommandLineArgs())if(a=="-fpLiveProbe")instrument=true;
    int hairCount=0;
    if(!cfg.Hair){hair.Read(0,"hair");hairCount=hair.pos.Length;}
    using(var r=new BinaryReader(File.OpenRead(Local("motion.bin")))){
     if(Encoding.ASCII.GetString(r.ReadBytes(8))!="FPLIVE02"||r.ReadInt32()!=data.pos.Length||r.ReadInt32()!=hairCount)throw new IOException("motion header mismatch");
     int count=r.ReadInt32();if(count!=(cfg.Static?0:39))throw new IOException("D5 group count");
     centers[0]=V(r,1);centers[1]=V(r,1);
     if(hairCount>0){
      len=new float[hairCount];
      for(int i=0;i<len.Length;i++)len[i]=Get(r,1);
     }
     for(int c=0;c<count;c++){
      int id=r.ReadInt32(),n=r.ReadInt32();
      if(id<1||id>=frames.Length||frames[id]!=null||n<1||n>data.pos.Length)throw new IOException("wrong channel");
      var frame=frames[id]=new Morph{index=new int[n],d=new Vector3[n],dn=new Vector3[n]};
      for(int i=0;i<n;i++){
       int k=r.ReadInt32();if(k<0||k>=data.pos.Length||data.body[k]>=0)throw new IOException("morph on body anchor");
       frame.index[i]=k;
      }
      for(int i=0;i<n;i++)frame.d[i]=V(r,.08f);
      for(int i=0;i<n;i++)frame.dn[i]=V(r,1);
     }
     if(r.BaseStream.Length!=r.BaseStream.Position)throw new IOException("motion length");
    }
    if(!cfg.Hair)BuildLocks();
    if(cfg.Static){Log("static head hairParts="+locks.Count);return;}
    animator=human.head.Anime;
    if(!animator||eyeState==null||mouthState==null)throw new IOException("missing native expression controller");
    lips=animator.GetLayerIndex("LipSync");
    pos=new Vector3[data.pos.Length];normal=new Vector3[pos.Length];
    foreach(var part in parts)part.mesh.MarkDynamic();
    Material highlight;var chart=EyeAtlas(out highlight);
    var eyeMaterial=Surface("eyes",.37f,chart);
    var bones=Member<Array>(human.EyeLook,"rotateBones");
    foreach(var item in bones){
     var t=Member<Transform>(item,"bone");
     int i=t.name.EndsWith("_L")?1:0;
     gaze[i]=t;eyeBase[i]=(Quaternion)item.GetType().GetField("baseRot",BindingFlags.Instance|BindingFlags.NonPublic|BindingFlags.Public).GetValue(item);
    }
    for(int i=0;i<2;i++){
     if(!gaze[i])throw new IOException("missing PH eye pivot");
     var eye=new Data();eye.Read(0,"eye"+i);
     BuildParts(eye,eyeMaterial,"FP_LiveEye",eyes);
     if(eyes.Count!=i+1)throw new IOException("unexpected eye partition");
     eyes[i].go.transform.localPosition=centers[i];
     if(highlight){
      // Lift the highlight by 0.5% of the globe radius so it survives the game's depth prepass.
      var rim=new GameObject("FP_Cornea_"+i);rim.layer=eyes[i].go.layer;
      rim.transform.SetParent(eyes[i].go.transform,false);
      rim.transform.localScale=Vector3.one*1.005f;
      rim.AddComponent<MeshFilter>().sharedMesh=eyes[i].mesh;
      var renderer=rim.AddComponent<MeshRenderer>();renderer.sharedMaterial=highlight;
      renderer.shadowCastingMode=UnityEngine.Rendering.ShadowCastingMode.Off;renderer.receiveShadows=false;
     }
     var globe=eyes[i].go.GetComponent<Renderer>();
     globe.shadowCastingMode=UnityEngine.Rendering.ShadowCastingMode.Off;globe.receiveShadows=false;
    }
    Log("D5=39 native lid/mouth and "+gaze[0].name+" "+gaze[1].name+" hairParts="+locks.Count);
   }
   void ShowMotion(){
    if(animator){culling=animator.cullingMode;cullSaved=true;animator.cullingMode=AnimatorCullingMode.AlwaysAnimate;}
    foreach(var part in eyes)part.go.SetActive(true);
    foreach(var part in locks)part.go.SetActive(true);
   }
   void ReleaseMotion(){
    StopWorkers();
    if(animator&&cullSaved)animator.cullingMode=culling;
    foreach(var part in eyes)part.Destroy();eyes.Clear();
    foreach(var part in locks)part.Destroy();locks.Clear();
   }
   void Expression(){
    float open=Mathf.Clamp01(animator.GetFloat(eyeParam)),shut=1-open;
    float voice=lips>=0?Mathf.Clamp01(animator.GetLayerWeight(lips)):0f;
    float mouth=Mathf.Clamp01(animator.GetFloat(mouthParam)+voice*.83f);
    string eye=(string)eyeState.GetValue(human),lip=(string)mouthState.GetValue(human);
    Array.Clear(weights,0,weights.Length);
    int partial=0,brow=0;float amount=1,eyebrow=1;
    switch(eye){
     case "Eye_Wink_L":partial=2;break;
     case "Eye_Wink_R":partial=3;break;
     case "Eye_Mabusii_L":partial=7;break;
     case "Eye_Mabusii_R":partial=8;break;
     case "Eye_Yugami_L":partial=10;brow=24;break;
     case "Eye_Yugami_R":partial=11;brow=25;break;
     case "Eye_Egao":partial=5;brow=16;break;
     case "Eye_Yorokobi":case "Eye_Emi":case "Eye_Tere":case "Eye_Niyake":partial=4;brow=16;amount=.85f;break;
     case "Eye_Odoroki":partial=9;brow=23;break;
     case "Eye_Nigawarai":partial=6;brow=20;amount=.65f;break;
     case "Eye_Doyagao":case "Eye_Kimegao":case "Eye_Zimangao":partial=14;brow=17;break;
     case "Eye_Hosome":case "Eye_Zitome":case "Eye_Mikudasi":case "Eye_Utori":partial=13;break;
     case "Eye_Akire":case "Eye_Gatukari":partial=14;brow=21;break;
     case "Eye_Ikari":case "Eye_Gekido":partial=9;brow=19;break;
     case "Eye_Sinken":case "Eye_Takurami":case "Eye_Tun":case "Eye_Fukigen":partial=14;brow=18;break;
     case "Eye_Kangae":partial=14;brow=24;eyebrow=.65f;break;
     case "Eye_Komari":case "Eye_Kanasii":partial=14;brow=20;break;
     case "Eye_Oonaki":case "Eye_Itagari":case "Eye_Gekituu":partial=15;brow=21;break;
    }
    weights[1]=shut;
    if(partial!=0)weights[partial]=open*amount;
    if(brow!=0)weights[brow]=eyebrow;
    int closed=0,opened=42;
    switch(lip){
     case "Mouth_Yorokobi":case "Mouth_Nigawarai":case "Mouth_Niyake":case "Mouth_Doyagao":case "Mouth_Takurami":closed=26;opened=27;break;
     case "Mouth_Egao":closed=28;opened=29;break;
     case "Mouth_Odoroki":opened=56;break;
     case "Mouth_Tun":case "Mouth_Fukigen":case "Mouth_Ikari":case "Mouth_Gekido":case "Mouth_Komari":case "Mouth_Kanasii":case "Mouth_Oonaki":case "Mouth_Itagari":closed=30;opened=31;break;
     case "Mouth_Fukure":case "Mouth_Ochobo":case "Mouth_Kuchibue":case "Mouth_Kiss_a":case "Mouth_Kiss_b":closed=34;opened=35;break;
     case "Mouth_Kuisibari":opened=53;break;
     case "Mouth_Sakebi":opened=52;break;
    }
    if(closed!=0)weights[closed]=1-mouth;
    weights[opened]=mouth;
   }
   bool Drive(bool first){
    if(!cfg.Hair)Swing(first);
    if(cfg.Static)return false;
    for(int i=0;i<2;i++){
     Quaternion q=Quaternion.Inverse(eyeBase[i])*gaze[i].localRotation;
     var v=q.eulerAngles;
     float pitch=Mathf.Clamp(Mathf.DeltaAngle(0,v.x),-12f,12f),yaw=Mathf.Clamp(Mathf.DeltaAngle(0,v.y),-18f,18f);
     eyes[i].go.transform.localRotation=Quaternion.Euler(pitch,yaw,0);
    }
    Expression();
    if(instrument && weights[1]>.33f && !wasClosed)Log("native blink frame="+Time.frameCount+" closure="+weights[1].ToString("F4",Ci));
    wasClosed=weights[1]>.33f;
    bool dirty=first;
    for(int k=1;k<weights.Length;k++){
     float x=weights[k];
     if(!first && k>=16)x=Mathf.Lerp(prev[k],x,1-Mathf.Exp(-Time.deltaTime*31f));
     if(Mathf.Abs(x-prev[k])>.00001f)dirty=true;
     prev[k]=x;
    }
    if(!dirty)return false;
    Array.Copy(data.pos,pos,pos.Length);Array.Copy(data.normal,normal,pos.Length);
    for(int k=1;k<prev.Length;k++){
     float w=prev[k];if(w<=0)continue;
     var f=frames[k];
     for(int i=0;i<f.index.Length;i++){
      int id=f.index[i];pos[id]+=w*f.d[i];normal[id]+=w*f.dn[i];
     }
    }
    foreach(var p in parts){
     for(int i=0;i<p.ids.Length;i++){
      int j=p.ids[i];if(data.body[j]>=0)continue;
      p.vertices[i]=pos[j];p.normals[i]=normal[j].normalized;
     }
    }
    return true;
   }
  }
 }
}
