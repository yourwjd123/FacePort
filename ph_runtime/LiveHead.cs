using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection;
using System.IO;
using System.Text;
using Character;
using IllusionPlugin;
using UnityEngine;
using UObj=UnityEngine.Object;

[assembly: System.Reflection.AssemblyVersion("3.0.0.0")]
[assembly: System.Reflection.AssemblyTitle("FacePort PlayHome M3")]

namespace FacePort.PlayHome
{
    // Dedicated local validation session. No assembly hooks or character/save writes.
    public sealed partial class LiveHead : IEnhancedPlugin
    {
        static string Root, Store, Cards, CardName, CardPath;
        const string Signal="reload.txt";
        static readonly CultureInfo Ci=CultureInfo.InvariantCulture;
        bool enabled,inside;
        float checkAfter,seenAt;
        int ownerId;
        EditScene scene;
        EditMode mode;
        Female owner;
        Binding binding;
        CardFileList.LoadEvent cardLoad;
        static T Member<T>(object instance,string field) where T:class
        {
            var info=instance.GetType().GetField(field,BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance);
            T value=info==null?null:info.GetValue(instance) as T;
            if(value==null)throw new InvalidOperationException("missing edit event "+field);
            return value;
        }
        static string trace,ready;
        string qaPath, lastQA;
        static bool Select(string id)
        {
            if(id==null || id.Length!=16)return false;
            foreach(char c in id)if("0123456789abcdef".IndexOf(c)<0)return false;
            var folder=Path.Combine(Store,id);
            if(!Directory.Exists(folder)||(new DirectoryInfo(folder).Attributes&FileAttributes.ReparsePoint)!=0)return false;
            Root=folder;
            CardName="FacePort3_"+id+".png";
            CardPath=Path.Combine(Cards,CardName);
            return true;
        }
        static bool SelectCard(string file)
        {
            var name=Path.GetFileNameWithoutExtension(file);
            return name.StartsWith("FacePort3_",StringComparison.Ordinal) && Select(name.Substring(10))
                 && String.Equals(Path.GetFullPath(file),CardPath,StringComparison.OrdinalIgnoreCase);
        }
        bool cardMode,verifyOnce,nativeLoad,verifiedCall;
        float pendingAt;
        byte[] expectedHead;
        DataCustomEdit ui;
        static bool Same(byte[] a,byte[] b)
        {
            if(a==null||b==null||a.Length!=b.Length)return false;
            for(int i=0;i<a.Length;i++)if(a[i]!=b[i])return false;
            return true;
        }
        static byte[] HeadBytes(CustomParameter param)
        {
            using(var ms=new MemoryStream())
            using(var bw=new BinaryWriter(ms)){
                param.head.Save(bw,SEX.FEMALE);
                bw.Flush();return ms.ToArray();
            }
        }
        static byte[] CheckCard()
        {
            var source=new FileInfo(Local(CardName));var file=new FileInfo(CardPath);
            if(!source.Exists||!file.Exists||file.Length<32||file.Length>16777216||file.Length!=source.Length
                ||(file.Attributes&FileAttributes.ReparsePoint)!=0 ||(source.Attributes&FileAttributes.ReparsePoint)!=0)
                throw new IOException("missing card or size mismatch");
            var bytes=File.ReadAllBytes(file.FullName);
            if(!Same(bytes,File.ReadAllBytes(source.FullName)))throw new IOException("card copy differs from project");
            var parsed=new CustomParameter(SEX.FEMALE);
            using(var ms=new MemoryStream(bytes,false))
            using(var reader=new BinaryReader(ms)){
                if(!parsed.Load(reader,true,false))throw new IOException("PH rejected character data");
            }
            return HeadBytes(parsed);
        }
        void Subscribe()
        {
            // Unity invokes the stock persistent import before this optional runtime listener.
            ui=Member<DataCustomEdit>(mode,"data");
            var list=Member<CardFileList>(ui,"caraList");
            cardLoad=Member<CardFileList.LoadEvent>(list,"onLoad");
            nativeLoad=false;
            for(int i=0;i<cardLoad.GetPersistentEventCount();i++){
                var obj=cardLoad.GetPersistentTarget(i);
                var method=cardLoad.GetPersistentMethodName(i);
                if(obj==ui&&method=="Chara_Load")nativeLoad=true;
            }
            cardLoad.AddListener(OnCardRead);
            Log("card guard subscribed; PH Chara_Load="+nativeLoad);
        }
        bool CurrentSlot()
        {
            return Valid()&&ui&&Member<Human>(ui,"human")==owner;
        }
        void VerifyRead()
        {
            // Call the same event as CardFileList.LoadExe. Its persistent target executes
            // the actual DataCustomEdit.Chara_Load -> Female.Load -> EditMode.LoadedHuman.
            verifyOnce=false;
            if(!nativeLoad||!CurrentSlot())throw new InvalidOperationException("no active native load route");
            if(!File.Exists(CardPath))throw new FileNotFoundException("test card absent");
            CheckCard();
            Log("verify invoking native CardFileList.onLoad - full character");
            verifiedCall=true;
            try{cardLoad.Invoke(CardPath,31);}
            finally{verifiedCall=false;}
            if(expectedHead==null)throw new InvalidOperationException("native event did not confirm card");
        }
        void OnCardRead(string file,int filter)
        {
            try{
                if(!enabled)return;
                if(!cardMode){Stop("character load requested");return;}
                verifyOnce=false;
                expectedHead=null;
                Release("character load");
                if(!nativeLoad || (filter & 2)==0 || String.IsNullOrEmpty(file) || !CurrentSlot()
                   || !SelectCard(file)){
                    Log("native retained: different card, slot, or filter");return;
                }
                // Both the menu and the one-shot QA route arrive here, after PH reads the file.
                byte[] wanted=CheckCard();
                if(!Same(wanted,HeadBytes(owner.customParam)))throw new IOException("loaded PH head does not match card");
                pendingAt=Time.realtimeSinceStartup+.70f;
                expectedHead=wanted;
                Log("PH card confirmed: "+(verifiedCall?"verify":"manual")+" filter="+filter+" current head matched");
            }catch(Exception e){expectedHead=null;Log("card rejected "+e);}
        }
        void CheckPending(float now)
        {
            if(verifyOnce){VerifyRead();return;}
            if(expectedHead==null || now<pendingAt)return;
            if(scene.InFading || scene.GC==null || scene.GC.sceneCtrl==null || scene.GC.sceneCtrl.IsFading || scene.GC.sceneCtrl.IsReserve)return;
            byte[] prior=expectedHead;expectedHead=null;
            if(!CurrentSlot() || !Same(prior,CheckCard()) || !Same(prior,HeadBytes(owner.customParam)))
                throw new IOException("card changed before activation");
            var lines=File.ReadAllLines(Local(Signal));
            if(lines.Length==0 || lines[0].Trim().Length==0)throw new IOException("no active local revision");
            var config=new Options(lines);config.Native=false;
            Apply(config,lines[0].Trim());
        }
        void Stop(string reason)
        {
            enabled=false;
            Camera.onPreCull-=BeforeRender;
            expectedHead=null;verifyOnce=false;
            Unsubscribe(); Leave();
            Log("disarmed "+reason);
        }
        void Unsubscribe()
        {
            if(cardLoad!=null){
                try{cardLoad.RemoveListener(OnCardRead);}
                catch(Exception e){Log("card guard release "+e);}
                cardLoad=null;
            }
            ui=null;nativeLoad=false;
        }
        void TargetLost(string reason)
        {
            if(!cardMode){Stop(reason);return;}
            verifyOnce=false;expectedHead=null;
            Unsubscribe();Leave();Log("native restored: "+reason);
        }

        public string Name { get {return "FacePort PH M3";} }
        public string Version { get {return "3.0.0";} }
        public string[] Filter { get {return new string[]{"PlayHome64bit"};} }
        static string Local(string file){return Path.Combine(Root,file);}
        static void Log(string message)
        {
            try{File.AppendAllText(trace,DateTime.Now.ToString("s")+" "+message+Environment.NewLine);}
            catch(Exception){Debug.Log("[FPLive] "+message);}
        }
        public void OnApplicationStart()
        {
            if(!String.Equals(Path.GetFileName(Application.dataPath),"PlayHome64bit_Data",StringComparison.OrdinalIgnoreCase))return;
            var data=Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Application.dataPath),"UserData"));
            Cards=Path.Combine(data,@"Chara\female");
            Store=Path.Combine(data,"FacePort3");
            if(!Directory.Exists(Store)||(new DirectoryInfo(Store).Attributes&FileAttributes.ReparsePoint)!=0)return;
            bool probe=false,qa=false;
            foreach(string a in Environment.GetCommandLineArgs()){
                if(a=="-fpPHFemaleMaker")cardMode=true;
                if(a=="-fpLiveProbe")probe=true;
                if(a=="-fp3QA")qa=true;
                if(a.StartsWith("-fp3=",StringComparison.Ordinal))verifyOnce=Select(a.Substring(5));
            }
            if(!cardMode)return;
            if(probe && qa)qaPath=Path.Combine(Store,"test-load.txt");
            trace=Path.Combine(Store,"session.log");
            ready=Path.Combine(Store,"session.ready");
            File.WriteAllText(trace,"");
            File.WriteAllText(ready,"");
            enabled=true;
            Camera.onPreCull+=BeforeRender;
            Log("armed "+Version+" color="+QualitySettings.activeColorSpace+" card="+cardMode+" verify="+verifyOnce);
        }
        void Release(string why)
        {
            if(binding==null)return;
            var b=binding;binding=null;
            try{b.Restore();Log("native restored "+why);}
            catch(Exception e){Log("restore problem "+e);}
        }
        void Leave()
        {
            Release("session ended");
            scene=null;mode=null;owner=null;ownerId=0;inside=false;
        }
        bool Valid()
        {
            return scene && scene.isActiveAndEnabled && mode && (cardMode||mode.isActiveAndEnabled) && mode.Sex==SEX.FEMALE
                && owner && owner.gameObject.activeInHierarchy && owner.sex==SEX.FEMALE && owner.HeroineID==HEROINE.RITSUKO
                && scene.NowCharaName()==Female.HeroineName(HEROINE.RITSUKO);
        }
        void FindTarget(float now)
        {
            scene=UObj.FindObjectOfType<EditScene>();
            if(!scene || scene.InFading || scene.GC==null || scene.GC.sceneCtrl==null || scene.GC.sceneCtrl.IsFading)return;
            mode=UObj.FindObjectOfType<EditMode>();
            owner=null;
            foreach(Female candidate in UObj.FindObjectsOfType<Female>()){
                if(candidate.HeroineID==HEROINE.RITSUKO && candidate.sex==SEX.FEMALE){
                    owner=candidate;break;
                }
            }
            if(!Valid() || !mode.isActiveAndEnabled || owner.head==null || owner.body==null) {ownerId=0;return;}
            int id=owner.GetInstanceID();
            if(id!=ownerId){ownerId=id;seenAt=now;return;}
            if(now-seenAt<.65f)return;
            try{Subscribe();}
            catch(Exception e){Stop("cannot guard card loads "+e);return;}
            inside=true;
            Log("EditScene RITSUKO id="+id);
        }
        void TestRequest()
        {
            if(qaPath==null || !File.Exists(qaPath) || new FileInfo(qaPath).Length>128)return;
            string request=File.ReadAllText(qaPath).Trim();
            if(request==lastQA || request.Length==0)return;
            lastQA=request;
            if(Select(request))verifyOnce=true;
        }
        void Apply(Options cfg,string version)
        {
            if(cfg.Native)
            {
                Release("native option");
            }
            else
            {
                // Build and validate all CPU/GPU resources before disabling the previous head.
                var next=new Binding();
                try{next.Prepare(owner,cfg);}
                catch{next.Restore();throw;}
                Release("revision");
                binding=next;
                try{binding.Show();}
                catch{Release("activation failed");throw;}
            }
            File.WriteAllText(ready,version+Environment.NewLine);
            Log("ready "+version+" "+(cfg.Native?"native":(cfg.Static?"static":"dynamic")));
        }
        public void OnUpdate()
        {
            if(!enabled)return;
            try{
                float t=Time.realtimeSinceStartup;
                if(inside && !Valid()){TargetLost("character or scene changed");return;}
                if(t<checkAfter)return;
                checkAfter=t+.40f;
                if(!inside)FindTarget(t);
                if(inside){TestRequest();CheckPending(t);}
            }catch(Exception e){Log("update failed "+e);}
        }
        public void OnLateUpdate(){}
        // PH LookAtRotator can run after IPA LateUpdate. Read the completed pose once per rendered frame.
        void BeforeRender(Camera camera)
        {
            if(!enabled||binding==null)return;
            try{
                if(!Valid() || !binding.Attached()){TargetLost("target changed");return;}
                binding.Follow();
            }catch(Exception e){Log("follow failed "+e);Release("follow error");}
        }
        public void OnApplicationQuit(){if(enabled)Stop("quit");}
        public void OnLevelWasLoaded(int level){if(enabled && inside)TargetLost("scene changed");}
        public void OnLevelWasInitialized(int level){}
        public void OnFixedUpdate(){}

        sealed class Options
        {
            public bool Hair=false,Native,Static,Body=true;
            public string ShaderName="body";
            public float Strength=1f,HairScale=1f, HairY=0f, HairZ=0f;
            public Options(string[] lines)
            {
                for(int i=1;i<lines.Length;i++){
                    var pair=lines[i].Split('=');
                    if(pair.Length!=2)continue;
                    string k=pair[0].Trim().ToLowerInvariant(), v=pair[1].Trim().ToLowerInvariant();
                    switch(k){
                        case "static": Static=v=="1";break;
                        case "strength": Strength=Clamp(v,0f,1.50f);break;
                        case "native": Native=v=="1";break;
                        case "hair": Hair=v!="0";break;
                        case "body": Body=v!="0";break;
                        case "shader": ShaderName=v;break;
                        case "hairscale": HairScale=Clamp(v,.85f,1.2f);break;
                        case "hairy": HairY=Clamp(v,-.03f,.03f);break;
                        case "hairz": HairZ=Clamp(v,-.03f,.03f);break;
                    }
                }
            }
            static float Clamp(string s,float a,float b)
            {
                float v=float.Parse(s,Ci);
                if(!(v>=a && v<=b))throw new IOException("hair transform");
                return v;
            }
        }

        sealed class Data
        {
            public Vector3[] pos,normal;
            public Vector4[] tangent;
            public Vector2[] uv;
            public int[] faces,body;
            public float[] weight;
            public int anchorCount;
            static float Number(BinaryReader r,float limit)
            {
                float f=r.ReadSingle();
                if(!(Math.Abs(f)<=limit))throw new IOException("invalid float");
                return f;
            }
            static Vector3 Read3(BinaryReader r)
            {
                return new Vector3(Number(r,2),Number(r,2),Number(r,2));
            }
            public void Read(int bodyCount,string stream="head")
            {
                using(var r=new BinaryReader(File.OpenRead(Local(stream+".bin")))){
                    if(Encoding.ASCII.GetString(r.ReadBytes(8))!="FPHEAD01")throw new IOException("head magic");
                    int n=r.ReadInt32(),t=r.ReadInt32();
                    if(n<3 || n>500000 || t<1 || t>1000000)throw new IOException("head size");
                    long bytes=16L+36L*n+12L*t;
                    bool weighted=r.BaseStream.Length==bytes+4L*n;
                    if(!weighted && r.BaseStream.Length!=bytes)throw new IOException("head length");
                    pos=new Vector3[n];normal=new Vector3[n];uv=new Vector2[n];
                    faces=new int[t*3];body=new int[n];weight=new float[n];
                    for(int i=0;i<n;i++)pos[i]=Read3(r);
                    for(int i=0;i<n;i++)normal[i]=Read3(r).normalized;
                    for(int i=0;i<n;i++)uv[i]=new Vector2(Number(r,128),Number(r,128));
                    for(int i=0;i<faces.Length;i++){
                        int f=r.ReadInt32();if(f<0 || f>=n)throw new IOException("face index");
                        faces[i]=f;
                    }
                    for(int i=0;i<n;i++){
                        int b=r.ReadInt32();if(b< -1 || b>=bodyCount)throw new IOException("body index "+b+" vs "+bodyCount);
                        body[i]=b;
                    }
                    for(int i=0;i<n;i++){
                        float w=weighted?Number(r,1):1f;
                        if(w<0)throw new IOException("negative weight");
                        if(stream=="hair")weight[i]=w;
                        if(body[i]>=0){weight[i]=w;if(w>=1f)anchorCount++;}
                    }
                    Log("mesh vertices="+n+" tris="+t+" exactAnchors="+anchorCount+" weighted="+weighted);
                }
                BuildTangents();
            }
            void BuildTangents()
            {
                int n=pos.Length,positive=0,negative=0;
                var s=new Vector3[n];var t=new Vector3[n];
                for(int i=0;i<faces.Length;i+=3){
                    int a=faces[i],b=faces[i+1],c=faces[i+2];
                    var x=pos[b]-pos[a];var y=pos[c]-pos[a];
                    float dot=Vector3.Dot(Vector3.Cross(x,y),normal[a]+normal[b]+normal[c]);
                    if(dot>0)positive++;if(dot<0)negative++;
                    var st=uv[b]-uv[a];var xy=uv[c]-uv[a];
                    float det=st.x*xy.y-st.y*xy.x;
                    if(Math.Abs(det)<1e-12f)continue;
                    Vector3 u=(x*xy.y-y*st.y)/det,v=(y*st.x-x*xy.x)/det;
                    s[a]+=u;s[b]+=u;s[c]+=u;
                    t[a]+=v;t[b]+=v;t[c]+=v;
                }
                Log("winding positive="+positive+" negative="+negative);
                if(negative>positive)throw new IOException("inward winding");
                tangent=new Vector4[n];
                for(int i=0;i<n;i++){
                    Vector3 a=normal[i],u=s[i];
                    Vector3.OrthoNormalize(ref a,ref u);
                    tangent[i]=new Vector4(u.x,u.y,u.z,Vector3.Dot(Vector3.Cross(a,u),t[i])<0?-1f:1f);
                }
            }
        }
        sealed class Part
        {
            public Mesh mesh;
            public GameObject go;
            public Vector3[] vertices,normals;
            public int[] ids;
            public readonly List<int> dyn=new List<int>();
            public void Init(string name,Transform root,Renderer face,Material mat,Data d,int[] indices,int[] tri)
            {
                int n=indices.Length;
                ids=indices;
                vertices=new Vector3[n];normals=new Vector3[n];
                var tex=new Vector2[n];var tan=new Vector4[n];
                for(int i=0;i<n;i++){
                    int k=ids[i];vertices[i]=d.pos[k];normals[i]=d.normal[k];
                    tex[i]=d.uv[k];tan[i]=d.tangent[k];
                    if(d.weight[k]>0)dyn.Add(i);
                }
                mesh=new Mesh();mesh.name=name;
                if(dyn.Count>0)mesh.MarkDynamic();
                mesh.vertices=vertices;mesh.normals=normals;mesh.uv=tex;mesh.tangents=tan;mesh.triangles=tri;
                var bounds=mesh.bounds;bounds.Expand(.08f);mesh.bounds=bounds;
                go=new GameObject(name);go.SetActive(false);go.layer=face.gameObject.layer;
                go.transform.SetParent(root,false);
                go.AddComponent<MeshFilter>().sharedMesh=mesh;
                var rr=go.AddComponent<MeshRenderer>();
                rr.shadowCastingMode=face.shadowCastingMode;rr.receiveShadows=face.receiveShadows;
                rr.lightProbeUsage=face.lightProbeUsage;
                rr.reflectionProbeUsage=face.reflectionProbeUsage;
                rr.probeAnchor=face.probeAnchor?face.probeAnchor:root;
                rr.sharedMaterial=mat;
            }
            public void Destroy()
            {
                if(go){go.SetActive(false);UObj.Destroy(go);}
                if(mesh)UObj.Destroy(mesh);
            }
        }
        sealed class HairState
        {
            public Transform root;
            public Vector3 pos,scale;
            public void Apply(Transform t,Transform joint,Options cfg)
            {
                root=t;pos=t.localPosition;scale=t.localScale;
                var next=joint.InverseTransformPoint(t.position)*cfg.HairScale+new Vector3(0,cfg.HairY,cfg.HairZ);
                root.localScale=scale*cfg.HairScale;
                root.position=joint.TransformPoint(next);
            }
            public void Reset(){if(root){root.localScale=scale;root.localPosition=pos;}}
        }
        sealed partial class Binding
        {
            readonly List<Part> parts=new List<Part>();
            readonly List<UObj> own=new List<UObj>();
            readonly Dictionary<Renderer,bool> hidden=new Dictionary<Renderer,bool>();
            readonly List<HairState> hairs=new List<HairState>();
            readonly List<Vector3> bodyPos=new List<Vector3>();
            readonly List<Vector3> bodyNormals=new List<Vector3>();
            readonly Data data=new Data();
            Transform joint;
            Female human;
            SkinnedMeshRenderer face,body;
            MaterialPropertyBlock previous;
            Material skin;
            Texture2D bodyTex;
            Options cfg;
            Mesh baked,origBody;
            Vector3[] initial;
            int lastFrame=-1;
            T Keep<T>(T value) where T:UObj {own.Add(value);return value;}
            Texture2D Texture(string filename,bool linear,bool required)
            {
                string path=Local(filename);
                if(!required&&!File.Exists(path))return null;
                var info=new FileInfo(path);
                if(!info.Exists || info.Length>192*1024*1024)throw new IOException("missing or oversize "+filename);
                var tex=Keep(new Texture2D(2,2,TextureFormat.RGBA32,true,linear));
                if(!tex.LoadImage(File.ReadAllBytes(path),false))throw new IOException("decoding "+filename);
                tex.name="FP_"+filename;tex.wrapMode=TextureWrapMode.Clamp;tex.filterMode=FilterMode.Trilinear;
                tex.anisoLevel=4;tex.Apply(true,true);
                Log(filename+" "+tex.width+"x"+tex.height+" "+tex.format+" linear="+linear);
                return tex;
            }
            Texture2D Flat(Color32 value)
            {
                var tex=Keep(new Texture2D(1,1,TextureFormat.RGBA32,false,true));
                tex.SetPixel(0,0,value);tex.Apply(false,true);return tex;
            }
            void PrepareSkin()
            {
                Material basis=body.sharedMaterial;
                if(cfg.ShaderName=="face")basis=face.sharedMaterial;
                if(cfg.ShaderName=="body"||cfg.ShaderName=="face"){
                    if(!basis||!basis.HasProperty("_MainTex"))throw new InvalidOperationException("missing PH skin shader");
                    skin=Keep(new Material(basis));
                }else{
                    var sh=Shader.Find(cfg.ShaderName=="standard"?"Standard":cfg.ShaderName=="unlit"?"Unlit/Texture":"");
                    if(!sh||!sh.isSupported)throw new InvalidOperationException("shader "+cfg.ShaderName);
                    skin=Keep(new Material(sh));
                    if(skin.HasProperty("_Glossiness"))skin.SetFloat("_Glossiness",.25f);
                }
                skin.name="FP_LiveSkin";
                skin.mainTexture=Texture("head.png",false,true);
                skin.mainTextureScale=Vector2.one;
                skin.mainTextureOffset=Vector2.zero;
                if(skin.HasProperty("_SpecTex")){
                    var spec=Texture("head_spec.png",true,false);
                    skin.SetTexture("_SpecTex",spec?spec:Flat(new Color32(255,255,140,230)));
                }
                if(skin.HasProperty("_BumpMap")){
                    var bump=Texture("head_bump.png",true,false);
                    skin.SetTexture("_BumpMap",bump?bump:Flat(new Color32(255,128,255,128)));
                }
                if(cfg.Body)bodyTex=Texture("body.png",false,false);
                Log("skin="+skin.shader.name+" layer="+face.gameObject.layer+" bodyOverride="+(bodyTex!=null));
            }
            static Transform Ancestor(Transform node,string name)
            {
                for(;node!=null;node=node.parent)if(node.name==name)return node;
                return null;
            }
            public void Prepare(Female f,Options options)
            {
                human=f;cfg=options;
                foreach(var r in f.GetComponentsInChildren<SkinnedMeshRenderer>(false)){
                    if(!r.sharedMesh)continue;
                    if(r.name=="cf_O_head")face=r;
                    if(r.enabled && (r.name=="cf_O_body_00"||r.name=="O_body_a"))body=r;
                }
                if(!face || !body)throw new InvalidOperationException("missing native head/body");
                joint=Ancestor(face.transform,"cf_J_Head_s");
                if(!joint)throw new InvalidOperationException("missing cf_J_Head_s");
                origBody=body.sharedMesh;baked=Keep(new Mesh());baked.MarkDynamic();
                Log("found "+face.name+" "+body.name+" v="+origBody.vertexCount);
                data.Read(origBody.vertexCount);
                if(data.anchorCount<3)throw new IOException("insufficient seam anchors");
                PrepareSkin();BuildParts(data,skin,"FP_LiveHead",parts);PrepareMotion();
                Follow();
            }
            void BuildParts(Data data,Material skin,string title,List<Part> parts)
            {
                // Split at triangle boundaries and keep a mapping for duplicated seam vertices.
                var local=new Dictionary<int,int>();
                var ids=new List<int>();var tri=new List<int>();
                for(int i=0;i<data.faces.Length;){
                    while(i<data.faces.Length && ids.Count<=63997){
                        for(int j=0;j<3;j++){
                            int index=data.faces[i++],sub;
                            if(!local.TryGetValue(index,out sub)){
                                sub=ids.Count;ids.Add(index);local.Add(index,sub);
                            }
                            tri.Add(sub);
                        }
                    }
                    string name=title+"_"+parts.Count;
                    Part part=new Part();parts.Add(part);
                    part.Init(name,joint,face,skin,data,ids.ToArray(),tri.ToArray());
                    local.Clear();ids.Clear();tri.Clear();
                }
            }
            void Hide(Renderer r)
            {
                if(r && !hidden.ContainsKey(r)){hidden.Add(r,r.enabled);r.enabled=false;}
            }
            public void Show()
            {
                var parent=Ancestor(face.transform,"cf_N_head");
                if(!parent)throw new InvalidOperationException("no cf_N_head");
                foreach(var r in parent.GetComponentsInChildren<Renderer>(true))Hide(r);
                foreach(var r in joint.GetComponentsInChildren<Renderer>(true)){
                    string n=r.name.ToLowerInvariant();
                    if(n.StartsWith("cf_o_eye")||n.StartsWith("cf_o_namida")||n.StartsWith("cf_o_mayu")
                       ||n.StartsWith("cf_o_matu")||n=="cf_o_ha"||n=="cf_o_sita"||n=="cf_o_head")Hide(r);
                    if(!cfg.Hair && (n.StartsWith("cf_o_hair")||n.StartsWith("o_hair")))Hide(r);
                }
                if(human.hairs!=null && human.hairs.objHairs!=null){
                    foreach(var go in human.hairs.objHairs){
                        if(!go||!go.transform.IsChildOf(joint))continue;
                        if(!cfg.Hair){foreach(var r in go.GetComponentsInChildren<Renderer>(true))Hide(r);}
                        else if(cfg.HairScale!=1f||cfg.HairY!=0f||cfg.HairZ!=0f){
                            var hs=new HairState();hairs.Add(hs);hs.Apply(go.transform,joint,cfg);
                        }
                    }
                }
                if(bodyTex){
                    previous=new MaterialPropertyBlock();body.GetPropertyBlock(previous);
                    var next=new MaterialPropertyBlock();body.GetPropertyBlock(next);
                    next.SetTexture("_MainTex",bodyTex);
                    body.SetPropertyBlock(next);
                }
                foreach(var part in parts)part.go.SetActive(true);
                ShowMotion();
                var names=new List<string>();
                foreach(var r in hidden.Keys)if(r)names.Add(r.name);
                Log("parts="+parts.Count+" hair="+cfg.Hair+" hidden="+String.Join(",",names.ToArray()));
            }
            public bool Attached()
            {
                return joint&&face&&face.gameObject.activeInHierarchy&&body&&body.gameObject.activeInHierarchy
                    &&body.sharedMesh==origBody&&human&&human.gameObject.activeInHierarchy;
            }
            Matrix4x4 ToHead()
            {
                // In 5.5 BakeMesh already applies the renderer axis lengths.
                var a=body.localToWorldMatrix;
                for(int i=0;i<3;i++){
                    float len=new Vector3(a[0,i],a[1,i],a[2,i]).magnitude;
                    if(len<1e-7f)throw new InvalidOperationException("collapsed body transform");
                    for(int j=0;j<3;j++)a[j,i]/=len;
                }
                return joint.worldToLocalMatrix*a;
            }
            public void Follow()
            {
                if(Time.frameCount==lastFrame)return;
                lastFrame=Time.frameCount;
                foreach(var r in hidden.Keys)if(r&&r.enabled)r.enabled=false;
                body.BakeMesh(baked);
                baked.GetVertices(bodyPos);baked.GetNormals(bodyNormals);
                var x=ToHead();var normalX=x.inverse.transpose;
                bool first=initial==null;
                if(first)initial=new Vector3[bodyPos.Count];
                for(int i=0;i<bodyPos.Count;i++){
                    bodyPos[i]=x.MultiplyPoint3x4(bodyPos[i]);
                    if(first)initial[i]=bodyPos[i];
                }
                float maxDist=0;
                bool changed=Drive(first);
                foreach(var p in parts){
                    bool moved=first||changed;
                    foreach(int i in p.dyn){
                        int id=p.ids[i],j=data.body[id];
                        float w=data.weight[id];
                        Vector3 v=bodyPos[j],n=normalX.MultiplyVector(bodyNormals[j]).normalized;
                        Vector3 pos;
                        if(w>=1f){
                            pos=v;
                            if(first)maxDist=Mathf.Max(maxDist,(v-data.pos[id]).magnitude);
                        }else{
                            pos=data.pos[id]+(v-initial[j])*w;
                            n=Vector3.Lerp(data.normal[id],n,w*w).normalized;
                        }
                        if((pos-p.vertices[i]).sqrMagnitude>1e-15f || (n-p.normals[i]).sqrMagnitude>1e-10f)moved=true;
                        p.vertices[i]=pos;p.normals[i]=n;
                    }
                    if(moved){p.mesh.vertices=p.vertices;p.mesh.normals=p.normals;}
                }
                if(first){
                    Log("max initial anchor shift="+maxDist.ToString("R",Ci));
                    if(!(maxDist<.002f))throw new IOException("seam/body mismatch: refused");
                }
            }
            public void Restore()
            {
                ReleaseMotion();
                if(previous!=null && body)body.SetPropertyBlock(previous.isEmpty?null:previous);
                previous=null;
                foreach(var item in hidden)if(item.Key)item.Key.enabled=item.Value;
                hidden.Clear();
                foreach(var item in hairs)item.Reset();hairs.Clear();
                foreach(var part in parts)part.Destroy();parts.Clear();
                foreach(var a in own)if(a)UObj.Destroy(a);
                own.Clear();
            }
        }
    }
}
