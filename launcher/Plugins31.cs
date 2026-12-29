// The two opt-in IPA plugins are native .NET resources of the signed distribution.
// Only the local workbench is prepared here. Game installation requires explicit confirmation.
using System;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
internal static class Plugins31 {
    static string Dir(string path, string name) {
        var p=Path.Combine(path,name);
        Directory.CreateDirectory(p);
        Plain(p);
        return p;
    }
    static void Plain(string p) {
        if ((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)
            throw new InvalidDataException("组件路径不允许重定向。");
    }
    static string Sha(byte[] data) {
        using (var hash=SHA256.Create()) return BitConverter.ToString(hash.ComputeHash(data)).Replace("-","").ToLowerInvariant();
    }
    public static void Prepare(string root) {
        Plain(root);
        var names=new[]{"FacePort.PH.FemaleMaker.dll","FacePort.PH.M3.dll"};
        var files=new byte[2][];
        var version="";
        for(int i=0;i<names.Length;i++) {
            using(var src=Assembly.GetExecutingAssembly().GetManifestResourceStream(names[i]))
            using(var buf=new MemoryStream()) { src.CopyTo(buf);files[i]=buf.ToArray(); }
            version+=Sha(files[i]).Substring(0,16);
        }
        var dir=Dir(Dir(Dir(root,"runtime"),"ph31"),version);
        for(int i=0;i<names.Length;i++){
            var dst=Path.Combine(dir,names[i]);
            if (!File.Exists(dst)) {
                var tmp=Path.Combine(dir,Guid.NewGuid().ToString("N")+".tmp");
                try {
                    using(var f=new FileStream(tmp,FileMode.CreateNew,FileAccess.Write)) f.Write(files[i],0,files[i].Length);
                    try { File.Move(tmp,dst); } catch(IOException) { if(!File.Exists(dst))throw; }
                } finally { if(File.Exists(tmp))File.Delete(tmp); }
            }
            Plain(dst);
            if(new FileInfo(dst).Length!=files[i].Length || Sha(File.ReadAllBytes(dst))!=Sha(files[i]))
                throw new InvalidDataException("本机 PlayHome 组件与程序不一致，请解压到新目录。");
        }
    }
}
