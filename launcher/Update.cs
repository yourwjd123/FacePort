// Invoked only for a user-confirmed download. Re-check the original bytes on restart.
using System;
using System.IO;
using System.IO.Compression;
using System.Collections.Generic;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

internal static class Update {
    const string Manifest="setup/files.sha256";
    const string Exe="FacePort.exe";
    const int Max=48*1024*1024;
    static readonly UTF8Encoding Utf8=new UTF8Encoding(false,true);
    static void Need(bool ok) { if (!ok) throw new InvalidDataException("更新包签名、版本或内容校验失败。"); }
    static void Plain(string path) {
        if (File.Exists(path) || Directory.Exists(path))
            Need((File.GetAttributes(path)&FileAttributes.ReparsePoint)==0);
    }
    static string At(string root,string name) {
        Plain(root);
        foreach (string p in name.Split('/')) {
            Need(Regex.IsMatch(p,@"\A[A-Za-z0-9_-][A-Za-z0-9_.-]*\z") && !p.EndsWith("."));
            Need(!Regex.IsMatch(p,@"\A(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|\z)",RegexOptions.IgnoreCase));
            root=Path.Combine(root,p);
            Plain(root);
        }
        return root;
    }
    static bool Managed(string s) {
        return Regex.IsMatch(s,@"\A(?:FacePort\.exe|faceport\.ico|README\.txt|[\w-]+\.(?:py|css|html|js)|launcher/runtime\.py|setup/(?:probe\.py|version\.txt|win64\.lock|files\.sha256)|runtime/src/(?:package|verify)\.py|assets/[\w-]+\.(?:npz|png|npy)|(?:drivers/generic|templates)/[\w-]+\.py)\z");
    }
    static byte[] Read(string file,long max) {
        Need(new FileInfo(file).Length<=max);
        byte[] data=File.ReadAllBytes(file);
        Need(data.Length<=max);
        return data;
    }
    static string Hash(byte[] data) {
        using(var hash=SHA256.Create()) return BitConverter.ToString(hash.ComputeHash(data)).Replace("-","").ToLowerInvariant();
    }
    static Dictionary<string,string> Index(byte[] bytes) {
        var result=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
        foreach(string s in Utf8.GetString(bytes).Split(new char[]{'\r','\n'},StringSplitOptions.RemoveEmptyEntries)) {
            Need(s.Length>66 && s.Substring(64,2)=="  " && Managed(s.Substring(66)));
            result.Add(s.Substring(66),s.Substring(0,64));
        }
        return result;
    }
    static Dictionary<string,byte[]> Verify(string dir,string wanted) {
        Need(Regex.IsMatch(wanted,@"\A[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}\z"));
        var now=Assembly.GetExecutingAssembly().GetName().Version;
        Version ver=new Version(wanted);
        Need(ver.ToString()==wanted && ver>new Version(now.Major,now.Minor,now.Build));
        byte[] data=Read(At(dir,"package.zip"),Max),sig=Read(At(dir,"package.sig"),384);
        using(var key=new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("UpdatePublicKey")))
        using(var rsa=new RSACryptoServiceProvider(new CspParameters(24){Flags=CspProviderFlags.CreateEphemeralKey})) {
            rsa.PersistKeyInCsp=false;
            rsa.FromXmlString(key.ReadToEnd());
            Need(rsa.KeySize==3072 && rsa.VerifyData(data,CryptoConfig.MapNameToOID("SHA256"),sig));
        }
        var all=new Dictionary<string,byte[]>(StringComparer.OrdinalIgnoreCase);
        using(var input=new MemoryStream(data,false))
        using(var zip=new ZipArchive(input,ZipArchiveMode.Read)) {
            long total=0;
            Need(zip.Entries.Count<=512);
            foreach(var e in zip.Entries) {
                Need(Managed(e.FullName) && e.Length>=0 && e.Length<=Max && (total+=e.Length)<=Max*2);
                At(dir,e.FullName);
                byte[] buf=new byte[(int)e.Length];
                using(var source=e.Open()) {
                    for(int i=0;i<buf.Length;) {
                        int n=source.Read(buf,i,buf.Length-i);
                        Need(n>0); i+=n;
                    }
                    Need(source.ReadByte()==-1);
                }
                all.Add(e.FullName,buf);
            }
        }
        foreach (string name in new string[]{Exe,"setup/version.txt",Manifest,"setup/win64.lock","setup/probe.py","workbench.py","index.html","launcher/runtime.py","faceport.ico"})
            Need(all.ContainsKey(name));
        Need(Utf8.GetString(all["setup/version.txt"]).Trim()==wanted);
        var expected=Index(all[Manifest]);
        Need(expected.Count==all.Count-1);
        foreach(var pair in all) if(pair.Key!=Manifest) Need(expected[pair.Key]==Hash(pair.Value));
        return all;
    }
    internal static int Check(string root,string id,string version) {
        Need(Regex.IsMatch(id,@"\A[0-9a-f]{32}\z"));
        string dir=At(Path.Combine(root,".faceport-update"),id);
        Verify(dir,version);
        return 0;
    }
    static void Apply(string root,string dir) {
        string ver=Utf8.GetString(Read(At(dir,"version.txt"),32)).Trim();
        var files=Verify(dir,ver);
        var existing=Index(Read(At(root,Manifest),1024*1024));
        string parent=Path.GetDirectoryName(dir);
        string backup=Path.Combine(parent,"backup-"+DateTime.Now.ToString("yyyyMMdd-HHmmss")+"-"+Guid.NewGuid().ToString("N").Substring(0,8));
        Need(!Directory.Exists(backup));
        Directory.CreateDirectory(backup);
        string fresh=Path.Combine(dir,"new-"+Guid.NewGuid().ToString("N").Substring(0,8));
        Directory.CreateDirectory(fresh);
        var names=new List<string>(files.Keys);
        names.Remove(Exe); names.Add(Exe);
        foreach(string name in names) {
            string dst=At(root,name),tmp=At(fresh,name);
            if (File.Exists(dst) && name!=Manifest)
                Need(existing.ContainsKey(name) && Hash(Read(dst,Max))==existing[name]);
            Need(!Directory.Exists(dst));
            Directory.CreateDirectory(Path.GetDirectoryName(tmp));
            File.WriteAllBytes(tmp,files[name]);
        }
        // No user data directories are in the allow-list. Keep the previous managed files
        // together, and replace the running Windows image last using same-volume renames.
        var moved=new List<string>();
        var installed=new List<string>();
        string applied=Path.Combine(parent,"applied-"+ver+"-"+Guid.NewGuid().ToString("N").Substring(0,8));
        try {
            foreach(string name in names) {
                string dst=At(root,name),saved=At(backup,name),tmp=At(fresh,name);
                Directory.CreateDirectory(Path.GetDirectoryName(dst));
                if (File.Exists(dst)) {
                    Directory.CreateDirectory(Path.GetDirectoryName(saved));
                    File.Move(dst,saved);
                    moved.Add(name);
                }
                File.Move(tmp,dst);
                installed.Add(name);
            }
            Directory.Move(dir,applied);
        } catch {
            installed.Reverse(); moved.Reverse();
            foreach(string name in installed) File.Move(At(root,name),At(fresh,name));
            foreach(string name in moved) File.Move(At(backup,name),At(root,name));
            throw;
        }
        // Keep the previous app and the receipt. Reclaim only the verified download.
        try { File.Delete(At(applied,"package.zip")); }
        catch (IOException) {} catch (UnauthorizedAccessException) {}
    }
    internal static bool InstallPending(string root,bool testing) {
        string parent=Path.Combine(root,".faceport-update");
        string dir=Path.Combine(parent,"pending");
        if(!Directory.Exists(dir)) return false;
        try {
            Plain(parent); Plain(dir);
            Apply(root,dir);
            return true;
        } catch(Exception ex) {
            try {
                Plain(parent); Plain(dir);
                Directory.Move(dir,Path.Combine(parent,"failed-"+Guid.NewGuid().ToString("N").Substring(0,8)));
            } catch(IOException) {} catch(UnauthorizedAccessException) {}
            string msg="未能完成更新。请检查是否有文件被占用或修改。备份位于 .faceport-update 目录。\n\n"+ex.Message;
            if(testing) throw new Exception(msg,ex);
            MessageBox.Show(msg,"FacePort",MessageBoxButtons.OK,MessageBoxIcon.Warning);
            return false;
        }
    }
}
