// Windows x64 private CPython installer. Build without NuGet, pip or elevation.
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal static class Bootstrap {
    const string LockHash = "a97983987e736539fe07e0f4bb89cf9db3f64d72f5d7729577c819ed042c9bc5";
    const string ProbeHash = "2077e00764fbc7b467a34648ce7f17d7ca075e46be5c72a16f07042d7165a958";
    const string TreeHash = "44be954aa74be3cfff155879ab748df777c29d39625b50c2772c3d8dc3ed64d6";
    static readonly Encoding Utf8 = new UTF8Encoding(false);

    static void Need(bool good, string msg) {
        if (!good) throw new InvalidDataException(msg);
    }
    static string Hash(string file) {
        using (var h = new SHA256Cng())
        using (var s = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, FileOptions.SequentialScan))
            return BitConverter.ToString(h.ComputeHash(s)).Replace("-", "").ToLowerInvariant();
    }
    static void Plain(string path) {
        if (Directory.Exists(path) || File.Exists(path))
            Need((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, "安装路径不能是链接。\n" + path);
    }
    static void Trusted(string file, string expected) {
        Plain(file);
        Need(File.Exists(file) && Hash(file) == expected, "文件缺失或校验不符，请重新解压完整工作台。\n" + file);
    }
    sealed class Package {
        internal Uri Url;
        internal string Name, Sha, FileName;
        internal long Size;
        internal Package(string line) {
            string[] p = line.Split('|');
            Sha = p[0]; Size = Int64.Parse(p[1]); Url = new Uri(p[2]);
            Name = p[3] + " " + p[4];
            FileName = Path.GetFileName(Url.AbsolutePath);
            Need(Url.Scheme == "https" && Url.IsDefaultPort && String.IsNullOrEmpty(Url.UserInfo)
                 && (Url.Host == "www.python.org" || Url.Host == "files.pythonhosted.org")
                 && Size > 0 && FileName.Length > 0, "安装来源错误。");
        }
        internal bool Valid(string f) {
            Plain(f);
            return File.Exists(f) && new FileInfo(f).Length == Size && Hash(f) == Sha;
        }
    }

    sealed class Job {
        readonly string root, runtime, cache, target, probe, packages;
        readonly bool testing;
        internal volatile bool Cancel;
        internal volatile HttpWebRequest Request;
        internal BackgroundWorker Worker;
        internal string Result;
        internal Job(string path, bool test) {
            root = Path.GetFullPath(path); testing = test;
            runtime = Path.Combine(root, "runtime");
            cache = Path.Combine(runtime, ".downloads");
            target = Path.Combine(runtime, "py312");
            probe = Path.Combine(root, @"setup\probe.py");
            packages = Path.Combine(root, @"setup\win64.lock");
        }
        void StopIfRequested() {
            if (Cancel) throw new OperationCanceledException("已停止准备环境。重新打开可继续使用已校验的下载。");
        }
        void Status(int percent, string text) {
            StopIfRequested();
            if (Worker != null) Worker.ReportProgress(Math.Min(100, percent), text);
        }
        void Log(string text) {
            try {
                string file = Path.Combine(runtime, "bootstrap.log");
                Plain(file);
                File.AppendAllText(file, DateTime.Now.ToString("s") + " " + text + "\r\n", Utf8);
            } catch (Exception) {}
            if (testing) Console.Error.WriteLine(text);
        }
        void Python(string exe, string mode) {
            StopIfRequested();
            var output = new StringBuilder();
            DataReceivedEventHandler read = delegate(object sender, DataReceivedEventArgs e) {
                if (e.Data != null) lock (output) output.AppendLine(e.Data);
            };
            using (var p = new Process()) {
                p.StartInfo = new ProcessStartInfo {
                    FileName = exe, Arguments = "-B -I -X utf8 -u \"" + probe + "\" " + mode,
                    WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
                    RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
                    StandardOutputEncoding = Utf8, StandardErrorEncoding = Utf8
                };
                foreach (string key in new[]{"PYTHONHOME","PYTHONPATH","PYTHONOPTIMIZE","PYTHONUSERBASE"})
                    p.StartInfo.EnvironmentVariables.Remove(key);
                p.StartInfo.EnvironmentVariables["PYTHONNOUSERSITE"]="1";
                p.OutputDataReceived += read; p.ErrorDataReceived += read;
                p.Start(); p.StandardInput.Close(); p.BeginOutputReadLine(); p.BeginErrorReadLine();
                var sw = Stopwatch.StartNew();
                while (!p.WaitForExit(200)) {
                    if (Cancel || sw.Elapsed.TotalMinutes > 4) {
                        try { p.Kill(); p.WaitForExit(); } catch (InvalidOperationException) {}
                        StopIfRequested();
                        throw new TimeoutException("运行环境检查超时。");
                    }
                }
                p.WaitForExit();
                string msg = output.ToString();
                if (p.ExitCode != 0 || !msg.Contains("FP25_OK"))
                    throw new InvalidDataException("Python 运行检查失败。\n" + msg.Substring(Math.Max(0, msg.Length-900)));
            }
        }
        internal bool Local() {
            Need(Environment.Is64BitOperatingSystem, "请选择 64 位 Windows 电脑。");
            Plain(runtime); Plain(Path.Combine(root,"setup"));
            Trusted(probe, ProbeHash); Trusted(packages, LockHash);
            string venv = Path.Combine(runtime, ".venv");
            string py = Path.Combine(venv, @"Scripts\pythonw.exe");
            if (!File.Exists(py) || !File.Exists(Path.Combine(venv,"pyvenv.cfg"))) return false;
            try {
                Plain(venv); Plain(Path.GetDirectoryName(py)); Plain(py);
                Python(py,"--verify"); Result=py; return true;
            } catch (Exception e) {
                Log("Existing local environment failed. " + e.Message); return false;
            }
        }
        void Download(Package pkg, string path, long done, long total) {
            string tmp = Path.Combine(cache,Guid.NewGuid().ToString("N")+".part");
            Plain(tmp);
            var req = (HttpWebRequest)WebRequest.Create(pkg.Url);
            req.AllowAutoRedirect = false;
            req.Timeout = 30000; req.ReadWriteTimeout = 35000;
            req.UserAgent = "FacePort/2.7 (Windows; CPython bootstrap)";
            Uri proxy;
            if (Uri.TryCreate(Environment.GetEnvironmentVariable("HTTPS_PROXY"), UriKind.Absolute, out proxy)
                && proxy.Scheme == "http" && String.IsNullOrEmpty(proxy.UserInfo)) req.Proxy = new WebProxy(proxy);
            Request = req;
            try {
                using (var response = (HttpWebResponse)req.GetResponse()) {
                    Need(response.StatusCode == HttpStatusCode.OK && (response.ContentLength == -1 || response.ContentLength == pkg.Size),
                         "下载文件长度不符 " + pkg.Name);
                    using (var input = response.GetResponseStream())
                    using (var f = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                        long loaded = 0;
                        var buf = new byte[131072];
                        var sw = Stopwatch.StartNew();
                        for (;;) {
                            StopIfRequested();
                            int n = input.Read(buf, 0, buf.Length);
                            if (n == 0) break;
                            loaded += n;
                            Need(loaded <= pkg.Size, "下载文件过大 " + pkg.Name);
                            f.Write(buf, 0, n);
                            if (sw.ElapsedMilliseconds >= 140 || loaded == pkg.Size) {
                                Status((int)(75*(done+loaded)/total), String.Format("下载 {0}    {1:F1} / {2:F1} MB", pkg.Name, (done+loaded)/1e6, total/1e6));
                                sw.Restart();
                            }
                        }
                    }
                }
                Need(pkg.Valid(tmp), "下载校验不符 " + pkg.Name);
                if (File.Exists(path)) {
                    Plain(path);
                    File.Replace(tmp,path,null);
                } else File.Move(tmp,path);
            } finally {
                Request = null;
                if (File.Exists(tmp)) File.Delete(tmp);
            }
        }
        void Obtain(Package pkg, long done, long total) {
            string file = Path.Combine(cache,pkg.FileName);
            Status((int)(75*done/total),"校验 " + pkg.Name);
            if (pkg.Valid(file)) return;
            for (int i=1; i<=3; i++) {
                StopIfRequested();
                Status((int)(75*done/total), (i>1 ? "重试 " + i + "/3    " : "下载 ") + pkg.Name);
                try {
                    Download(pkg,file,done,total);
                    Log("Verified " + pkg.FileName); return;
                } catch (Exception e) {
                    StopIfRequested();
                    Log("Attempt " + i + " " + pkg.Name + " " + e.Message);
                    if (i==3) throw new IOException("无法获取 " + pkg.Name + "。请检查网络或代理。\n" +
                        "修复后可重试。已校验文件会继续使用。\n" + pkg.Url.Host + "\n" + e.Message, e);
                    Thread.Sleep(i*650);
                }
            }
        }
        void Unpack(Package pkg, string stage) {
            string top = stage + Path.DirectorySeparatorChar;
            string file = Path.Combine(cache,pkg.FileName);
            using (var fd = new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.Read)) {
                Need(pkg.Valid(file), "Python 安装文件已变化。");
                using (var z = new ZipArchive(fd,ZipArchiveMode.Read)) {
                    foreach (var e in z.Entries) {
                        StopIfRequested();
                        string path = Path.GetFullPath(Path.Combine(stage, e.FullName));
                        Need(!Path.IsPathRooted(e.FullName) && e.FullName.IndexOf(':') == -1 &&
                             path.StartsWith(top,StringComparison.OrdinalIgnoreCase), "安装文件路径无效。");
                        if (e.Name.Length == 0) continue;
                        Directory.CreateDirectory(Path.GetDirectoryName(path));
                        e.ExtractToFile(path,false);
                    }
                }
            }
        }
        bool CheckTree(string folder, bool initial) {
            string record = Path.Combine(folder, "faceport.manifest");
            if (!File.Exists(record)) return false;
            Plain(record);
            string digest=Hash(record);
            if (digest != TreeHash) {
                if (initial) Log("Tree SHA256 " + digest);
                return false;
            }
            int count=0;
            using (var h = new SHA256Cng()) {
                foreach (string line in File.ReadLines(record,Utf8)) {
                    StopIfRequested();
                    string file=Path.Combine(folder,line.Substring(65));
                    if (!File.Exists(file)) return false;
                    Plain(file);
                    using (var s=File.OpenRead(file)) {
                        string got=BitConverter.ToString(h.ComputeHash(s)).Replace("-","").ToLowerInvariant();
                        if (got != line.Substring(0,64)) return false;
                    }
                    count++;
                }
            }
            return count>0;
        }
        void CleanCache(IEnumerable<Package> files) {
            // Never recursively clean a user-writable folder. Only remove
            // known, verified downloads once the new environment is ready.
            foreach(var pkg in files) {
                try {
                    Plain(cache);
                    string file=Path.Combine(cache,pkg.FileName);
                    if (pkg.Valid(file)) File.Delete(file);
                } catch(Exception e) { Log("Kept " + pkg.FileName + " " + e.Message); }
            }
            try { Plain(cache); Directory.Delete(cache,false); }
            catch(IOException) {} catch(UnauthorizedAccessException) {}
        }
        internal bool Ready() {
            Plain(target);
            if (!CheckTree(target,false)) return false;
            Result=Path.Combine(target,"pythonw.exe");
            return true;
        }
        internal void Execute() {
            Status(0,"正在核对运行环境");
            Plain(runtime); Plain(cache); Plain(target);
            Directory.CreateDirectory(runtime);
            string py=Path.Combine(target,"pythonw.exe");
            if (Directory.Exists(target) && !File.Exists(Path.Combine(target,"faceport.manifest")))
                throw new IOException("现有 py312 目录来源不明，请先将其移出后重试。\n"+target);
            Directory.CreateDirectory(cache);
            var files=new List<Package>();
            long total=0,done=0;
            foreach(string line in File.ReadAllLines(packages,Utf8)) {
                var pkg=new Package(line); files.Add(pkg); total+=pkg.Size;
            }
            ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
            foreach(var file in files) { Obtain(file,done,total); done+=file.Size; }
            string stage=Path.Combine(runtime,".py312-"+Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(stage);
            try {
                Status(76,"正在解压 Python 3.12");
                Unpack(files[0],stage);
                string exe=Path.Combine(stage,"pythonw.exe");
                Status(80,"正在安装已校验的组件");
                Python(exe,"--unpack");
                Status(92,"正在核对安装文件");
                Need(CheckTree(stage,true),"安装文件不完整，请重新准备。");
                Status(97,"正在验证数值库、图像库与导出子进程");
                Python(exe,"--verify");
                StopIfRequested();
                string old=null;
                if (Directory.Exists(target)) {
                    Plain(target);
                    old=Path.Combine(runtime,".py312-backup-"+Guid.NewGuid().ToString("N"));
                    Directory.Move(target,old);
                }
                try { Directory.Move(stage,target); }
                catch { if (old!=null && !Directory.Exists(target)) Directory.Move(old,target); throw; }
                Result=py;
                Log("Private runtime OK");
                CleanCache(files);
            } finally {
                if (Directory.Exists(stage) && Path.GetDirectoryName(stage)==runtime) {
                    Plain(stage);
                    try { Directory.Delete(stage,true); } catch(IOException) {}
                }
            }
        }
        internal string Start() {
            if (testing) { Execute(); return Result; }
            using (var form = new Form())
            using (var worker = new BackgroundWorker()) {
                form.Text="FacePort  ·  运行环境";
                form.FormBorderStyle=FormBorderStyle.FixedDialog;
                form.StartPosition=FormStartPosition.CenterScreen;
                form.MinimizeBox=true; form.MaximizeBox=false;
                form.Font=new Font("Microsoft YaHei UI", 9F);
                form.ClientSize=new Size(480,178);
                string icon=Path.Combine(root,"faceport.ico");
                if (File.Exists(icon)) form.Icon=new Icon(icon);
                var title=new Label { Text="正在准备 FacePort",Left=20,Top=16,Width=440,Height=25 };
                var current=new Label { Text="正在核对运行环境",Left=20,Top=47,Width=440,Height=24 };
                var bar=new ProgressBar { Left=20,Top=77,Width=440,Height=12 };
                var info=new Label { Text="初次使用约下载 116 MB。文件仅保存在工作台目录。",Left=20,Top=103,Width=445,Height=24 };
                var cancel=new Button { Text="取消",Left=372,Top=133,Width=88,Height=30 };
                form.Controls.AddRange(new Control[]{title,current,bar,info,cancel});
                Exception error=null; bool finished=false;
                Action stop=delegate {
                    if (Cancel) return;
                    Cancel=true; cancel.Enabled=false; current.Text="正在停止…";
                    HttpWebRequest r=Request; if (r!=null) r.Abort();
                };
                cancel.Click+=delegate { stop(); };
                form.FormClosing+=delegate(object s,FormClosingEventArgs e) { if(!finished){ e.Cancel=true; stop(); } };
                worker.WorkerReportsProgress=true; Worker=worker;
                worker.DoWork+=delegate { Execute(); };
                worker.ProgressChanged+=delegate(object s,ProgressChangedEventArgs e) {
                    if (!Cancel) { current.Text=(string)e.UserState; bar.Value=e.ProgressPercentage; }
                };
                worker.RunWorkerCompleted+=delegate(object s,RunWorkerCompletedEventArgs e) {
                    error=e.Error; finished=true; form.Close();
                };
                form.Shown+=delegate { worker.RunWorkerAsync(); };
                form.ShowDialog();
                if (error!=null) throw error;
                return Result;
            }
        }
    }

    internal static string Ensure(string root,bool testing) {
        while (true) {
            try {
                var job=new Job(root,testing);
                if(job.Local() || job.Ready()) return job.Result;
                if(testing && Environment.GetEnvironmentVariable("FACEPORT_PROBE_OFFLINE")=="1")
                    throw new InvalidOperationException("本轮离线启动测试没有已验证的本地运行环境，已停止。");
                return job.Start();
            } catch(OperationCanceledException) { throw; }
            catch(Exception ex) {
                if(testing || MessageBox.Show(ex.Message+"\n\n现在重试吗？","FacePort  ·  运行环境",
                    MessageBoxButtons.RetryCancel,MessageBoxIcon.Warning)!=DialogResult.Retry) throw;
            }
        }
    }
}
