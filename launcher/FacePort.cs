// Build with launcher/build.ps1. Native Windows GUI subsystem, no console.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("FacePort")]
[assembly: AssemblyDescription("FacePort 头模移植工作台")]
[assembly: AssemblyProduct("FacePort")]
[assembly: AssemblyVersion("2.7.0.0")]
[assembly: AssemblyFileVersion("2.7.0.0")]

internal static class FacePort {
    const string Title = "FacePort M2.7";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly StringBuilder LastErrors = new StringBuilder();
    static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
    static readonly Stopwatch Clock = new Stopwatch();
    static readonly Process Worker = new Process();
    static EventWaitHandle reopen;
    static NotifyIcon tray;
    static ToolStripMenuItem open, close;
    static bool testing, closing, opened, warned;
    static volatile bool testStop;
    static volatile int port, workerPid;
    static int code = 1;

    [DllImport("kernel32.dll")]
    static extern IntPtr GetConsoleWindow();

    static void Alert(string text) {
        if (testing) {
            byte[] message=Utf8.GetBytes(text+"\n");
            Console.OpenStandardError().Write(message,0,message.Length);
        }
        else MessageBox.Show(text, Title, MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }

    static string FileAt(string relative) {
        string full = Path.GetFullPath(Path.Combine(Root, relative));
        if (!File.Exists(full)) throw new FileNotFoundException(
            "缺少工作台文件，请检查工程目录是否完整。\n\n" + full);
        return full;
    }

    static void Launch() {
        FileAt("workbench.py");
        FileAt("index.html");
        FileAt("launcher\\runtime.py");
        string python = Bootstrap.Ensure(Root,testing);
        Worker.StartInfo = new ProcessStartInfo {
            FileName = python,
            Arguments = "-B -I -X utf8 -u launcher\\runtime.py" + (testing ? " --probe" : ""),
            WorkingDirectory = Root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Utf8, StandardErrorEncoding = Utf8
        };
        Worker.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) {
            if (e.Data == null) return;
            int n;
            if (e.Data.StartsWith("READY ", StringComparison.Ordinal)
                && Int32.TryParse(e.Data.Substring(6), out n) && n > 0 && n < 65536)
                port = n;
            if (testing && e.Data.StartsWith("WORKER ", StringComparison.Ordinal)
                && Int32.TryParse(e.Data.Substring(7), out n)) workerPid = n;
        };
        Worker.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) {
            if (e.Data == null) return;
            lock (LastErrors) {
                LastErrors.AppendLine(e.Data);
                if (LastErrors.Length > 1100) LastErrors.Remove(0, LastErrors.Length - 1100);
            }
        };
        foreach (string name in new string[] { "PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "PYTHONOPTIMIZE" })
            Worker.StartInfo.EnvironmentVariables.Remove(name);
        Worker.StartInfo.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        Worker.Start();
        Worker.BeginOutputReadLine();
        Worker.BeginErrorReadLine();
        Clock.Start();
    }

    static void Browse() {
        if (closing || port == 0) return;
        string url = "http://127.0.0.1:" + port + "/";
        if (testing) {
            Console.WriteLine("OPEN " + url + " " + workerPid);
            return;
        }
        try {
            using (Process p = Process.Start(new ProcessStartInfo(url) { UseShellExecute = true })) {}
        } catch (Exception) {
            Alert("未能打开默认浏览器。请在浏览器中输入以下本机地址。\n\n" + url);
        }
    }

    static void Stop() {
        if (closing) return;
        closing = true;
        open.Enabled = close.Enabled = false;
        tray.Text = "FacePort 正在等待任务结束";
        Worker.StandardInput.Close();
    }

    static void SetupTray(Icon icon, ContextMenuStrip menu) {
        open = new ToolStripMenuItem("打开工作台");
        open.Enabled = false;
        open.Click += delegate { Browse(); };
        close = new ToolStripMenuItem("退出 FacePort");
        close.Click += delegate {
            if (MessageBox.Show("退出后未保存的编辑会丢失。正在执行的任务会先完成。\n\n确定退出工作台吗？",
                Title, MessageBoxButtons.OKCancel, MessageBoxIcon.Question,
                MessageBoxDefaultButton.Button2) == DialogResult.OK) Stop();
        };
        menu.Items.Add(open);
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(close);
        tray.Icon = icon;
        tray.ContextMenuStrip = menu;
        tray.Text = "FacePort 正在启动";
        tray.DoubleClick += delegate { Browse(); };
        tray.Visible = !testing;
    }

    static void Pump(object sender, EventArgs e) {
        if (Worker.HasExited) {
            ((System.Windows.Forms.Timer)sender).Stop();
            Worker.WaitForExit();
            code = closing && Worker.ExitCode == 0 ? 0 : 1;
            if (code != 0) Alert("工作台服务已意外停止。请检查工作台文件和运行环境。\n\n" + LastErrors);
            Application.ExitThread();
            return;
        }
        if (testing && testStop) Stop();
        bool requested = reopen.WaitOne(0);
        if (closing) return;
        if (port != 0) {
            if (!opened || requested) {
                opened = open.Enabled = true;
                tray.Text = Title + " · 双击打开，右键退出";
                Browse();
            }
        } else if (!warned && Clock.Elapsed.TotalSeconds > 90) {
            warned = true;
            Alert("服务仍在启动。可在通知区右键点击 FacePort 查看状态或退出。");
        }
    }

    static int Run() {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (Icon icon = new Icon(FileAt("faceport.ico"), SystemInformation.SmallIconSize))
        using (ContextMenuStrip menu = new ContextMenuStrip())
        using (NotifyIcon notify = new NotifyIcon())
        using (var timer = new System.Windows.Forms.Timer()) {
            tray = notify;
            SetupTray(icon, menu);
            Launch();
            if (testing) {
                if (GetConsoleWindow() != IntPtr.Zero) throw new Exception("Unexpected console");
                ThreadPool.QueueUserWorkItem(delegate { Console.ReadLine(); testStop = true; });
            }
            timer.Interval = 120;
            timer.Tick += Pump;
            timer.Start();
            try { Application.Run(); }
            finally { tray.Visible = false; }
        }
        return code;
    }

    [STAThread]
    static int Main(string[] args) {
        testing = args.Length == 1 && args[0] == "--probe";
        try {
            if (!Environment.Is64BitProcess) throw new Exception("仅支持 Windows x64。");
            if (args.Length == 1 && args[0] == "--browse-game") {
                Application.EnableVisualStyles();
                using (var owner = new Form { TopMost=true, ShowInTaskbar=false, Opacity=0 })
                using (var picker = new FolderBrowserDialog { Description="请选择游戏根目录", ShowNewFolderButton=false }) {
                    owner.Show();
                    if (picker.ShowDialog(owner)==DialogResult.OK) {
                        byte[] path=Utf8.GetBytes(picker.SelectedPath);
                        Console.OpenStandardOutput().Write(path,0,path.Length);
                    }
                }
                return 0;
            }
            if (args.Length == 3 && args[0] == "--verify-update") {
                testing=true;
                return Update.Check(Root,args[1],args[2]);
            }
            string suffix;
            using (var sha = SHA256.Create())
                suffix = BitConverter.ToString(sha.ComputeHash(Utf8.GetBytes(Root.ToUpperInvariant())));
            string id = @"Local\FacePort." + suffix + (testing ? ".Test" : "");
            bool first;
            using (reopen = new EventWaitHandle(false, EventResetMode.AutoReset, id + ".Open"))
            using (var instance = new Mutex(true, id + ".Instance", out first)) {
                if (!first) { reopen.Set(); return 0; }
                try {
                    if (!Update.InstallPending(Root,testing)) return Run();
                }
                finally { instance.ReleaseMutex(); }
            }
            if (testing) Console.WriteLine("UPDATED");
            else Process.Start(new ProcessStartInfo(FileAt("FacePort.exe")) { WorkingDirectory=Root, UseShellExecute=false });
            return 0;
        } catch (OperationCanceledException) { return 0; } catch (Exception ex) {
            Alert("FacePort 无法启动。\n\n" + ex.Message);
            return 1;
        } finally { Worker.Dispose(); }
    }
}
