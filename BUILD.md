# 从源码构建 FacePort M2.8

目标为 Windows x64。只需运行工作台的用户可以直接解压[正式轻量包](https://github.com/yourwjd123/FacePort/releases/download/v2.8.0/FacePort-2.8.0-win-x64.zip)，双击 FacePort.exe。

## 环境和输入

1. 使用本仓库的 M2.8 源码或[单独发布的源码 ZIP](https://github.com/yourwjd123/FacePort/releases/download/v2.8.0/FacePort-2.8.0-source.zip)。建议放在新的本地可写目录，保留仓库原有文件名、字节和换行。部分模板及引导文件通过 SHA-256 检查。
2. 准备 Windows x64、PowerShell 7、64 位 Python 3.12（带 py 启动器和 pip），以及 Windows .NET Framework 4.x 的 64 位 C# 编译器。构建脚本使用 `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`。
3. 另下载原始 [FacePort-2.8.0-win-x64.zip](https://github.com/yourwjd123/FacePort/releases/download/v2.8.0/FacePort-2.8.0-win-x64.zip)，保留压缩状态，放在源码目录之外。它提供源码包排除的六项运行资源。SHA-256 应为 `300e59c627dadb13cd81d1c0e4e4fb4ce2059b4c8621d6f3e465fb9105a52d29`。构建脚本会校验整个压缩包及每项资源，仅提取指定资源，不执行包内的程序。

## 编译和打包

在源码根目录用 PowerShell 7 执行下列命令。最后一行示例假设原始 ZIP 位于当前用户的 Downloads 目录。

```powershell
py -3.12 -m venv runtime\.venv
& .\runtime\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r .\release\requirements-build.txt
.\release\build.ps1 -Archive "$HOME\Downloads\FacePort-2.8.0-win-x64.zip"
```

- 输出位于 `release\win-x64\FacePort-2.8.0-win-x64.zip`。请将产物解压到另一个空目录后运行。构建环境仅安装绘制图标所需的 Pillow。首次运行会按 [setup/win64.lock](setup/win64.lock) 下载并校验完整的私有运行环境。
- 构建成功会生成 `setup/files.sha256` 和 `H28/pack.json`。脚本检查校准数据、模板、引导文件、平台、版本及包内清单。请保留 Python 断言。打包时不要将整份开发目录一起压缩。
- 公开脚本生成无官方更新签名的本地构建。编译时间等因素会改变 EXE 及 ZIP 摘要。源码中只包含更新验签公钥，无法代替正式签名。修改版如需单独维护，请区分版本、来源和更新渠道。重新分发请同时遵守 [许可和第三方说明](NOTICE.md)，随附的 LICENSE.md 和 NOTICE.md 会放在本地 ZIP 旁边。
- 使用工作台时再指定兼容的本机游戏目录并核验资源。构建本身无需游戏目录、用户模型或人物卡。

## 代码导览

| 位置 | 用途 |
|---|---|
| `index.html`、`app.js`、`live28.js`、`renderer.js`、`manage.*` | 工作台、三维预览和作品管理 |
| `workbench.py`、`engine.py`、`editor.py` | 本地服务、导入、预览校验和导出 |
| `compat28.py`、`profiles28.py` | 原生资源兼容核验和版本摘要 |
| `recut28.py`、`density28.py`、`depth28.py` | 截面复核、发束容量与五官遮挡 |
| `pose27.py`、`binocular27.py`、`d5.py`、`drivers/generic/` | 姿态、眼球、表情与视线 |
| `hair*.py`、`strand.py`、`fringe.py`、`neck*.py` | 发束分区、动态权重、颈部衔接 |
| `templates/`、`runtime/src/` | 人物卡、Zipmod 生成和校验 |
| `launcher/`、`setup/`、`release/` | 启动器、依赖安装与打包 |
