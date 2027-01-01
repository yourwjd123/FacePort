# 从源码构建 FacePort M4.0

目标为 Windows x64。只需运行工作台的用户可以直接解压[正式轻量包](https://github.com/yourwjd123/FacePort/releases/download/v4.0.0/FacePort-4.0.0-win-x64.zip)，双击 FacePort.exe。

## 环境和输入

1. 使用本仓库的 M4.0 源码或[单独发布的源码 ZIP](https://github.com/yourwjd123/FacePort/releases/download/v4.0.0/FacePort-4.0.0-source.zip)。建议放在新的本地可写目录，保留仓库原有文件名、字节和换行。部分模板及引导文件通过 SHA-256 检查。
2. 准备 Windows x64、PowerShell 7、64 位 Python 3.12（带 py 启动器和 pip），以及 Windows .NET Framework 4.x 的 64 位 C# 编译器。构建脚本使用 `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`。
3. 另下载原始 [FacePort-4.0.0-win-x64.zip](https://github.com/yourwjd123/FacePort/releases/download/v4.0.0/FacePort-4.0.0-win-x64.zip)，保留压缩状态，放在源码目录之外。它提供源码包排除的十一项运行资源及两个 PlayHome 运行插件。SHA-256 应为 `ed847039001a59c11ee2b4b3cd7122726878d689bccbe735d6387eb1ab6b9c03`。构建脚本会校验整个压缩包及每项资源，在临时目录执行已核验的官方 FacePort.exe --prepare-playhome，释放两个内嵌插件并逐项核对摘要，复制到源码的 ph_runtime 目录供启动器嵌入。此步骤无需启动游戏或写入游戏目录。

本版从轻量包提取的资源新增 `assets/bind40.npz` 和 `assets/expr40.npz`，分别用于 HS2 脸型骨骼标定和表情迁移。请使用同版本的原始轻量包。旧版轻量包缺少这两项资源。

## 编译和打包

在源码根目录用 PowerShell 7 执行下列命令。最后一行示例假设原始 ZIP 位于当前用户的 Downloads 目录。

```powershell
py -3.12 -m venv runtime\.venv
& .\runtime\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r .\release\requirements-build.txt
.\release\build.ps1 -Archive "$HOME\Downloads\FacePort-4.0.0-win-x64.zip"
```

- 输出位于 `release\win-x64\FacePort-4.0.0-win-x64.zip`。请将产物解压到另一个空目录后运行。构建环境仅安装绘制图标所需的 Pillow。首次运行会按 [setup/win64.lock](setup/win64.lock) 下载并校验完整的私有运行环境。
- 构建成功会生成 `setup/files.sha256` 和 `H40/pack.json`。脚本检查校准数据、模板、引导文件、平台、版本及包内清单。请保留 Python 断言。打包时不要将整份开发目录一起压缩。
- M4.0 启用独立的更新验签公钥，查询仓库的正式发行列表。旧版使用的 latest 通道保留 M3.1。旧版用户首次安装 M4.0 时请手动下载上述轻量包，解压到新目录，保留原工作台和个人数据备份。公开脚本生成无官方更新签名的本地构建。编译时间等因素会改变 EXE 及 ZIP 摘要。源码中只包含更新验签公钥，无法代替正式签名。修改版如需单独维护，请区分版本、来源和更新渠道。重新分发请同时遵守 [许可和第三方说明](NOTICE.md)，随附的 LICENSE.md 和 NOTICE.md 会放在本地 ZIP 旁边。
- 使用工作台时再指定兼容的本机游戏目录并核验资源。构建本身无需游戏目录、用户模型或人物卡。

## 代码导览

| 位置 | 用途 |
|---|---|
| `index.html`、`app.js`、`live28.js`、`renderer.js`、`manage.*` | 工作台、三维预览和作品管理 |
| `workbench.py`、`engine.py`、`editor.py` | 本地服务、导入、预览校验和导出 |
| `compat28.py`、`profiles28.py` | 原生资源兼容核验和版本摘要 |
| `recut28.py`、`density28.py`、`depth28.py` | 截面复核、发束容量与五官遮挡 |
| `pose27.py`、`binocular27.py`、`d5.py`、`drivers/generic/` | 姿态、眼球、表情与视线 |
| `mapping40.py`、`binding40.py`、`expression40.py` | HS2 三维面部对应、四骨蒙皮、初始姿态补偿与动态表情迁移 |
| `hair*.py`、`strand.py`、`fringe.py`、`neck*.py` | 发束分区、动态权重、颈部衔接 |
| `templates/`、`runtime/src/` | 人物卡、Zipmod 生成和校验 |
| `launcher/`、`setup/`、`release/` | 启动器、依赖安装与打包 |
| `tone29.py`、`checks29.py` | HS2 颈部肤色映射、采样和诊断 |
| `ph31_*.py`、`ph_library.py`、`phconfig31.py` | PlayHome 的预览、移植、游戏核验和作品管理 |
| `ph_runtime/`、`launcher/Plugins31.cs` | PlayHome 运行插件源码和启动器组件释放 |

## 单独开发 PlayHome 插件

可选用 `./ph_runtime/build.ps1 -Game "你的 PlayHome 根目录"` 从本机兼容的游戏托管程序集编译两个插件。输出位于独立的 `ph_runtime/build-*` 目录，脚本不会安装插件。重新编译会产生不同摘要。维护分支时须同步更新 `phconfig31.PLUGINS`、插件提取校验和打包输入，使用独立版本并与正式更新渠道分开。请勿把游戏程序集放入仓库。
