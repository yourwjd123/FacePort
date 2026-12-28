# FacePort

FacePort 是 Windows x64 上的 HS2 头模移植工作台。导入带贴图的 GLB，在本地预览头颈接合、核对五官和发束，再生成一张 **PNG 人物卡** 和一个配套的 **Zipmod**。

**[下载最新版](https://github.com/yourwjd123/FacePort/releases/latest)** · [M2.7 Windows x64 轻量包](https://github.com/yourwjd123/FacePort/releases/download/v2.7.0/FacePort-2.7.0-win-x64.zip) · [M2.7 完整源码包](https://github.com/yourwjd123/FacePort/releases/download/v2.7.0/FacePort-2.7.0-source.zip) · [反馈问题](https://github.com/yourwjd123/FacePort/issues)

## 源码与许可

M2.7 的工作台源码、网页界面、C# 启动器和打包工具已公开。开发者请使用上面的源码包，或克隆本仓库。构建步骤见 [BUILD.md](BUILD.md)。原 v2.7.0 标签保留首次发版时的仓库快照，GitHub 自动生成的 Source code 附件只有当时的说明文件。

FacePort 自有代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE.md)。允许非商业下载、使用、学习、测试、修改、转载和分发原版或修改版。商业用途需另获授权。转发时请附带许可全文或[许可原文链接](https://polyformproject.org/licenses/noncommercial/1.0.0)，并保留适用的必要声明。具体条款和适用范围见 [NOTICE.md](NOTICE.md)。

## 第一次使用

1. 在 Releases 的 Assets 中下载 `FacePort-版本号-win-x64.zip`。仅运行工作台无需下载源码。
2. 将整个 ZIP 解压到可写的本地短路径，例如 `D:\FacePort`。双击 `FacePort.exe`。
3. 首次启动会从 Python 官方站和 PyPI 下载约 111 MiB 的运行环境与依赖，校验后安装到工作台目录，占用约 325 MiB。无需自行安装 Python。网络中断后可以重新启动，已校验的下载会复用。
4. 工作台在默认浏览器中打开。选择本机 HS2 游戏根目录并核验资源。关闭网页后，双击通知区图标可重新打开，右键图标可退出。

## 制作人物卡

- **输入**　使用已获授权、内嵌贴图的普通 GLB。带发模型可保留源模发型，光头模型可配合游戏发型。使用 Draco 或 Meshopt 的模型请先导出为未压缩的 GLB。
- **预览**　选择静态或动态，检查裁线、颈部长度、肤色和发束。动态模式下请核对五官定位，再预览眼部与口型。不同模型的拓扑和遮挡情况会影响效果。
- **导出**　生成后在“成品”目录中找到配对的 PNG 和 Zipmod。使用时请保留两者，游戏端需要兼容的 Sideloader 环境。无需常驻 FacePort 专用插件。

工作台会校验原生游戏资源，并从本机游戏读取所需预设。资源版本不匹配时请勿覆盖游戏原件或跳过校验。轻量包内含运行所需的参考贴图与校准数据，不含完整游戏、示例头模或测试人物卡。

## 保存与更新

- 生成成功后自动回收大体积中间文件。切换头模或退出时清理闲置预览。“清理缓存”可预览可释放空间，再决定是否移除闲置记录。
- 备份时请同时保留 `方案`、`dev\models`、`成品` 和 `game.txt`。方案与缓存中的源模相互关联。
- 点击“检查更新”查询正式版。确认下载后，工作台会验证更新包签名。请先保存方案，从通知区退出，再次双击 EXE 安装更新。旧版程序文件保存在 `.faceport-update\backup-*`。
- 如需核对首次下载，请将 ZIP 的 SHA-256 与同一 Release 的 `SHA256SUMS.txt` 比较。`.zip.sig` 用于工作台更新验签。M2.7 的 EXE 尚未使用 Windows Authenticode 代码签名。

## 问题反馈

请说明工作台版本、Windows 版本、带发或光头、静态或动态、复现步骤和报错文字。公开提交前请遮盖个人路径和身份信息，无需上传完整游戏、私人模型或人物卡。
