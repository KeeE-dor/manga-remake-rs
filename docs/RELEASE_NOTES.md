# manga-remake-ui (Rust) 发布说明与迁移指南

版本阶段：v1.0.5（全局 GPU/CPU 开关 + 滚动条拖动手感与缩略图优先加载）  
更新日期：2026-12-25  
独立启动入口：Windows `manga-remake-ui.exe` / `start-rust.bat` · macOS `manga-remake-ui.app` · Linux `start.sh`

## v1.0.6（待发布 · Unreleased）

- **核心稳定与模块化重构**：
  - 拆分融合逻辑至独立 `blend.rs`，引入 `scripts/models_manifest.json` 统一模型清单管理；
  - 细化渲染阶段拆分，解耦 `batch_jobs` 与 `RuntimeHandles`；
  - 新增 VRAM 感知 CUDA 常驻机制与 OOM 自动降级保护，提升长批次推理稳定性。
- **蒙版与对齐算法升级**：
  - 修复小气泡残边、心形孔洞与突刺笔画等蒙版边界问题；
  - RoMa V2 精校准升级为 Tier-1 全局 RANSAC 单应 + Tier-2 分格仿射，并新增气泡外位移不变画稿的误识过滤。
- **彻底移除旧普通模式与废弃依赖**：
  - 彻底移除旧普通模式管线、7 个废弃模块及 `imageproc` 依赖；
  - 老配置自动向后兼容迁移：`ResNetUNet` / `ComicTextDetector` 静默迁移至 `HybridTextBubble`，`Poisson` 静默迁移至 `SoftAlpha`，旧 `enhance` 配置块静默兼容忽略；
  - 本地遗留的旧权重 `models/bubble_unet.onnx` 与 `models/mangajanai_x2.onnx` 已不再使用，可直接手动删除释放空间。
- **编辑器体验升级**：
  - 支持最高 1600% 鼠标指针中心锚定缩放（滚轮以光标为中心同步缩放）；
  - 新增「不透明度」0–100% 淡化对比滑条，支持成图/蒙版与双图左侧顶图联动淡化，切到非成图视图时自动置灰禁用。
- **macOS 脚本/模型路径与自动下载链路加固**：
  - 独立 `resolve_layout_script()` 路径解析与显式模型环境变量支持；
  - 下载链路增加失败原因展示与 `.part` 临时文件隔离，避免半成品权重污染模型目录。

## v1.0.5（2026-12-25）

- **全局「使用 GPU 加速」开关**：设置页开关升级为全平台可见的全局 GPU/CPU 控制；关闭后同时让 ONNX 引擎与 Python（Koharu / RoMa V2）推理进程强制走纯 CPU（自动注入 `CUDA_VISIBLE_DEVICES=-1` 与 `MANGA_LAYOUT_FORCE_CPU=1`），运行中切换无需重启软件。
- **拖动滚动条实时优先加载缩略图**：缩略图缓存升级为 4 线程 LIFO（后进先出）优先级队列，快速拖动滚动条时自动丢弃过期的离屏请求、优先解码当前屏幕可见页面，按住滚动条拖动或停住看图均可流畅即时显示。

## v1.0.4（2026-12-25）

- **品牌与包名全量统一为 `manga-remake-ui`**：
  - GitHub 仓库更名为 `KeeE-dor/manga-remake-ui`，模型自动下载源同步更新；
  - Windows 可执行文件 `manga-remake-ui.exe`、macOS 应用包 `manga-remake-ui.app`（`com.keee-dor.manga-remake-ui`）、Linux 可执行文件 `manga-remake-ui`、窗口标题 `manga-remake-ui v1.0.4`、压缩包文件名及用户模型目录（`manga-remake-ui/models`）全部统一。

## v1.0.3（2026-12-25）

- **修复 macOS / Linux（及 Windows venv）Python 依赖预检失败**：`scripts/koharu_layout.py` 在 `-I -S` 隔离模式下改为同时扫描 `_exe_dir`、`_exe_dir.parent`、`sys.prefix`、`sys.base_prefix` 下的 `Lib/site-packages`、`lib/python*/site-packages` 与 `dist-packages`，解决 POSIX 解释器位于 `bin/` 导致找不到 `site-packages` 的问题。
- **修复 macOS `.app` 包内写入模型导致签名破坏与升级丢失**：`model_download::writable_models_dir()` 检测到运行于 `.app/Contents/MacOS` 时自动改存至 `~/.config/manga-remake-ui/models`，保持 `.app` 签名完整且升级版本无需重下 1.6 GB 模型。
- **修复垂直滚动条横向移出无法拖动**：按住右侧垂直滚动条后在窗口任意横向位置上下移动均可顺滑滚动。
- **跨平台细节打磨**：修正 macOS `Info.plist` 中 `CFBundleIdentifier` 为 `com.keee-dor.manga-remake-ui`；非 Windows 平台设置页隐藏仅限 Windows 的「DirectML GPU 加速」开关。

## v1.0.2（2026-12-25）

- **跨平台发布（Windows x64 / macOS arm64 / Linux x64）**：新增 GitHub Actions 工作流 `.github/workflows/release.yml`，打 `v*` 标签后自动构建并上传三个平台的发布包与 `SHA256SUMS`。
- **跨平台代码适配**：
  - `ort` 依赖按平台拆分：仅 Windows 启用 `directml` 特性；非 Windows 平台不引用 DirectML 符号，默认 `use_gpu_directml = false`，推理自动走 CPU；
  - 界面字体按平台选择（Windows `Microsoft YaHei UI` / macOS `PingFang SC` / Linux `Noto Sans CJK SC`，等宽 `Consolas` / `Menlo` / `DejaVu Sans Mono`），避免非 Windows 平台缺字或回退成默认字体；
  - `scripts/koharu_layout.py` 在 `-I -S` 隔离模式下同时支持 Windows `Lib/site-packages` 与 POSIX `lib/pythonX.Y/site-packages`，macOS/Linux 的 venv 与 conda 解释器可正常通过依赖预检；
  - `build.rs` 的 Windows 版本资源改为从 `CARGO_PKG_VERSION` 动态生成，后续升版本无需手改。
- **macOS 打包形态**：生成 ad-hoc 签名的 `manga-remake-ui.app`（含 `AppIcon.icns`、`Info.plist`），内置 `scripts/` 与 `docs/`；未做 Apple 公证，首次打开需右键「打开」或移除 quarantine 属性。当前仅提供 Apple Silicon（arm64）包（最低 macOS 13.4，与 ONNX Runtime 预编译产物一致）：`ort-sys` 2.0.0-rc.15 没有 x86_64-apple-darwin 预编译 ONNX Runtime，Intel Mac 需自行提供 ORT 动态库后再构建。
- **Linux 打包形态**：`tar.gz` 内含可执行文件、`start.sh`、`scripts/`、`docs/`、`LICENSE`、`THIRD_PARTY_NOTICES.md`；需要 Vulkan 驱动与 Wayland/X11 桌面会话，且因 ONNX Runtime 预编译库依赖 glibc 2.38+ 符号，需 Ubuntu 24.04+ / Debian 13+ / Fedora 39+ 等较新发行版。
- 说明：非 Windows 平台暂只支持 CPU 推理（ONNX Runtime DirectML 为 Windows 专有）；Koharu/RoMa 的 Python 依赖需用户自备环境并通过 `MANGA_LAYOUT_PYTHON` 指定；模型权重仍由首次启动自动下载。

## v1.0.1（2026-12-25）

- **品牌与版本统一**：
  - 窗口标题更新为 `manga-remake-ui v1.0.1`（随 `CARGO_PKG_VERSION` 自动同步）；
  - 工作区版本号从 `1.0.0` 升级至 `1.0.1`（`crates/manga-core/Cargo.toml`、`crates/manga-gui/Cargo.toml` 及 `Cargo.lock`）。
- **首次启动自动后台下载缺失模型（零新增依赖）**：
  - 新增 `crates/manga-core/src/model_download.rs`，调用系统 `curl.exe`（Windows 下启用 `CREATE_NO_WINDOW` 避免黑框）后台拉取缺失模型，全程 SHA-256 严格校验；
  - `koharu.safetensors` 支持官方 HuggingFace 与 `hf-mirror.com` 镜像回退，`roma.pt` 支持官方 RoMaV2 Release 与 GitHub 镜像回退，ONNX 模型从 `models-v1` Release 自动拉取，并支持通过环境变量 `MANGA_MODEL_BASE_URL` 覆盖下载地址；
  - 切换匹配模型至 `DINOv2` 时若缺少 `dinov2_vits14.onnx` 也会自动触发后台下载，右下角状态栏显示下载进度徽标并在完成后自动消失。
- **Windows 应用图标与版本信息嵌入（零新增依赖）**：
  - 新增 `crates/manga-gui/build.rs`，在 Windows 构建时通过 `rc.exe` 将 `assets/app-icon.ico` 与 `VERSIONINFO` 资源链接进 `manga-remake-ui.exe`（仅作用于最终二进制 `rustc-link-arg-bin=manga-remake-ui`）。
- **蒙版编辑器渲染与性能升级**：
  - 全图预转置 BGRA 缓冲区消除非整数缩放下的黑线、撕裂与瓦片接缝；
  - 画笔双环光标与窗口坐标解耦，涂抹跟手无残影；
  - 脏矩形增量撤销大幅降低内存占用（省 90%+ 内存），并及时回收 GPU 显存纹理；
  - 支持后台异步导出并在右下角展示「导出中」状态提示；
  - 支持底图 / 顶图一键切换、异常涂白标记与「重嵌」列表双向排序。
- **开源合规与文档完善**：
  - 新增根目录 [`LICENSE`](../LICENSE)（MIT，明确适用范围仅限仓库自有代码）；
  - 新增根目录 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)，逐项列出第三方推理代码、运行时及模型权重的版本/提交、许可证与 SHA-256，并附分发前核对清单（重点标注 `roma.pt` / Meta DINOv3 License 与 `ctd.onnx` GPL-3.0 风险）；
  - 更新 `scripts/package_release.ps1` 将 `LICENSE` 与 `THIRD_PARTY_NOTICES.md` 纳入发布包白名单；
  - 重写 `README.md`，同步当前 `v1.0.1` 架构、快捷键表、模型校验与构建指南。

## 2026-12-24 深夜更新

- **架构模块化拆分与清理**：移除废弃代码（旧 `preview_modal.rs`、`ps_bridge.rs`、`PhotoshopCompat`），拆分 `state/`、`ui/`、`views/editor/`、`adapters/export/`、`application/render/` 与 `align/`；`settings.json` 改为原子写入。
- **编辑器缩放割裂修复**：静止/缩放/悬停时渲染单张完整合成图，仅涂抹瞬间叠加精确浮点坐标的脏瓦片，彻底消除 `175%` / `231%` 等非整数缩放下的黑线与错位割裂。
- **滚动条与交互流畅度优化**：
  - 滚动条加粗至 `16px`（滑块 `10px`），仅按住拖动时高亮；修复移出轨道粘连拖动；大幅度拖动时暂停中间页缩略图解码并做节流。
  - 侧边栏与设置页签切换改用原生 VSync 驱动的近临界阻尼丝滑过渡（无抖动、空载 0% CPU）。
  - 设置下拉框与弹出菜单严格对齐宽度（`168px`）并带 `160ms` 缓出展开动画。
  - 设置悬停提示改为仅悬停名称文字触发，延时 `0.5s` 后原地纯透明度渐变显现。
- **示例配置同步**：`docs/config.example.v2.json` 已更新为当前默认流程（`align.xfeat_homography` + `mask.hybrid_text_bubble` + `koharu_layout: true` + `roma_refine: true` + `export.image` + PNG）。

## 2026-12-24 晚间更新

- **默认强制开启 Koharu 高清直覆**：启动时与读取旧配置后均自动启用 `koharu_layout = true`、`roma_refine = true` 与 `segment_model = HybridTextBubble`，确保全新安装直接走 Koharu + RoMa V2 原像素直覆流程（不再误落回旧 ResNetUNet）。
- **内置 128px 瓦片 GPU 加速蒙版编辑器**：
  - 支持双图对照 / 单图放大一键切换、滚轮同步缩放、拖动同步平移、PS 风格圆形双环光标。
  - 支持左上角「涂白 / 涂黑」切换（右键自动反向涂抹）、连续画笔大小滑块（4–120px）与连续硬度滑块（0%–100%）、`Ctrl+Z` 30 步撤销。
  - 瓦片细化为 128×128，配合 12ms 脏瓦片节流与 `win.drop_image` 纹理释放，高回报率鼠标下依然流畅。
- **轻量工程 `.mrp` 与导出模式精简**：
  - 导出模式精简为 **`mrp`**（成品图 + `.mrp` 轻量工程）、**`psd`**（五层原生 PSD）、**`分层包`**（独立图层目录），UI 中移除旧的 Photoshop 兼容模式。
  - `.mrp` 文件保存至 `<底图目录>/remake_projects/`，成品图保存至 `<底图目录>/remake_output/`（不修改原图）。
- **三页签精简 UI 与设置改版**：
  - 左侧精简为「重嵌 / 编辑 / 设置」三页签，移除顶部标题栏与底部冗余耗时标签；左下角选择目录后直接点开「编辑」即可自动配对加载。
  - 「重嵌」页移除 AI 匹配 UI 入口，排序合并为下拉框，空状态保留「按名字匹配」。
  - 「设置」页精简为「常规 / 直覆与对齐 / 导出与命名」三个无边框导航分组，所有选择项改为真正的悬浮下拉菜单，简介改为鼠标悬停浮现；字段命名统一为「图片导出格式」「重命名导出文件夹」。
- **渲染与启动体验优化**：
  - 修复 `175%` 等非整数缩放比例下 128px 瓦片画布出现亚像素黑线缝隙的问题（改为 `floor/ceil` 整数像素对齐 + 不透明瓦片 1px 重叠）。
  - 新增首次启动后台非阻塞环境体检：自动校验 `koharu.safetensors`、`roma.pt`、`scripts/koharu_layout.py` 与 Python 依赖，缺失时在状态栏给出中文指引。

## 2026-12-24 高清直覆

- 在重制或贴图的「对齐与分割」中打开「Koharu 高清直覆」，可选「RoMa V2 分镜校准」。原有配置默认关闭新模式。贴图时选择「导出预涂 PSD」。
- 高清模式用二值蒙版选择高清原图或对齐后的汉化图像素。跳过擦除、校色、超分、羽化与泊松融合。分镜校准只接受能降低局部误差的位移。
- 高清预涂 PSD 固定导出五层结构（从顶到底）：`异常标记`（默认隐藏）、`检测参考`（默认隐藏）、`汉化覆盖层`（可见，含可编辑蒙版）、`汉化覆盖蒙版`（可见，`opacity=0`）、`高清原图`（可见）。`异常标记` 表示可能漏贴的高反差区域，需要人工检查。
- 高级功能依赖本机 Python 环境（解析优先级：`MANGA_LAYOUT_PYTHON` → 程序目录 `python/` 或 `venv/` → `CONDA_PREFIX` → `PATH`）。启动推理子进程前会自动执行依赖预检（`torch`、`rfdetr`、`safetensors`、`cv2`），若缺失会直接给出中文提示；换机时请设置 `MANGA_LAYOUT_PYTHON` 指向已安装所需依赖的解释器。依赖与许可见 scripts/vision 目录。首次推理需加载权重，请等待进度更新。无需运行 Koharu.exe。
- 命名重复导出时创建带序号的新目录，保留旧导出。

## 2026-12-23 集成修复

- 点击底图行的手动配对或换图，在右侧图库选择汉化图。空闲图点击即配对，已占用图需要确认交换或转移。

- 新配置使用 Resize。旧配置若提示 Homography 或 TPS 不可用，请在参数中切换至 Resize。
- 有配对即默认保留，按序和低分配对只提示复核。排除可恢复，解除配对会移除关联。切换目录会清空当前配对。
- 批量输出按原始章节放入底图根下的 remake_output、remake_layers 或 remake_psd。重提相同批次可复用通过指纹校验的成功页。修改过的同名成品会报冲突，请保留或另存后再处理。重启后需重新匹配并提交同一配置。
- 预览支持左右对比、缩放、滚动和蒙版叠加。预读上限为下一对图片，推理和写盘仍按页顺序执行。
- Photoshop 脚本已更新，尚未实机验收。请先用副本验证。XFeat、GPU 加速未验证。

## 1. 能力状态声明

### 已完成代码实现与离线验证的基础能力

以下能力已通过模块化架构重构、编译校验与离线测试（详见 `docs/PROGRESS.md`）：

- **扫描、拆页与重命名**：递归扫描（跳过排除目录与环路）、自然排序、中文路径、奇数宽跨页完整拆页（`[0, mid)` / `[mid, width)`）、相对章节目录与写前冲突预检。
- **页面匹配（ResNet50）**：使用 `matcher.resnet50`（`models/matcher_resnet50.onnx`）提取向量，支持阈值门限与双级目标匈牙利分配、手动锁定扣池、次优差距展示、本地二进制特征缓存（零推理阈值重算）及显式「按页序配对」（无虚构分数）。
- **基础对齐（DirectResize）**：使用 `align.direct_resize`，按输入/输出尺寸契约校验，拒绝未授权静默缩放。
- **气泡蒙版（Bubble UNet）**：使用 `mask.bubble_unet`（`models/bubble_unet.onnx`），显式区分自动蒙版、`mask.blank_project`（空白蒙版工程）与 `mask.full_top`（整页上图）。
- **融合与导出**：精确整数 `blend.soft_alpha` 公式；统一四个导出器（`export.image`、`export.layered_dir`、`export.native_psd`、`export.photoshop`），同卷临时文件写后读回校验与不覆盖提交。原生 PSD 已通过纯 Rust `inspect_psd_bytes` 结构与像素解析校验（解析验证通过，Photoshop 实机交互待验）。
- **批次与状态管理**：严格状态机、单页断点持久化、仅重试失败页、过期预览/批次消息过滤及按字节限制的 LRU 缩略图缓存。

### 尚未验证 / 默认禁用的高级能力

以下能力尚未完成真实权重或实机环境验收，在 `docs/config.example.v2.json` 与能力注册表中默认禁用或标注待验，请勿将其视为已通过：

| 能力 / 环境 | 当前状态 | 说明 |
|---|---|---|
| `matcher.dinov2` (DINOv2) | 未验证 / 禁用 | 未提供已验证 ONNX 权重，启用时明确拦截 |
| `align.xfeat_homography` / `align.xfeat_tps` (XFeat 真实权重) | 几何与接线已测，真实权重未验证 / 禁用 | 缺少已验证 `models/xfeat.onnx`，真实端到端推理待验 |
| `mask.comic_text_detector` (ComicTextDetector) | 未验证 / 禁用 | 严禁用 `bubble_unet.onnx` 代替，缺少独立已验证权重 |
| `upscale.mangajanai_2x` (MangaJaNai 气泡超分) | 未验证 / 禁用 | 缺少已验证超分模型，默认 `enable_bubble_upscale: false` |
| DirectML GPU 实机基准 | 未验证 | 默认配置使用 CPU 模式（`use_gpu_directml: false`, `allow_cpu_fallback: true`） |
| Photoshop 实机交互测试 | 待验 | PSD 当前状态为「解析验证通过，PS 待验」，默认推荐 `export.layered_dir` |

## 2. 模型来源、校验与许可说明

打包脚本 `scripts/package_release.ps1` 仅收集以下两个已核对文件到发布包 `models/` 目录：

| 模型文件 | 大小 (bytes) | SHA-256 前缀 | 对应算法 ID | 来源与许可说明 |
|---|---:|---|---|---|
| `models/matcher_resnet50.onnx` | 93,950,654 | `sha256:5A3B21B18FEFFE13` | `matcher.resnet50` | 由工作区 `scripts/export_models.py` 导出的 ResNet50 特征提取权重；具体上游训练权重与二次分发许可请随分发渠道核对并遵守上游协议 |
| `models/bubble_unet.onnx` | 98,046,991 | `sha256:5BA4F1B6856E73E0` | `mask.bubble_unet` | 由工作区 `scripts/export_models.py` 导出的气泡分割 UNet 权重；具体上游训练权重与二次分发许可请随分发渠道核对并遵守上游协议 |

发布包同时生成 `SHA256SUMS.txt` 供离线完整性校验。

## 3. 旧版配置迁移说明（`RemakeConfig` v1 → `ConfigV2` v2）

- **不覆盖旧配置**：加载旧版 `RemakeConfig` JSON 时，程序在内存中迁移为 `ConfigV2`（分组为 `matching` / `align` / `mask` / `enhance` / `output` / `resource`）并记录诊断信息，不会静默重置或删除原有配置键。
- **保留未知键**：无法映射到 v2 字段的自定义或历史键会被保存在 `unknown_fields` 中并写入 `preserved_unknown_keys` 诊断列表。
- **首次迁移语义提示**：
  - 旧版扁平 `no_mask` 语义现已明确拆分为两种模式：`mask.blank_project`（保留完整未融合 `top` 与全黑蒙版供画笔恢复）与 `mask.full_top`（整页上图，无蒙版）。`mask.blank_project` 默认阻止直接导出普通扁平图片，避免误导出纯底图。
  - 若旧配置中选择了尚未验证的高级能力（如 DINOv2、ComicTextDetector、XFeat 或气泡超分），程序不会静默改写你的选择，而是在界面中给出明确警告并在执行前拦截。
- **参考示例**：完整合法的 v2 配置文件见 `docs/config.example.v2.json`，默认输出路径独立于输入目录树。

## 4. 排障指南

### 中文路径与空格路径

- `start-rust.bat` 已内置 `chcp 65001 >nul` 并使用引号包裹路径参数，支持包含中文或空格的解压目录与漫画目录。
- 若遇到外部工具或命令行提示乱码，请确认使用 UTF-8 编码保存配置文件，并避免将程序解压到无写入权限的系统目录（如 `C:\Program Files\`）。

### 不同启动目录导致找不到模型

- 程序通过 `resolve_model_path` 按优先级解析模型：**用户配置目录 → 可执行文件同级 `models\` 目录 → 开发工作区 `models\` 目录**，不依赖进程当前工作目录（CWD）。
- 请确保发布包中 `manga-remake-ui.exe` 与 `models\matcher_resnet50.onnx`、`models\bubble_unet.onnx` 保持同级目录结构。

### GPU 不可用与 CPU 回退

- 若未安装兼容的 DirectML 运行时或显存不足，将配置中 `resource.use_gpu_directml` 设为 `false` 并保持 `resource.allow_cpu_fallback` 为 `true`。
- 界面状态与 `StageReport` 会如实显示实际执行设备（CPU 或 GPU），不会将请求设备伪装为实际设备。

### PSD 解析异常或 Photoshop 未安装

- 若在第三方软件中打开 `.psd` 异常，或当前环境未安装 Photoshop，请将 `output.exporter_id` 切换为 `"export.layered_dir"`。
- 分层目录会输出未融合的 `top.png`、`base.png`、可选 `mask.png`、`preview.png` 及 `manifest.json`，可直接拖入任何图像软件重建编辑图层，无损恢复。

## 5. 回退旧版 Python 入口

Rust 版本迁移验收前，上一级目录的旧版 Python 入口 **`..\start.bat`** 原样保留且未作任何修改：

1. 关闭当前的 `manga-remake-ui.exe` 窗口。
2. 回到上一级目录 `D:\manga-remake\`，直接双击运行 `start.bat`。
3. Rust 版的输出目录与特征缓存均独立于输入树和旧版 Python 目录，不会污染或覆盖旧版数据与配置。
