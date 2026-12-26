# manga-remake-ui

基于 Rust + [GPUI](https://www.gpui.rs/) 的高清漫画自动重嵌与轻量蒙版修补桌面工具。将低清汉化图中的文字与气泡精准迁移至高清无字原图，最大程度保留原图线稿、网点与细节。

> **当前版本**：`v1.0.5` · **开源许可**：自有代码采用 [MIT License](LICENSE)，第三方代码与模型权重许可详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 核心特性

- **Koharu HighRes + RoMa V2 原像素直覆（默认开启）**：启动即默认启用 `koharu_layout` + `roma_refine` + `HybridTextBubble`，结合双尺度文字/气泡检测与 RoMa V2 分镜级残余位移精校准（仅在局部误差真实降低时生效），通过二值蒙版直接覆盖对齐后的汉化像素，跳过校色、超分与羽化，保留高清原图画质。
- **全图预转置 BGRA 无撕裂画笔与窗口坐标解耦光标**：
  - 静止、缩放与涂抹共用全图预转置 BGRA 缓冲区，彻底消除旧分块方案在非整数缩放下的黑线、撕裂与接缝；
  - 画笔双环光标直接基于窗口坐标实时绘制，与画布渲染完全解耦，高回报率鼠标下依然跟手无残影。
- **脏矩形增量撤销与显存自动回收**：
  - `Ctrl+Z` 撤销栈改用**脏矩形增量快照**，仅记录受影响区域的像素差值，相比全图快照节省 **90%+ 内存**；
  - 切换页面、关闭视图或替换纹理时及时调用 `win.drop_image` 主动回收 GPU 显存，避免长时间修图内存膨胀。
- **后台异步导出与无阻塞状态反馈**：点击保存或按 `Ctrl+S` 后在后台线程异步写盘，右下角显示「导出中」状态提示，修图与切页无需等待。
- **底图 / 顶图一键切换、淡化对比与异常涂白**：
  - 编辑器支持一键切换底图（高清原图）与顶图（对齐汉化图）预览对比，并提供「不透明度」0–100% 淡化对比滑条（成图/蒙版与双图左侧顶图联动淡化，切到非成图时自动置灰禁用）；
  - 支持最高 1600% 鼠标指针锚定缩放（滚轮以光标为中心同步缩放）；
  - 支持对检测出的高反差漏贴区域进行**异常涂白**标记与快速复核；
  - 「重嵌」列表支持**双向排序**（异常优先 / 页序 / 低分优先 / 高分优先，支持升降序切换）。
- **自定义应用图标与原生窗口元数据**：Windows `.exe` 通过零依赖 `build.rs` 嵌入 `assets/app-icon.ico` 与版本信息（`ProductName = manga-remake-ui`、`FileVersion = 1.0.5`），窗口标题显示为 `manga-remake-ui v1.0.5`。
- **首次运行自动后台下载缺失模型**：启动时自动检测缺失权重并在后台静默拉取（`koharu.safetensors` 直连官方 HuggingFace 与镜像、`roma.pt` 直连官方 RoMaV2 Release 与镜像、ONNX 模型从 `models-v1` 自动拉取，全程 SHA-256 严格校验，支持 `MANGA_MODEL_BASE_URL` 环境变量覆盖）。
- **精简三页签界面与多种导出格式**：
  - 左侧精简为「重嵌 / 编辑 / 设置」，支持按名字匹配、按页序配对、手动换图与自定义重命名导出文件夹；
  - 支持 **`mrp`**（无损成图 + `.mrp` 轻量工程）、**`psd`**（五层原生可编辑 PSD）与 **`分层包`**（独立图层目录）三种导出模式。

## 快速安装与运行

### 方式一：下载 Release 发布包（Windows）

1. 解压发布包到无写入限制的目录（避免 `C:\Program Files\`，支持中文与空格路径）。
2. 将所需第三方模型文件放入程序同级的 `models\` 目录（见下方模型校验说明）。
3. 双击 `start-rust.bat` 启动 `manga-remake-ui.exe`。
4. 如需离线校验模型完整性与 ONNX 加载状态，可运行：

```bat
start-rust.bat --check-models
```

若要测试 DirectML GPU 后端：

```bat
start-rust.bat --check-models --directml
```

### 方式二：下载 Release 发布包（macOS）

1. 解压 `manga-remake-ui-v*-macos-arm64.zip`（Apple Silicon，要求 macOS 13.4+；Intel Mac 暂未提供预编译包）。
2. 将 `manga-remake-ui.app` 拖入「应用程序」。
3. 首次打开若被 Gatekeeper 拦截（二进制为 ad-hoc 签名，未做 Apple 公证），右键 App →「打开」，或执行：
   `xattr -dr com.apple.quarantine /Applications/manga-remake-ui.app`
4. 首次启动会自动在后台下载缺失模型到 `~/.config/manga-remake-ui/models/`（不会写入 `.app` 包内）；Koharu/RoMa 需本机 Python（建议用 venv）：`python3 -m venv ~/manga-venv && ~/manga-venv/bin/pip install torch torchvision rfdetr safetensors opencv-python numpy einops rich`，然后 `export MANGA_LAYOUT_PYTHON=~/manga-venv/bin/python`。

### 方式三：下载 Release 发布包（Linux x64）

1. 解压 `manga-remake-ui-v*-linux-x64.tar.gz`，进入目录执行 `./start.sh`（需要 glibc 2.38+，即 Ubuntu 24.04+ / Debian 13+ / Fedora 39+ 等较新发行版）。
2. 运行需要桌面环境提供 Vulkan 驱动与 Wayland/X11 会话（常见发行版默认满足；无头服务器不可用）。
3. 模型同样首次启动自动下载到程序目录 `models/`；Koharu/RoMa 可创建 venv 后设置 `MANGA_LAYOUT_PYTHON=/path/to/venv/bin/python`。

### Python 推理环境（Koharu / RoMa V2）

Koharu 布局检测与 RoMa V2 分镜精校准需要本机 Python 环境。程序按以下顺序自动解析解释器：

1. 环境变量 `MANGA_LAYOUT_PYTHON`
2. 程序目录下的 `python\` 或 `venv\`
3. 环境变量 `CONDA_PREFIX`
4. 系统 `PATH`

所需依赖：`torch`、`rfdetr`、`safetensors`、`cv2`（`opencv-python`）、`torchvision`、`numpy`、`einops`、`rich`。首次启动时会在后台执行非阻塞环境体检，如有缺失将在状态栏提示。

## 模型目录与 SHA-256 校验

为避免违反第三方许可条款及减少仓库/发布包体积，**公开 Release 默认不包含约 1.45 GB 的第三方模型权重**（特别是包含 Meta DINOv3 自定义许可依赖的 `roma.pt` 以及 GPL-3.0 相关的 `ctd.onnx` 等）。请按需从各上游项目获取权重并放入 `models\` 目录，详情与分发合规说明请参阅 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。后续版本已移除旧普通模式及 `bubble_unet.onnx` / `mangajanai_x2.onnx`，本地旧权重可直接删除。

全部模型校验和记录在 [`scripts/models.sha256`](scripts/models.sha256) 中：

| 模型文件 | 大小（约） | SHA-256 前缀 | 用途 |
|---|---:|---|---|
| `models/koharu.safetensors` | 178 MB | `03de2f77281974f5...` | Koharu Layout HighRes 文字/气泡检测 |
| `models/roma.pt` | 1,045 MB | `1557dec0d21b6236...` | RoMa V2 分镜级残余位移校准 |
| `models/matcher_resnet50.onnx` | 89.6 MB | `5A3B21B18FEFFE13...` | ResNet50 页面匹配 |
| `models/ctd.onnx` | 90 MB | `1A86ACE74961413C...` | Comic Text Detector 文字检测 |
| `models/dinov2_vits14.onnx` | 84.4 MB | `6266C3CD72DB6953...` | DINOv2 特征匹配（可选） |
| `models/xfeat_backbone.onnx` + `.data` | 2.7 MB | `86D7D549B380405F...` / `D4498528D37BF7C7...` | XFeat 几何特征提取 |

## 编辑器快捷键

| 快捷键 / 操作 | 功能 |
|---|---|
| `鼠标左键拖动` | 按当前模式（涂白 / 涂黑）涂抹蒙版 |
| `鼠标右键拖动` | 反向涂抹蒙版（涂白 ↔ 涂黑） |
| `鼠标中键 / 左图拖动` | 平移视图（双图对照时同步平移） |
| `鼠标滚轮` | 最高 1600% 鼠标指针锚定缩放（以光标为中心同步缩放） |
| `「不透明度」滑条` | 0–100% 淡化对比（成图/蒙版与双图左侧顶图联动淡化，切到非成图时自动置灰禁用） |
| `[` / `]` | 减小 / 增大画笔大小（步进 4px） |
| `←` / `↑` · `→` / `↓` | 切换上一页 / 下一页（按当前列表顺序并同步滚动页码栏） |
| `Ctrl+S` | 后台异步保存当前页面（右下角提示「导出中」） |
| `Ctrl+Z` | 撤销上一步笔刷操作（脏矩形增量撤销） |
| `\` | 切换蒙版叠加显示 |
| `R` | 切换异常标记高亮 |
| `V` | 切换对比高清原图 |
| `0` | 重置缩放与平移视图 |
| `Esc` | 退出当前编辑视图 |

## 从源码构建

环境要求：Rust stable 工具链（Windows 推荐 MSVC + Windows SDK，以通过 `crates/manga-gui/build.rs` 调用 `rc.exe` 嵌入应用图标与版本信息）。

```bash
# 检查工作区（锁定 Cargo.lock）
cargo check --workspace --all-targets --locked

# 构建 Release 可执行文件
cargo build --release --locked

# 运行全部单元测试
cargo test --workspace --locked

# 代码静态检查
cargo clippy --workspace --all-targets -- -W dead_code -W unused_imports
```

本地发布打包（Windows PowerShell）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_release.ps1
```

## 目录结构

```text
manga-remake-ui/
├── Cargo.toml                 # Cargo Workspace 配置
├── LICENSE                    # MIT 许可证（仓库自有代码）
├── THIRD_PARTY_NOTICES.md     # 第三方代码、运行时与模型权重合规清单
├── start-rust.bat             # Windows 独立启动与模型校验脚本
├── assets/                    # 应用图标（app-icon.ico / app-icon.png）
├── crates/
│   ├── manga-core/            # 核心引擎：扫描拆页、配对、对齐、分割、导出与状态机
│   └── manga-gui/             # GPUI 桌面界面：配对列表、BGRA 蒙版编辑器、设置页与 build.rs 图标嵌入
├── scripts/                   # 模型导出/校验脚本、Koharu/RoMa 推理代码与发布打包脚本
└── docs/                      # 发布说明、架构计划与示例配置
```

## 许可与第三方致谢

- 仓库自有源码遵循 **[MIT License](LICENSE)**。
- 第三方推理代码、模型权重与运行库（包括 Koharu Layout HighRes、RoMa V2、Meta DINOv3、RF-DETR、XFeat、Comic Text Detector、GPUI、ONNX Runtime、DirectML 等）适用各自许可协议，详见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。

