# manga-remaker-ui (manga-remake-rs)

基于 Rust + [GPUI](https://www.gpui.rs/) 的高清漫画自动重嵌与轻量修补工具。用于将低清汉化图中的文字与气泡精准迁移至高清无字原图，最大程度保留原图线稿与网点细节。

## 核心特性

- **Koharu HighRes + RoMa V2 原像素直覆（默认开启）**：启动即默认启用 `koharu_layout` + `roma_refine` + `HybridTextBubble`，结合双尺度文字/气泡检测与 RoMa V2 分镜级残余位移精校准（仅在局部误差真实降低时生效），通过二值蒙版直接覆盖对齐后的汉化像素，跳过校色、超分与羽化，保留高清原图画质。
- **内置 128px 瓦片 GPU 加速蒙版编辑器与 `.mrp` 轻量工程**：双图对照 / 单图放大一键切换，支持滚轮同步缩放、拖动同步平移、整数像素对齐防缩放黑线、PS 风格圆形双环光标、左上角「涂白 / 涂黑」切换（右键反向涂抹）、连续画笔大小（4–120px）与硬度（0%–100%）滑块、`12ms` 脏瓦片节流与及时 GPU 纹理释放、`Ctrl+Z` 30 步撤销。
- **精简三页签界面与真实下拉设置**：左侧仅保留「重嵌 / 编辑 / 设置」；设置页精简为「常规 / 直覆与对齐 / 导出与命名」，所有选择项均为悬浮下拉菜单，简介改为鼠标悬停浮现；左下角选择目录后点开「编辑」即可直接自动配对加载。
- **按名字 / 页序配对与批量重命名**：支持递归章节扫描、自然排序、奇数宽跨页拆页、排序下拉框（异常优先 / 页序 / 低分优先 / 高分优先）、手动换图与排除恢复，并支持自定义「重命名导出文件夹」。
- **三种导出模式**：支持 **`mrp`**（无损成图 + `.mrp` 轻量工程）、**`psd`**（五层原生可编辑 PSD）与 **`分层包`**（独立图层目录）。
- **首次启动环境体检**：后台非阻塞检测 `koharu.safetensors`、`roma.pt`、`scripts/koharu_layout.py` 以及 Python 依赖（`torch`、`rfdetr`、`safetensors`、`cv2`），缺失时直接在底部状态栏给出中文提示。

## 快速使用

1. **直接启动**：双击 `start-rust.bat` 启动 `manga-remaker-ui.exe`（可用 `start-rust.bat --check-models` 离线校验全部本地模型）。
2. **选择目录并配对**：在左侧栏底部选择「底图」与「汉化」文件夹；在「重嵌」页点击「按名字匹配」或「按页序配对」，也可直接点开「编辑」自动加载。
3. **批量重制与精修**：点击「批量重制」生成结果，或在「编辑」页精修蒙版（左键按当前涂白/涂黑模式涂抹、右键反向涂抹、中键或拖左图平移、滚轮缩放、`[` / `]` 调节笔刷、`\` 切换蒙版、`R` 切换异常高亮、`V` 对比原图、`Ctrl+Z` 撤销）。
4. **Python 推理环境**：程序按 `MANGA_LAYOUT_PYTHON` → 程序目录 `python/` 或 `venv/` → `CONDA_PREFIX` → `PATH` 自动解析 Python 环境（需安装 `torch`、`rfdetr`、`safetensors`、`cv2`）。

## 从源码构建

环境要求：Rust stable 工具链（Windows 推荐 MSVC）。

```bash
# 构建 Release 可执行文件
cargo build --release --locked

# 运行全部单元测试
cargo test --workspace --locked
```

## 目录结构

```text
manga-remake-rs/
├── Cargo.toml                 # Cargo Workspace 配置
├── start-rust.bat             # Windows 独立启动与模型检查脚本
├── crates/
│   ├── manga-core/            # 核心引擎：扫描拆页、配对、对齐、分割、融合、PSD/工程导出与批次状态机
│   └── manga-gui/             # GPUI 桌面界面：配对列表、128px 瓦片蒙版编辑器、设置页与缩略图缓存
├── scripts/                   # 模型导出/校验脚本、Koharu/RoMa 推理脚本与发布打包脚本
└── docs/                      # 发布说明、架构计划与示例配置
```
