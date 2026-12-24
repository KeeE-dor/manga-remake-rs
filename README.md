# manga-remaker-ui (manga-remake-rs)

基于 Rust + [GPUI](https://www.gpui.rs/) 的高清漫画自动重嵌与轻量修补工具。用于将低清汉化图中的文字与气泡精准迁移至高清无字原图，最大程度保留原图线稿与网点细节。

## 核心特性

- **Koharu HighRes + RoMa V2 原像素直覆**：支持双尺度文字与气泡检测，结合 RoMa V2 分镜级残余位移精校准（仅在局部误差真实降低时生效），通过二值蒙版直接覆盖对齐后的汉化像素，跳过校色、超分与羽化，保留高清原图画质。
- **内置 128px 瓦片 GPU 加速蒙版编辑器与 `.mrp` 轻量工程**：双图同步缩放与平移的实时画笔编辑器，按 128×128 瓦片增量重建并节流上传 GPU 纹理、及时释放旧纹理缓存，支持高回报率鼠标流畅涂抹、异常区域与蒙版叠加高亮、`Ctrl+Z` 撤销及 `.mrp` 轻量工程随时回溯。
- **按名字 / 页序配对与批量重命名**：支持递归章节扫描、自然排序、奇数宽跨页拆页、按文件名或页序快速配对、手动换图与排除恢复，并支持自定义输出目录的批量重命名导出。
- **五层可编辑 PSD 导出**：除无损成图 + `.mrp` 轻量工程与分层目录包外，支持一键导出五层原生可编辑 PSD 文件，便于在 Photoshop 等软件中进行精细二次修图。

## 快速使用

1. **直接启动**：双击 `start-rust.bat` 启动 `manga-remaker-ui.exe`（可用 `start-rust.bat --check-models` 校验本地模型）。
2. **选择目录并配对**：在左侧栏底部选择「底图目录」与「汉化目录」，点击「按名字匹配」或「按页序配对」，必要时手动换图或排除单页。
3. **批量重制与精修**：点击「批量重制」生成结果，或在「修补」标签页使用画笔精修蒙版（左键涂白显示汉化、右键涂黑还原原图、中键拖动画布、滚轮缩放、`[` / `]` 调节画笔大小、`\` 切换蒙版、`R` 切换异常高亮、`Ctrl+Z` 撤销）。
4. **Python 推理环境（可选）**：启用 Koharu 高清直覆 / RoMa V2 分镜校准时，程序按 `MANGA_LAYOUT_PYTHON` → 程序目录 `python/` 或 `venv/` → `CONDA_PREFIX` → `PATH` 自动解析 Python 环境（需安装 `torch`、`rfdetr`、`safetensors`、`cv2`）。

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
