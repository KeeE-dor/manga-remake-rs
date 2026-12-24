# manga-remake-rs 基线记录（T00）

记录日期：2026-12-23  
工作区：`D:\manga-remake\manga-remake-rs`

## 1. 工具链与构建环境

| 项目 | 实测值 |
|---|---|
| `rustc` | `1.100.1 (20ddd0171 2026-11-25)` |
| `cargo` | `1.100.1 (3acc79c0c 2026-11-05)` |
| 目标平台 | Windows `x86_64-pc-windows-msvc` |
| Workspace 成员 | `crates/manga-core`（包名 `manga-core`）、`crates/manga-gui`（包名 `manga-remaker-ui`） |
| 锁文件 | `Cargo.lock`（本任务原样保留，未改动） |

注：当前工作区未初始化 Git 仓库。历史环境中 `ort-sys` 解压如遇权限问题，可按 `docs/MODULAR_DEVELOPMENT_PLAN.md` 第 5 节说明在进程级设置匹配的 `ORT_LIB_PATH` 并链接 `DirectML.lib`，不要将本机路径硬编码入源码。

## 2. 源码快照

- 快照目录：`.snapshots/T00_baseline/`
- 文件数量：34 个源码与配置文件（附 `MANIFEST.sha256` 校验清单）
- 排除范围：`target/`、`models/`、临时图像、用户漫画数据
- 版本控制现状：当前无 Git 仓库

## 3. 现有模型文件

> 重要：文件存在仅代表磁盘上已有对应文件，不代表已完成实际推理验证。

| 文件路径 | 大小 (bytes) | SHA-256 前缀 | 推理状态 |
|---|---:|---|---|
| `models/bubble_unet.onnx` | 98,046,991 | `sha256:5BA4F1B6856E73E0` | 未在 T00 实测推理 |
| `models/matcher_resnet50.onnx` | 93,950,654 | `sha256:5A3B21B18FEFFE13` | 未在 T00 实测推理 |

## 4. 入口现状

- 旧版 Python 入口：`../start.bat`（原样保留，迁移验收前不改动）
- Rust GUI 入口：包 `manga-remaker-ui`（路径 `crates/manga-gui`）
- Rust 核心库：包 `manga-core`（路径 `crates/manga-core`）

## 5. 已有命令基线

| 命令 | 结果 |
|---|---|
| `cargo test --workspace --locked` | `17 passed / 0 failed`（`manga-core` 17，`manga-remaker-ui` 0） |
| `cargo clippy --workspace --all-targets --locked` | 退出码 `0`（`manga-remaker-ui` 36 warnings） |
| `cargo fmt --all -- --check` | 存在既有格式差异（T00 不执行全仓格式化） |

## 6. 尚未验证项

以下能力或环境在 T00 阶段明确列为未验证，后续不得视为通过：

- DirectML GPU 实际推理（含可用性探测与设备回报一致性）
- Photoshop 实机打开、编辑、禁用蒙版、刷白/刷黑及另存重开 PSD
- 可选模型：XFeat、DINOv2、ComicTextDetector、MangaJaNai（超分）

## 7. 当前代码真实缺陷定位（对照方案第 1 节风险表）

| 风险项 | 文件与函数定位 | 具体行号与现象 | 对应任务 |
|---|---|---|---|
| 启发式伪匹配与虚构分数 | `crates/manga-gui/src/state.rs`：`fallback_heuristic_match`（在 `run_match_job` 中调用） | 定义 `L642–L664`，调用 `L296`；会话构建失败时按索引位置配对，并赋予 `threshold.max(0.80)` 虚构分数（`L652–L653`） | T01、T06 |
| 两种预测器共用同一模型文件；无预测器时静默输出整页上图 | `crates/manga-gui/src/state.rs`：`try_build_predictor`；`crates/manga-core/src/composite.rs`：`process_single_page` | `state.rs:L622–L632` 硬编码 `models/bubble_unet.onnx`（`L623`）同时供 `ResNetUNet` 与 `ComicTextDetector` 使用（`L626–L631`），并用 `.ok()?` 吞掉加载错误（`L624`）；`composite.rs:L98–L210` 在 `no_mask=false` 且 `predictor=None` 时 `predicted_raw_mask`/`final_mask` 为 `None`（`L123–L125`、`L183–L185`），最终返回 `aligned_top.clone()`（`L201`） | T01、T04 |
| 高级对齐被改为缩放、会话传空、内部静默回退 | `crates/manga-gui/src/state.rs`：`run_preview_job`；`crates/manga-core/src/composite.rs`：`process_batch`；`crates/manga-core/src/align.rs`：`align_image` | `state.rs:L345–L347` 与 `composite.rs:L236–L238` 将 `Homography | Tps` 改写为 `DirectResize`；`state.rs:L360–L361` 与 `composite.rs:L244–L245` 对 `xfeat_session`/`upscale_session` 传 `None`；`align.rs:L614–L622` 在 `xfeat_session=None` 时经 `fallback_report` 静默返回 `DirectResize` | T01、T05、T07 |
| 分层出口误传已融合图像 | `crates/manga-core/src/composite.rs`：`process_batch` | `NativePsd`（`L269–L275`）、`LayeredFolder`（`L276–L288`）、`PhotoshopCompat`（`L289–L308`）均传入已混合的 `blended`（`L273`、`L283`、`L295`），而非未融合的 `aligned_top` | T05、T08 |
| PSD `layer_info_buf` 多写 4 字节长度头 | `crates/manga-core/src/psd_writer.rs`：`write_layered_psd` | `L215–L216` 在 `layer_info_buf` 开头写入 `records_buf.len()`（u32），`L223–L225` 又在 `layer_mask_section` 开头写入 `layer_info_buf.len()`（u32），导致外部解析器将高 16 位读为 `layer_count = 0`；同时隐藏参考层 `mask` 在 `L208–L213` 复用了 `top_planes` | T09 |
| 奇数宽跨页丢列、递归扫入输出目录、重命名只传路径 | `crates/manga-core/src/split.rs`：`load_page_rgb`、`collect_files`；`crates/manga-core/src/rename.rs`：`batch_rename` | `split.rs:L102–L110` 使用 `half_w = w / 2` 且 `RightHalf` 起点为 `w - half_w`，奇数宽（如 201）丢弃中间 1 列（100+100=200）；`split.rs:L30–L44` 递归扫描未排除 `remake_output`/`remake_psd`/`remake_layers`/`remake_ps_temp` 等输出目录；`rename.rs:L13–L17` 接口仅接收 `&[(PathBuf, PathBuf)]`，未接收 `PageRef` | T03 |
| 配置、能力状态与 UI 选择未统一 | `crates/manga-core/src/config.rs`：`RemakeConfig`；`crates/manga-gui/src/state.rs`：`PersistedSettings` / `AppState` | `config.rs:L94–L123` 单体扁平配置无版本号与分组校验；`state.rs:L109–L144` 直接混合持久化设置、运行时能力判断与 UI 交互状态 | T02、T04、T10 |

## 8. T00 新增基线回归测试清单

- 测试工厂：`crates/manga-core/tests/common/mod.rs`
- 回归测试：`crates/manga-core/tests/baseline_regressions.rs`
  - 工厂自检（通过）：验证合成灰度/彩色/网点图、偶数与奇数宽跨页、缺页目录对与临时目录清理
  - `repro_t09_psd_layer_info_structure_valid`（`#[ignore]`，预期失败至 T09）
  - `repro_t03_odd_width_spread_preserves_all_columns`（`#[ignore]`，预期失败至 T03）
  - `repro_t01_missing_predictor_must_not_output_full_top`（`#[ignore]`，预期失败至 T01）
  - `repro_t01_align_homography_without_session_must_not_silently_resize`（`#[ignore]`，预期失败至 T01/T07）
  - `repro_t03_recursive_scan_excludes_output_dir`（`#[ignore]`，预期失败至 T03）
