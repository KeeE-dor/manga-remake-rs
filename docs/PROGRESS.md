# 开发进度记录（PROGRESS）

> 说明：T00–T12 历史记录中的“待本机执行”条目已被文末 2026-12-24 最终修复与正式发布验收记录覆盖，请以文末最新验收状态为准。

## T00 · 建立可复现开发环境

- **任务编号及状态**：T00 — 部分完成（已完成文档、合成测试工厂与独立基线回归测试编写；因安全模式未启用 shell 执行，新增测试需在本机 PowerShell 补跑验证）
- **基线版本或本地快照**：无 Git 仓库；本地源码快照 `.snapshots/T00_baseline/`（34 个源码与配置文件，附 `MANIFEST.sha256`，已排除 `target`、`models`、临时图与用户漫画）。`Cargo.lock` 原样保留。
- **本次复现与失败原因**：
  - 静态核对并编写了 5 个显式复现当前基线缺陷的 `#[ignore]` 回归测试：
    1. `repro_t09_psd_layer_info_structure_valid`：`crates/manga-core/src/psd_writer.rs:L215–L225` 在 `layer_info_buf` 开头多写 4 字节 `records_buf.len()`，独立 PSD 解析器读取 `layer_count` 得到 `0`（预期 >= 2）。
    2. `repro_t03_odd_width_spread_preserves_all_columns`：`crates/manga-core/src/split.rs:L102–L110` 在奇数宽 201×100 下裁成 `100 + 100 = 200`，丢失中间 1 列。
    3. `repro_t01_missing_predictor_must_not_output_full_top`：`crates/manga-core/src/composite.rs:L123–L125` 与 `L201` 在 `no_mask=false` 且 `predictor=None` 时静默返回整页 `aligned_top`。
    4. `repro_t01_align_homography_without_session_must_not_silently_resize`：`crates/manga-core/src/align.rs:L614–L622` 在请求 `Homography` 且 `xfeat_session=None` 时经 `fallback_report` 静默回退 `DirectResize`。
    5. `repro_t03_recursive_scan_excludes_output_dir`：`crates/manga-core/src/split.rs:L30–L44` 递归扫描未排除 `remake_output` 等输出目录，二次扫描会重复纳入输出图。
- **改动文件和公开接口变化**：
  - 新增 `docs/BASELINE.md`
  - 新增 `docs/PROGRESS.md`
  - 新增 `crates/manga-core/tests/common/mod.rs`
  - 新增 `crates/manga-core/tests/baseline_regressions.rs`
  - 公开接口变化：无（未修改 `Cargo.toml`、`Cargo.lock` 及任何业务源码文件）。
- **实际运行命令、退出码、通过数、失败数**：
  - 已有基线记录（记录于 `docs/BASELINE.md`）：
    - `cargo test --workspace --locked`：17 passed / 0 failed（`manga-core` 17，`manga-remaker-ui` 0）
    - `cargo clippy --workspace --all-targets --locked`：退出码 0（`manga-remaker-ui` 36 warnings）
    - `cargo fmt --all -- --check`：存在既有格式差异
  - 新增测试文件在当前安全模式（`shell_exec` 已禁用、`scoped_exec` 无cargo/test preset）下未直接执行，需在本机执行：
    - `cargo test -p manga-core --test baseline_regressions --locked`
    - `cargo test -p manga-core --test baseline_regressions --locked -- --ignored`（预期 5 项失败，分别对应 T01/T03/T07/T09）
- **样本及产物位置**：
  - 合成测试样本由 `crates/manga-core/tests/common/mod.rs` 在系统临时目录确定性生成并自动清理（RAII `TempDir`），无外部用户漫画依赖。
  - 模型文件：`models/bubble_unet.onnx`、`models/matcher_resnet50.onnx`（仅确认存在与校验前缀）。
- **未验证环境或外部依赖**：
  - 本次新增测试的实时 `rustc 1.100.1` 编译与运行结果（待本机 PowerShell 补跑确认 0 error / 0 warning）
  - DirectML GPU 实际推理
  - Photoshop 实机打开/编辑/重开 PSD
  - 可选模型（XFeat / DINOv2 / ComicTextDetector / MangaJaNai）
- **回滚方法和下一项任务**：
  - 回滚方法：直接删除本任务新增的 4 个文件（`docs/BASELINE.md`、`docs/PROGRESS.md`、`crates/manga-core/tests/common/mod.rs`、`crates/manga-core/tests/baseline_regressions.rs`），无需触碰快照或任何源码文件。
  - 下一项任务：**T01（切断会产生错误结果的路径）**，修改 `crates/manga-gui/src/state.rs` 与 `crates/manga-core/src/composite.rs`、`crates/manga-core/src/align.rs`。

## T01 · 切断会产生错误结果的路径

- **任务编号及状态**：T01 — 已完成代码改动（待本机 PowerShell 执行 `cargo test --workspace --locked` 验证通过状态；当前安全模式下无 shell 执行能力）
- **基线版本或本地快照**：无 Git 仓库；基于 `.snapshots/T00_baseline/` 与 T00 新增测试文件。`Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. `crates/manga-gui/src/state.rs` 的 `fallback_heuristic_match` 在匹配模型失败时按索引配对并伪造 `threshold.max(0.80)` 分数；手动覆盖写死 `1.0`。
  2. `crates/manga-core/src/composite.rs` 在 `no_mask=false` 且 `predictor=None` 时静默输出整页 `aligned_top`；`state.rs` 的 `try_build_predictor` 吞错返回 `None` 并用 `bubble_unet.onnx` 冒充 `ComicTextDetector`。
  3. `crates/manga-core/src/align.rs` 在缺少 XFeat 会话时通过 `fallback_report` 静默退回 `DirectResize`；`composite::process_batch` 与 `state::run_preview_job` 静默将 `Homography`/`Tps` 改写为 `DirectResize`。
- **改动文件和公开接口变化**：
  - `crates/manga-core/src/matcher.rs` & `crates/manga-core/src/lib.rs`：新增 `MatchSource { Auto, Manual, ByOrder }`、`MatchItem.source`、`MatchItem.similarity: Option<f32>`、`MatchItem::similarity_display()` 与显式 `match_by_order()`；`match_pages` 在候选为空或选择未接通的 `Dinov2` 时返回 `Err`。
  - `crates/manga-core/src/align.rs`：`align_image` 在请求 `Homography`/`Tps` 且 `xfeat_session.is_none()` 时直接返回 `Err`；更新并新增单测验证。
  - `crates/manga-core/src/composite.rs`：`process_single_page` 在 `no_mask=false` 且 `predictor.is_none()` 时返回 `Err`；移除 `process_batch` 中对 `align_mode` 的静默改写；禁止 `no_mask=true` 下使用 `OutputMode::DirectImage`；修复 `test_process_batch_direct_psd_and_layered_folder`（使用 `StubMaskPredictor` 和 `AlignMode::DirectResize`）并新增 2 项回归单测。
  - `crates/manga-core/tests/baseline_regressions.rs`：移除 `repro_t01_missing_predictor_must_not_output_full_top` 和 `repro_t01_align_homography_without_session_must_not_silently_resize` 的 `#[ignore]`，保留 T03/T09 的 3 项忽略测试。
  - `crates/manga-gui/src/state.rs`：删除 `fallback_heuristic_match`；自动匹配失败或候选为空时报错并保留已有匹配结果；新增显式 `run_by_order_match`（无模型分数，待复核）；`override_match_row`/`clear_match_row` 使用 `MatchSource::Manual` 与 `similarity: None`；`try_build_predictor` 返回 `Result` 并显式拒绝 `ComicTextDetector`；新增 `unavailable_capability_warnings`；加载旧配置不静默改写，执行前拦截不可用能力；新增 5 项单测。
  - `crates/manga-gui/src/views/match_list.rs`：增加「按页序配对」按钮，按 `MatchSource` 与 `Option<f32>` 显示真实状态；标记未就绪对齐模式。
  - `crates/manga-gui/src/views/candidate_drawer.rs`：标注暂不可用能力并在顶部展示警告横幅（不改写原配置）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning（已清理 `composite.rs` 中未使用的 `AlignMode` 导入）。
  - 完整测试需在本机 PowerShell 执行（当前安全模式未开放 `cargo test` 预设）：
    - `cargo check --workspace --all-targets --locked`
    - `cargo test --workspace --locked`
- **样本及产物位置**：仅使用合成小图与内存/临时目录单测，未触碰用户漫画与模型文件。
- **未验证环境或外部依赖**：
  - DirectML GPU 实际推理与 `models/*.onnx` 损坏/错误维度实机验证
  - T04 统一能力注册表（DINOv2 / ComicTextDetector / XFeat / 气泡超分仍保持禁用）
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务生成的两个快照（GUI 与 core），或从 `.snapshots/T00_baseline/` 恢复对应文件。
  - 下一项任务：**T02（固定领域类型和配置迁移）**。

## T02 · 固定领域类型和配置迁移

- **任务编号及状态**：T02 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00/T01 完成状态。`Cargo.toml` 与 `Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. 原有 `RemakeConfig` 将匹配、对齐、蒙版、增强、输出、资源混在单一扁平结构中，无版本号、无参数校验、无未知字段保留。
  2. 原有代码缺少稳定的 `PageId`、`MatchDecision`（含手动/按序无分不变量）、`JobPlan` 冻结快照、`StageReport`、`PageLayers`、`BatchSummary` 与结构化 `EngineError`。
  3. GUI 此前直接从 `settings.json` 反序列化 `PersistedSettings` 并静默丢弃旧配置；后台任务直接克隆运行前 `self.config` 而未先执行参数校验和快照冻结。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/domain/{mod,error,types,config_v2}.rs` 并在 `crates/manga-core/src/lib.rs` 导出 `pub mod domain;`：
    - `domain/error.rs`：`PipelineStage`、`ErrorCode`、`EngineError`（含 `Display`/`Error` 与 `CoreError` 双向转换）。
    - `domain/types.rs`：`PageId`、`PageRecord`、`MatchCandidate`、`MatchStatus`、`MatchDecision`（`manual`/`by_order` 强制 `score = None`）、`ConflictPolicy`、`PagePlan`、`JobPlan`、`AlignMetrics`、`StageReport`、`PageLayers`（含 `validate_geometry`）、`PageOutcomeStatus`、`PageOutcome`、`BatchSummary`（含 `is_balanced`/`validate`）。
    - `domain/config_v2.rs`：稳定算法/模型 ID 常量 `ids`、纯 `serde` 的 `RawConfigValue`（避免引入 `serde_json` 改动 `Cargo.lock`）、六组配置结构体、`ConfigV2`、`ConfigValidationError`、`ConfigMigrationReport`、`migrate_legacy_config`、`ConfigV2::from_legacy` / `to_legacy` / `validate`。
  - `crates/manga-core/src/split.rs` & `crates/manga-core/src/matcher.rs`：为 `CropRegion`、`MatchSource` 补充 `Hash, Serialize, Deserialize` 派生，保留 `PageRef` 与全部旧 API 兼容不变。
  - `crates/manga-gui/src/state.rs`：新增 `load_config_v2_from_json`、`AppState::config_warning`、`AppState::last_job_plan` 与 `freeze_job_plan`；加载配置保留未知键并记录诊断；`run_match_job` / `run_preview_job` / `run_batch_job` 提交前先执行 `ConfigV2::validate()` 并冻结 `JobPlan` 快照传入后台线程。
  - 新增单元测试：`manga-core`（7 项 domain 单测）、`manga-gui`（2 项 v1/v2 JSON 迁移幂等与无效参数拦截单测）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **样本及产物位置**：仅使用内存结构体、合成 `RgbImage`/`GrayImage` 与内联 JSON 字符串单测，未触碰用户漫画与模型文件。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 的实时运行结果（待本机 PowerShell 补跑确认）。
  - T03/T09 的 `#[ignore]` 测试未修改。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T02 生成的两个快照。
  - 下一项任务：**T03（扫描、拆页、重命名）**。

## T03 · 扫描、拆页、重命名

- **任务编号及状态**：T03 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T02 完成状态。`Cargo.toml` 与 `Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. `crates/manga-core/src/split.rs` 对奇数宽 `201×100` 拆页时左右均取 `w / 2 = 100`，丢失中间 1 列（`x = 100`）。
  2. 递归扫描未跳过 `remake_output` / `auto_PSD` / 临时缓存目录，也未防符号链接环路；排序使用普通字典序而非自然排序。
  3. `crates/manga-core/src/rename.rs` 与 `crates/manga-gui/src/state.rs` 此前仅传递路径元组、预先过滤掉 `match_page.is_none()` 的未匹配页、忽略虚拟拆页裁切且未保留相对章节目录或执行写前冲突预检；默认输出目录位于输入目录内部。
- **改动文件和公开接口变化**：
  - `crates/manga-core/src/split.rs` & `crates/manga-core/src/lib.rs`：
    - 统一中点 `mid = width / 2`，`LeftHalf` 为 `[0, mid)`（宽 `mid`），`RightHalf` 为 `[mid, width)`（宽 `width - mid`）。
    - 新增 `ReadingDirection`、`DEFAULT_EXCLUDED_DIR_NAMES`、`ScanOptions`、`ScanResult`、`natural_cmp`、`compute_file_fingerprint`（FNV-1a 64-bit 只读指纹）与 `scan_pages_with_options`（防符号链接环路、跳过排除目录、自然排序、单页封面保留）。
    - `PageRef` 新增 `source_root_id`、`relative_path`、`content_fingerprint` 字段；保留 `scan_pages(dir, recursive, split_spreads)` 兼容入口。
  - `crates/manga-core/src/rename.rs` & `crates/manga-core/src/lib.rs`：
    - 新增 `RenameItem`、`RenamePreflightConflict`、`RenameAction`、`preflight_rename_plan` 与 `execute_rename_pages`。
    - 保留相对章节目录与拆页后缀；写前预检大小写重名、同基名不同扩展名、目标已存在冲突，支持 `ConflictPolicy::FailOnConflict` / `SaveNewVersion` / `Overwrite`；`CropRegion::Full` 直接 `fs::copy`，虚拟拆页通过 `load_page_rgb` 裁切保存。保留旧 `batch_rename` 兼容入口。
  - `crates/manga-core/src/domain/types.rs`、`crates/manga-core/src/matcher.rs`、`crates/manga-core/src/composite.rs`：同步补齐 `PageRef` 新字段构造。
  - `crates/manga-gui/src/state.rs`：更新 `run_rename_job` 全量传递 `Vec<RenameItem>`（不再预先过滤未匹配页），新增 `default_rename_output_dir` 输出到输入目录同级外部目录 `<raw_dir>_renamed`。
  - `crates/manga-core/tests/baseline_regressions.rs`：移除 `repro_t03_odd_width_spread_preserves_all_columns` 与 `repro_t03_recursive_scan_excludes_output_dir` 的 `#[ignore]`；保留 T09 的 `repro_t09_psd_layer_info_structure_valid` 为 `#[ignore]`。
  - 新增单元测试：`split.rs`（201×100 逐像素拼接、中英文自然排序与双次扫描指纹稳定性）、`rename.rs`（多章节同名 `001.png` 与 `keep_unmatched` 开关、虚拟拆页裁切、三类冲突预检与 `SaveNewVersion`）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning（详见本轮工具返回）。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **样本及产物位置**：仅使用系统临时目录合成小图单测，未修改用户漫画、模型或锁文件。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果（当前安全模式未开放 `cargo test` 预设，待本机 PowerShell 补跑）。
  - T09 的 PSD 实机/外部解析验证。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T03 生成的两个快照。
  - 下一项任务：**第二轮 T04（模型注册表与会话管理）**。

### 第一轮（T00–T03）阶段交付总结

- **T00 基线与合成测试工厂**：已建立 `docs/BASELINE.md`、`docs/PROGRESS.md`、`tests/common/mod.rs` 与 5 项基线缺陷复现测试（源码快照 `.snapshots/T00_baseline/`）。
- **T01 切断错误结果路径**：已移除虚假匹配分数与静默回退，缺模型/未接通能力显式报错并阻止伪成品。
- **T02 领域类型与配置迁移**：已建立 `domain/{error,types,config_v2}.rs`，支持 v1→v2 幂等迁移、未知键保留、参数校验与 `JobPlan` 快照冻结。
- **T03 扫描、拆页、重命名**：已修复奇数宽中缝丢列、排除输出/缓存目录与环路保护、自然排序、只读指纹、相对章节重命名、未匹配页全量传递、虚拟拆页裁切及写前冲突预检；T01/T03 共 4 项基线回归测试已转为正式必过测试（仅保留 T09 1 项 `#[ignore]`）。
- **待本机补跑验收**：`cargo test --workspace --locked`（预期除 T09 忽略项外全部通过且无新增 warning）。

## T04 · 模型注册表与会话管理

- **任务编号及状态**：T04 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T03 完成状态。`Cargo.toml` 与 `Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. `crates/manga-gui/src/state.rs` 硬编码相对路径 `models/*.onnx` 并直接调用 `build_session`，每次匹配/预览/批量都重新加载 ONNX 会话，缺少按 `(model_id, file_fingerprint, prefer_gpu)` 复用的会话管理器。
  2. 缺少端口抽象（`ports`）、张量名/维度/值域契约校验、实际设备回退诊断及统一算法能力注册表（`bootstrap`）。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/ports/mod.rs`：定义 `RunContext`、`Embedding`、`AlignedPage`、`OutputPlan`、`OutputManifest` 及 `FeatureExtractor`、`Aligner`、`Exporter`、`BubbleMaskModel` trait（仅依赖 `domain`/`split::PageRef`/`image`/标准库）。
  - 新增 `crates/manga-core/src/adapters/mod.rs`（含 `MaskPredictorAdapter` 桥接现有 `MaskPredictor`）与 `crates/manga-core/src/adapters/onnx.rs`：定义 `ActualDevice`、`TensorContract`、`ModelDescriptor`、`resolve_model_path`（优先级：用户目录 → exe 同级 `models/` → 工作区 `models/`）、`SessionKey`、`ManagedSession`、`SessionDiagnostic`、`SessionManager`（每键加载锁、失败不缓存、`release`/`release_all`/`reload`/`session_diagnostics`、张量契约校验与可选小样本推理校验、DirectML 失败时如实记录 `ActualDevice::Cpu` 与告警）。
  - 新增 `crates/manga-core/src/bootstrap.rs`：定义 `CapabilityStatus`、`AlgorithmCapability`、`CapabilityRegistry`、`probe_capabilities` / `probe_capabilities_with_manager` 与懒加载工厂 `load_matcher_session` / `load_bubble_mask_model`；显式注册全部算法，严禁用 `bubble_unet.onnx` 代替 `mask.comic_text_detector`。
  - `crates/manga-core/src/lib.rs` 导出 `adapters`、`bootstrap`、`ports`；`crates/manga-core/src/ort_session.rs` 将 `shared_env` 调整为 `pub(crate)`。
  - `crates/manga-gui/src/state.rs`：持有共享 `Arc<SessionManager>` 与 `CapabilityRegistry`，移除硬编码 `models/` 路径与直接 `build_session` 调用，改通过 `bootstrap` / `SessionManager` 复用会话（`BubbleMaskPredictorBridge` 桥接 `MaskPredictor`）。
  - 新增单元测试：`adapters/onnx.rs`（缺失/损坏文件拒绝、10 次复用 `init_count == 1`、错误模型契约拒绝、`reload`/`release`、CPU 真实推理验证 ResNet50 2048 维 L2≈1.0 与 UNet `[1,1,512,512]` 值域 `[0,1]`）及 `bootstrap.rs`（未验证模型禁用与 CTD 拒绝）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **样本及产物位置**：仅在单测中读取只读模型文件（若存在）与临时损坏文件样本，未修改用户漫画、模型或锁文件。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果（当前安全模式未开放 `cargo test` 预设，待本机 PowerShell 补跑）。
  - DirectML GPU 实际推理（本轮仅在代码层通过 `error_on_failure()` 如实区分 GPU 与 CPU 回退；GPU 实测待本机验证）。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T04 生成的快照。
  - 下一项任务：**T05（统一渲染与分层数据）**。

## T05 · 统一渲染与分层数据

- **任务编号及状态**：T05 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T04 完成状态。`Cargo.toml` 与 `Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. `crates/manga-core/src/composite.rs` 的 `NativePsd`、`LayeredFolder`、`PhotoshopCompat` 三个分层出口此前传入已混合的 `blended` 作为上层，可能导致重复应用蒙版。
  2. 预览与批量渲染逻辑分散在 `composite.rs` 和 `state.rs` 中，缺少统一的 `application::render::RenderEngine` 与精确整数 `SoftAlpha` 公式（黑底 0 + 白上层 255 + 蒙版 128 -> 精确 128）。
  3. 蒙版模式未在渲染层显式区分 `mask.blank_project`、`mask.full_top` 与自动模式。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/application/mod.rs` 与 `crates/manga-core/src/application/render.rs`（`lib.rs` 导出 `pub mod application;`）：
    - 实现 `DirectResizeAligner`（实现 `ports::Aligner`）、`blend_soft_alpha_exact`、`RenderEngine<'a>`（`new`、`with_direct_resize`、`render_page`、`render_page_from_plan`、`run_batch_with_exporter`）。
    - 显式区分 `mask.blank_project`（全黑蒙版、`top` 保留、`flattened == base`）、`mask.full_top`（`mask = None`、`flattened == top`）与自动模式（缺失模型返回 `ErrorCode::MissingModel`）。
    - 对齐与蒙版输出均校验尺寸等于 `base.dimensions()`；返回前执行 `layers.validate_geometry()?`。
    - `Poisson` 模式保留未融合 `layers.top` 并附加告警码 `"poisson_non_reconstructible_by_alpha"`；增强阶段支持 `auto_gray`、`auto_color`、表面模糊、色阶、USM 锐化（`base` 保持只读）。
  - `crates/manga-core/src/bootstrap.rs`：新增 `CapabilityRegistry::build_render_engine` 按能力注册表构造 `RenderEngine<'static>`。
  - `crates/manga-core/src/composite.rs`：`process_single_page` 与 `process_batch` 兼容转调 `RenderEngine`；修复三个分层出口（`NativePsd`、`LayeredFolder`、`PhotoshopCompat`）改为传入未融合的 **`layers.top`**，`DirectImage` 仍写入 `layers.flattened`。
  - `crates/manga-gui/src/state.rs`：`run_preview_job` 与 `run_batch_job` 均构造 `PagePlan` + `ConfigV2` 通过 `capabilities.build_render_engine` 调用同一个 `RenderEngine::render_page_from_plan`；移除 `BubbleMaskPredictorBridge` 与 `try_build_predictor`。
  - 新增单元测试（`application/render.rs`）：SoftAlpha 精确公式（0/128/255）与未污染 `top`、空白蒙版工程、自动模式缺模型报错、`FixedShiftAligner + StubMaskModel + InMemoryExporter` 模块化契约测试、预览与批量 PNG 逐像素一致测试、自动灰度/收缩/羽化/非白文字提取启用条件测试。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **样本及产物位置**：仅使用内存合成图与系统临时目录测试，未修改用户漫画、模型、`Cargo.toml`、`Cargo.lock` 或 `repro_t09_psd_layer_info_structure_valid` 的 `#[ignore]`。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果（当前安全模式未开放 `cargo test` 预设，待本机 PowerShell 补跑）。
  - DirectML GPU 实际推理与 Photoshop 实机 PSD 打开测试。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T05 生成的快照（`20261223_133711_763`、`20261223_133739_733`）。
  - 下一项任务：**T06（可替换的页面匹配）** 或 **T08（统一导出接口）**。

## T06 · 可替换的页面匹配

- **任务编号及状态**：T06 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T05 完成状态。`Cargo.toml`、`Cargo.lock` 与 `repro_t09_psd_layer_info_structure_valid` 的 `#[ignore]` 均未修改。
- **本次复现与失败原因**：
  1. `crates/manga-core/src/matcher.rs` 此前将向量提取、余弦相似度、分配求解混在单一流程中，未提供实现 `ports::FeatureExtractor` 的适配器，且缺少对零范数/非有限值（NaN/Inf）/维度不匹配向量的显式隔离。
  2. 旧 `hungarian_match` 未引入阈值门限、虚拟未匹配槽位与双级目标优化：在经典样本 `[[0.99, 0.76], [0.76, 0.74]]`、阈值 `0.75` 下无法确保优先最大化达标配对数。
  3. GUI 调整 `similar_threshold` 时未缓存相似度矩阵与特征向量，无法零推理重算分配；人工覆盖缺乏重复候选冲突拦截与锁定保留；缺少次优差距、Top-K 候选、复核原因与排除 `ByOrder` 的 `MatchStats`。
- **改动文件和公开接口变化**：
  - `crates/manga-core/src/domain/types.rs`：为 `MatchDecision` 增加 `#[serde(default)] pub second_best_gap: Option<f32>`。
  - `crates/manga-core/src/matcher.rs` & `crates/manga-core/src/lib.rs`：
    - 拆分为 4 层纯组件：`ResNet50FeatureExtractor`（实现 `ports::FeatureExtractor`，支持取消检查与非有限/零范数校验）、`compute_similarity_matrix` / `compute_similarity_matrix_with_diagnostics`（返回 `Vec<Vec<Option<f32>>>`）、`AssignmentStrategy` + `AssignmentOptions` + `assign_matches`（支持 `locked_assignments` 扣池、阈值门限、未匹配虚拟槽位 0 权重、双级目标 `kuhn_munkres` 及确定性 tie-break，保留 `greedy` 策略）、复核策略（Top-K=3 候选、次优差距 `second_best_gap`、状态与可读复核原因）与 `MatchStats`（严格将 `ByOrder` 排除出自动匹配统计与覆盖率）。
    - `MatchItem` 增加 `decision: Option<MatchDecision>` 与辅助方法 `is_locked`、`status`、`second_best_gap`、`reason`；保留 `match_pages`、`hungarian_match`、`greedy_match`、`match_by_order` 兼容入口。
  - `crates/manga-gui/src/state.rs`：`AppState` 缓存 `cached_raw_embeddings`、`cached_cand_embeddings`、`cached_similarity_matrix`，新增 `allow_duplicate_manual`、`match_stats`、`recompute_assignments_for_threshold()`（0 次推理重算分配并保留锁定项）；重跑自动匹配保留已锁定项；手动覆盖检测重复候选冲突并在未显式允许时阻止覆盖；`run_match_job` 接入 `ResNet50FeatureExtractor` + `compute_similarity_matrix` + `assign_matches`。
  - `crates/manga-gui/src/views/candidate_drawer.rs`：调整 `similar_threshold` 按钮后立即调用 `recompute_assignments_for_threshold()`。
  - `crates/manga-gui/src/views/match_list.rs`：在现有布局下展示锁定标记（`锁`）、次优差距（`Δx.xxx`）与待复核/未匹配原因。
  - 新增单元测试：`matcher.rs`（7 项 T06 单测覆盖 `[[0.99,0.76],[0.76,0.74]]`、缺页 N>M/N<M、重复封面、零/NaN/维度不匹配向量、人工锁定扣池、同分确定性、`ByOrder` 不混入统计）；`state.rs`（2 项 T06 单测覆盖零推理阈值重算保留锁定与重复候选冲突拦截）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning（详见本次提交验证输出）。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **样本及产物位置**：仅使用内存向量、合成 `PageRef` 与 `CountingExtractor` 测试替身，未触碰用户漫画、模型、`Cargo.toml`、`Cargo.lock`。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果（当前安全模式未开放 `cargo test` 预设，待本机 PowerShell 补跑）。
  - 真实 `matcher_resnet50.onnx` 端到端批量推理与 GPUI 实机渲染视觉核对。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T06 生成的快照（`20261223_134249_459`、`20261223_134406_084`）。
  - 下一项任务：**T07（接通真实对齐）** 或 **T08（统一导出接口）**。

## T07 · 接通真实对齐

- **任务编号及状态**：T07 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设；**真实 `models/xfeat.onnx` 权重未提供，真实 XFeat 推理标注为待验**，几何估计与管线接线已通过代码与单测覆盖）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T06 完成状态。`Cargo.toml`、`Cargo.lock` 与 `repro_t09_psd_layer_info_structure_valid` 的 `#[ignore]` 均未修改。
- **改动文件和公开接口变化**：
  - `crates/manga-core/src/align.rs`（保留原有 `align_image` 与 `mutual_nearest_neighbor` 兼容入口）：
    - 拆分特征提取与对应点接口：`KeypointSet`、`KeypointExtractor`、`CorrespondenceResult`、`CorrespondenceProvider`、`ExtractorCorrespondenceProvider`、`XFeatOnnxExtractor`（对接 `ManagedSession`，缺失 `models/xfeat.onnx` 时注册表保持禁用）。
    - 公开 `match_descriptors_mnn(desc_top, desc_base, ratio_threshold)`，明确方向为候选页 `top -> base`。
    - 新增 `AlignQualityThresholds`、`AlignQualityCheck`、`evaluate_homography_quality`、`evaluate_tps_quality`：覆盖空白页/点不足、共线/退化（协方差特征值比）、极端拉伸/翻转（角点映射面积比 `[0.2, 5.0]` + 正向朝向 + Sutherland-Hodgman 重叠覆盖率）、低内点率与高重投影误差（含中位与 P95 诊断）。
    - 新增实现 `ports::Aligner` 的 `HomographyAligner` 与 `TpsAligner`（默认 `allow_resize_fallback = false` 返回 `ErrorCode::AlignmentFailed`；显式 `true` 时如实写入 `actual_algorithm = "align.direct_resize"`、`fallback_reason` 与 `align_fallback_to_resize`/`needs_review` 告警，严禁把缩放回退计为高级对齐成功）。
    - 新增 4 项 T07 单元测试：透视独立控制点中位误差 `<= 1.0px`、TPS 独立控制点误差 `<= 1.5px` + `TpsAligner::align` 图像级验收、质量门禁专项测试（空白页/共线/20x拉伸/翻转/越界无重叠/低内点率及诚实回退报告）、`HomographyAligner` 注入 `RenderEngine` 端到端接线测试。
  - `crates/manga-core/src/lib.rs`：导出全部新增公共类型、函数与对齐器。
  - `crates/manga-core/src/bootstrap.rs`：保持 `align.xfeat_homography` 与 `align.xfeat_tps` 在缺失已验证 `models/xfeat.onnx` 时为 `Unavailable`。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **未验证环境或外部依赖**：
  - 真实 `models/xfeat.onnx` 权重未提供，端到端真实 XFeat 推理待验。
  - `cargo test --workspace --locked` 实时执行结果待本机 PowerShell 补跑。

### 第二轮（T04–T07）阶段交付总结

- **T04 模型注册表与会话管理**：完成 `ports`、`adapters/onnx`（`SessionManager` 复用与契约校验）与 `bootstrap` 能力注册表。
- **T05 统一渲染与分层数据**：完成 `application/render.rs` 唯一 `RenderEngine`，修复分层出口未融合 `top` 与精确 `SoftAlpha` 公式。
- **T06 可替换的页面匹配**：完成向量提取/相似度/双级目标分配/复核策略解耦与 GUI 零推理阈值重算。
- **T07 接通真实对齐**：完成特征提取/MNN 匹配/几何与质量门禁/`HomographyAligner`/`TpsAligner` 解耦与 `RenderEngine` 接线（真实 `xfeat.onnx` 推理因缺权重保持禁用待验）。
- **下一项任务**：第三轮 **T08（统一导出接口）**。

## T08 · 统一导出接口

- **任务编号及状态**：T08 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T07 完成状态。`Cargo.toml`、`Cargo.lock`、`psd_writer.rs` 与 `repro_t09_psd_layer_info_structure_valid` 的 `#[ignore]` 均未修改。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/adapters/export.rs`（并在 `adapters/mod.rs` 和 `lib.rs` 导出）：
    - 共用安全写入/提交原语：同卷任务专属临时文件/目录（`.tmp_<job_id>_<nonce>_<name>`）、RAII `TempPathGuard`（仅清理本任务临时路径）、写后读回校验与 `ConflictPolicy` 提交（`FailOnConflict` 返回 `ErrorCode::OutputConflict` 不破坏旧文件、`SaveNewVersion` 生成 `_v2`/`_v3`、`Overwrite` 通过同卷备份原子替换）。
    - `ImageExporter`（`export.image`）：仅取 `layers.flattened`，默认阻止 `mask.blank_project`（全黑蒙版）误导出纯底图；PNG 读回逐像素完全一致，JPEG/WebP 读回校验格式与宽高。
    - `LayeredDirExporter`（`export.layered_dir`）：严格写入未融合 `top.png`、`base.png`、可选 `mask.png`、`preview.png` 及纯标准库转义生成的 `manifest.json`（含 `page_id`、`output_files`、`stage_reports`、`poisson_non_reconstructible_by_alpha` 提示），并提供 `resolve_layered_dir_base_image` 兼容读取旧版 `bg.png`。
    - `NativePsdExporter`（`export.native_psd`）：将未融合图层写入同卷临时 `.psd`，读回校验 `"8BPS"` 魔数与最小文件头参数后提交。
    - `PhotoshopExporter`（`export.photoshop`）：使用进程级 `Mutex<()>` 强制串行调用外部 Photoshop COM，支持可注入 `PsBridgeFn` 便于隔离测试；临时目录仅在任务结束或失败时自行清理。
  - `crates/manga-core/src/ps_bridge.rs`：ExtendScript 主体包裹 `try { ... } finally { ... }`，确保失败时仅关闭本脚本打开的 `maskDoc`/`doc`，不触碰用户已有打开文档。
  - `crates/manga-core/src/bootstrap.rs`：新增 `CapabilityRegistry::build_exporter(&self, config: &ConfigV2) -> Result<Box<dyn Exporter>, EngineError>`。
  - `crates/manga-core/src/composite.rs`：新增 `process_batch_with_manifests`，`process_batch` 统一通过 4 个 `Exporter` 执行导出并移除分散写盘分支；更新单测校验 `base.png`、`top.png`、`preview.png`、`manifest.json` 与 `resolve_layered_dir_base_image`。
  - 新增单元测试（`adapters/export.rs`）：PNG 逐像素一致与 JPEG/WebP 解码误差、空白蒙版拦截、分层目录未融合 `top.png` 与 `bg.png` 兼容与 Poisson 提示、`FailOnConflict`/`SaveNewVersion`/重试不留临时文件、`PhotoshopExporter` 失败临时目录隔离清理。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果待本机 PowerShell 补跑（当前安全模式未开放 `cargo test` 预设）。
  - Photoshop 实机 COM 导出与 PSD 内部结构修复（留给 T09）。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T08 生成的快照。
  - 下一项任务：**T09（修复 PSD 并验证可编辑性）**。

## T09 · 修复 PSD 并验证可编辑性

- **任务编号及状态**：T09 — 解析验证通过，PS 待验（已完成代码修复、`inspect_psd_bytes` 纯 Rust 自检器、`NativePsdExporter` 深度校验与全部 7 项 `baseline_regressions` 解锁/补充测试；`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T08 完成状态。`Cargo.toml` 与 `Cargo.lock` 未修改。
- **本次复现与失败原因**：
  1. `crates/manga-core/src/psd_writer.rs` 此前在 `layer_info_buf` 开头重复写入 `records_buf.len()` 4 字节前缀，导致外部 PSD 解析器读出 `layer_count = 0` / 长度错位。
  2. Layer 1 的 Layer Mask Data 缺少末尾 2 字节 `padding`（仅 18 字节而非标准 20 字节）。
  3. 隐藏辅助层（Layer 2）误将 `top_planes` 作为像素数据而非 `mask` 灰度复制到 RGB 三通道。
  4. 缺少 `8BIM` + `luni` Unicode 图层名块，ASCII Pascal 名直接写入中文字符。
  5. `NativePsdExporter` 此前仅校验 `"8BPS"` 文件头魔数，未校验真实图层数、蒙版通道与像素完整性。
- **改动文件和公开接口变化**：
  - `crates/manga-core/src/psd_writer.rs` & `crates/manga-core/src/lib.rs`：
    - 移除 `layer_info_buf` 内重复的 4 字节长度前缀，`layer_and_mask_len = 4 + layer_info_len + 4`（偶数对齐仅写一次），补齐 Global Layer Mask Info `0u32`。
    - 规范化 Layer Mask Data 为标准 20 字节（rect + `default_color=0` + `flags=0` + `padding=0u16`）。
    - Layer 1 存储原始未融合 `top` RGB + 可选 `-2` 蒙版通道；Layer 2 仅在 `mask.is_some()` 时写入，`flags=0x02`（隐藏），RGB 像素源自 `mask` 灰度复制。
    - 写入 ASCII Pascal 图层名（`"Background"` / `"Top"` / `"MaskRef"`，4 字节对齐）与 `8BIM` + `luni` UTF-16BE Unicode 图层名块（`"背景图层"` / `"上层图层"` / `"mask"`）。
    - 合成预览改用精确整数 SoftAlpha 公式 `((b*(255-m)+t*m+127)/255)`，新增 `write_layered_psd_with_preview` 与公开纯 Rust 自检解析器 `inspect_psd_bytes`（返回 `PsdInspection` / `PsdInspectedLayer`）。
  - `crates/manga-core/src/adapters/export.rs`：`NativePsdExporter` 写完临时 `.psd` 后改为调用 `verify_psd_structure_and_pixels`（底层基于 `inspect_psd_bytes`）校验尺寸、图层数、可见性、通道 ID、原始 RGB 与 `-2` 蒙版像素；自检失败拒绝提交。
  - `crates/manga-core/tests/baseline_regressions.rs`：移除 `repro_t09_psd_layer_info_structure_valid` 的 `#[ignore]` 并补全对图层名、可见性、`channel_ids`（含 `-2`）、`has_mask_data` 的断言；新增 5 组可编辑性测试（无蒙版 2 图层、空白全黑蒙版 3 图层、128 半透明误差 <= 1、`33x27` 奇数宽对齐无截断、彩色多通道无串色与隐藏 `mask` 层）。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果待本机 PowerShell 补跑（当前安全模式未开放 `cargo test` 预设）。
  - Photoshop 实机交互测试（隐藏上层、禁用蒙版、刷白/刷黑、撤销、另存并重开）未在本机执行，实测状态标注为 **「解析验证通过，PS 待验」**，继续保留分层目录出口。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T09 生成的快照。
  - 下一项任务：**T10（GUI 与批次状态）**。

## T10 · GUI 与批次状态

- **任务编号及状态**：T10 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T09 完成状态。`Cargo.toml`、`Cargo.lock` 均未修改。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/application/batch.rs`（并在 `application/mod.rs` 与 `lib.rs` 导出）：
    - 完整批次状态机 `BatchLifecycleState`（`Idle | Queued | Running | Pausing | Paused | Cancelling | Cancelled | Completed | PartialFailed | Failed`），实现 `transition()` 严格转换表（禁止跳过 `Cancelling` 直接谎报 `Cancelled`，禁止非法终态回退）及 `label_zh()` / `is_terminal()` / `is_active()`。
    - 断点持久化记录 `PersistedJobRecord` / `PersistedPageEntry`：采用纯标准库 JSON 序列化/反序列化（零新增 Cargo 依赖）与同卷临时文件原子替换（`save_persisted_job_record` / `load_persisted_job_record`），每页完成/失败立即持久化。
    - 恢复判定 `filter_pages_for_resume(plan, persisted) -> ResumeSplit`：核对 `algorithm_signature`、`input_fingerprint`、`outcome.status == Succeeded` 以及 `output_paths` 磁盘真实存在，仅跳过已验证成功页。
    - 单页错误分类 `is_fatal_batch_error`（`MissingModel` / `InvalidShape` / `InvalidConfig` 判定为整批致命错误立即停批进入 `Failed`；`Io` / `AlignmentFailed` / `OutputConflict` 等记录 `Failed(retryable=true)` 继续至 `PartialFailed`）。
    - 重试筛选 `select_failed_pages_for_retry` 与可恢复执行器 `execute_resumable_batch`。
  - `crates/manga-gui/src/state.rs`：
    - 引入严格单调递增序号 `active_job_id: u64` 与 `preview_seq: u64`；`WorkerEvent` 全部批次与预览/错误消息携带对应序号，`poll_channels()` 严格丢弃过期消息。
    - 接入 `BatchLifecycleState`、`pause_flag`、`page_outcomes: BTreeMap<usize, PageOutcome>`、`page_reports: BTreeMap<usize, Vec<StageReport>>`，新增 `pause_batch_job`、`resume_paused_job`、`cancel_active_job`、`retry_failed_pages`、`failed_page_count`、`capability_unavailable_warnings`。
  - 最小视图接入（保持去 AI 味现有布局不变）：
    - `crates/manga-gui/src/app.rs`：调用 `poll_channels()`，状态栏展示真实 `batch_lifecycle.label_zh()`，并按状态提供「暂停 / 继续 / 停止 / 仅重试失败页」操作。
    - `crates/manga-gui/src/views/match_list.rs`：失败行展示失败徽章与真实失败原因，顶栏在存在失败页时提供「仅重试失败页」按钮。
    - `crates/manga-gui/src/views/candidate_drawer.rs`：通过 `state.capability_unavailable_warnings()` 从 `CapabilityRegistry` 展示能力禁用原因。
    - `crates/manga-gui/src/views/preview_modal.rs`：顶部展示来自 `StageReport` 的实际算法与设备摘要。
  - 新增确定性单元测试：
    - `application/batch.rs`：`test_t10_batch_lifecycle_transitions`、`test_t10_third_page_failure_and_retry_only_failed`、`test_t10_resume_after_interrupt_skips_verified_and_reruns_changed`、`test_t10_fatal_missing_model_stops_batch_immediately`。
    - `state.rs`：`test_t10_fast_preview_switch_drops_stale_seq`、`test_t10_cancel_and_restart_drops_stale_job_events`。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果待本机 PowerShell 补跑（当前安全模式未开放 `cargo test` 预设）。
  - GPUI 实机窗口渲染与交互人工核对。

### 第三轮（T08–T10）阶段交付总结

- **T08 统一导出接口**：拆分 `ImageExporter`、`LayeredDirExporter`、`NativePsdExporter`、`PhotoshopExporter`，统一同卷临时文件写后校验与不覆盖提交语义，PS 适配器串行化并隔离用户文档。
- **T09 修复 PSD 并验证可编辑性**：修复 `psd_writer.rs` 重复长度前缀、Mask Data 20 字节对齐、隐藏 `mask` 层像素来源与 Unicode 图层名块；新增纯 Rust `inspect_psd_bytes` 深度校验（解析验证通过，PS 实机待验）。
- **T10 GUI 与批次状态**：建立 `BatchLifecycleState` 严格状态机、纯 std 原子断点持久化、恢复跳过已验证页、错误分类停批与仅重试失败页；GUI 接入 `active_job_id`/`preview_seq` 过期过滤与视图状态/报告展示。
- **下一项任务**：第四轮 **T11（特征缓存与资源控制）**。

## T11 · 特征缓存与资源控制

- **任务编号及状态**：T11 — 已完成代码改动（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 待本机 PowerShell 补跑，当前安全模式未开放 `cargo test` 预设）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T10 完成状态。`Cargo.toml`、`Cargo.lock` 均未修改（纯标准库实现，未引入额外 C 依赖）。
- **改动文件和公开接口变化**：
  - 新增 `crates/manga-core/src/adapters/cache.rs`（并在 `adapters/mod.rs`、`lib.rs` 导出）：
    - `FeatureCacheKey { content_fingerprint, region, model_id, model_version, preprocess_version }`、`FeatureCacheConfig { cache_dir, max_bytes }`、`CacheMetrics { hits, misses, corrupted, extract_invocations }`、`CacheLookup`、`FeatureCacheStore`、`CachedFeatureExtractor`。
    - 纯标准库带校验和二进制磁盘缓存（头部 `MFC1` 魔数、版本号、key 摘要、向量长度、FNV-1a 64 位校验和与 `f32` 小端向量数据），写入采用 `File::create` + `write_all` + `sync_all` 同卷临时文件原子替换；读出严格校验魔数、长度、校验和与全有限值，损坏条目自动清理并标记 miss/corrupted 触发重算；超 `max_bytes` 配额按 LRU（内存访问序 + 修改时间）自动驱逐 `.fvec` 条目，`cleanup()` 严格仅清理缓存目录自身条目。
    - `CachedFeatureExtractor` 实现 `ports::FeatureExtractor`，仅对 miss 页调用底层 `inner.extract(&missed_pages, ctx)`，回填缓存并按原顺序返回完整 `Vec<Embedding>`。
  - 升级 `crates/manga-gui/src/thumbs.rs`：`ThumbCache` 升级为同时受 `max_bytes`（默认 `64 MiB`）与 `max_entries` 约束的真实 LRU，新增 `with_limits`、`get_or_request`、`insert_with_bytes`、`total_bytes`、`entry_count`、`clear`。
  - 新增 `crates/manga-core/src/application/pipeline.rs`（并在 `application/mod.rs`、`lib.rs` 导出）：
    - `PipelineBudget { decode_queue_cap, save_queue_cap, max_in_flight_pixels }`、`PipelinePageItem`、`PipelinePageResult<T>`、`PipelineStats`、`run_serial_pipeline`、`run_bounded_pipeline`。
    - 使用 `std::sync::mpsc::sync_channel` + `PixelBudget`（`Mutex<u64> + Condvar`，单页自身超大时允许独占 1 页）+ `std::thread::scope` 实现三段式有界并发流水线（解码队列 → 单推理 Worker → 保存队列），结果严格按原始 `index` 排序归并。
  - 最小接入 `crates/manga-gui/src/state.rs`：`run_match_job` 使用 `CachedFeatureExtractor` 包装 `ResNet50FeatureExtractor`（缓存目录位于应用本地缓存目录 `feature_cache/`，与用户输入/输出目录隔离），并在状态栏展示 `缓存命中 {hits}/{total}`。
  - 新增单元测试：
    - `adapters/cache.rs`：`test_t11_cache_hit_and_single_page_invalidation`、`test_t11_corrupted_cache_entry_recovers_cleanly`、`test_t11_quota_eviction_and_isolation`。
    - `manga-gui/src/thumbs.rs`：`test_t11_thumb_cache_byte_budget_lru_eviction`。
    - `application/pipeline.rs`：`test_t11_bounded_pipeline_matches_serial_and_respects_pixel_budget`、`test_t11_bounded_pipeline_strictly_caps_normal_pages`。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning（详见本次提交验证输出）。
  - 待本机 PowerShell 执行：`cargo test --workspace --locked`
- **性能与指标说明**：
  - 本次未在真实漫画样本与 GPU 环境下运行端到端基准测试，不编造加速倍数；流水线与缓存已内置 `elapsed_ms`、`peak_in_flight_pixels` 与 `CacheMetrics` 字段，供本机实测冷启动/热缓存/整本处理耗时与峰值内存。
- **未验证环境或外部依赖**：
  - `cargo test --workspace --locked` 实时执行结果待本机 PowerShell 补跑（当前安全模式未开放 `cargo test` 预设）。
  - 100+ 页大图真实峰值内存/显存与 DirectML GPU 端到端基准待本机实测。
- **回滚方法和下一项任务**：
  - 回滚方法：使用 Gemlatch `rollback_last` 恢复本任务 T11 生成的快照。
  - 下一项任务：**T12（发布与旧版迁移）**。

## T12 · 发布与旧版迁移

- **任务编号及状态**：T12 — 已完成代码与发布资产编写（`safe_patch` 自动 `cargo_check` 0 error / 0 warning；完整 `cargo test --workspace --locked` 与 `scripts/package_release.ps1` 待本机 PowerShell 执行）
- **基线版本或本地快照**：无 Git 仓库；基于 T00–T11 完成状态。`Cargo.toml`、`Cargo.lock` 与上一级目录 `..\start.bat` 均未修改。
- **改动文件和公开接口变化**：
  - 新增 `start-rust.bat`：`chcp 65001 >nul`，优先查找同级 `manga-remaker-ui.exe` 或 `target\release\manga-remaker-ui.exe`，以正确工作目录启动；缺失时给出清晰中文提示并 `pause`，不静默闪退。
  - 新增 `docs/config.example.v2.json`：合法可被 `ConfigV2` 反序列化且通过 `ConfigV2::validate()` 的完整 v2 配置示例（无未知字段），默认仅启用已验证离线能力（`matcher.resnet50`、`align.direct_resize`、`mask.bubble_unet`、`blend.soft_alpha`、`export.layered_dir`），关闭未验证高级模型，CPU 回退安全默认，输出路径独立于输入树。
  - 新增 `docs/RELEASE_NOTES.md`：区分已验证基础离线能力与尚未验证/默认禁用的高级能力（DINOv2、XFeat 真实权重、ComicTextDetector、MangaJaNai、DirectML GPU 实机基准、Photoshop 实机交互测试）；记录模型大小、SHA256 前缀与许可核对说明；写明旧版 `RemakeConfig` → `ConfigV2` 迁移说明、排障指南（中文路径、启动目录、CPU 回退、PSD 异常切换分层目录）与回退旧版 `..\start.bat` 方法。
  - 新增 `scripts/package_release.ps1`：白名单收集主程序、两个已验证模型、`start-rust.bat`、`docs\RELEASE_NOTES.md`、`docs\config.example.v2.json` 到 `dist\manga-remaker-ui\` 并生成 `SHA256SUMS.txt`；严格排除 `target\` 其余文件、Python 环境、`temp_*`、`.snapshots\`、`.mcp-trash\` 和用户漫画数据；支持 `-SkipBuild`。
  - 更新 `crates/manga-gui/src/state.rs`：新增回归测试 `test_t12_release_example_config_and_cwd_independent_model_resolution`，验证示例配置解析/校验/无未知字段以及在 `%TEMP%` 启动工作目录下 `resolve_model_path` 仍可正确解析两个已验证模型。
- **实际运行命令、退出码、通过数、失败数**：
  - `safe_patch` 自动校验 `cargo_check`：退出码 0，0 error，0 warning。
  - 待本机 PowerShell 执行：
    - `cargo test --workspace --locked`
    - `cargo build --release --locked`
    - `.\scripts\package_release.ps1 -SkipBuild`
- **未验证环境或外部依赖**：
  - 无开发环境的干净机器实机启动验收
  - DirectML GPU 实机基准与 Photoshop 实机交互测试
  - 可选模型真实权重（DINOv2 / XFeat / ComicTextDetector / MangaJaNai）
- **回滚方法**：
  - 使用 Gemlatch `rollback_last` 恢复本任务 T12 生成的快照；旧版 Python 入口 `..\start.bat` 始终原样保留。

### 第四轮（T11–T12）阶段交付总结

- **T11 特征缓存与资源控制**：完成纯 std 带校验和二进制 LRU 特征缓存、`ThumbCache` 按字节 LRU、三段式有界并发流水线，以及 GUI 零推理阈值重算缓存接入。
- **T12 发布与旧版迁移**：完成独立启动脚本 `start-rust.bat`、合法 v2 示例配置 `docs/config.example.v2.json`、发布与迁移说明 `docs/RELEASE_NOTES.md`、白名单打包脚本 `scripts/package_release.ps1`（含 `SHA256SUMS.txt` 与 `-SkipBuild`）及 CWD 无关模型解析/示例配置回归测试。
- **待本机验收命令**：`cargo test --workspace --locked`、`cargo build --release --locked`、`.\scripts\package_release.ps1 -SkipBuild`。
- **下一项任务**：按实际需要进入 **T13（可选算法扩展）**，优先按实测失败类型逐个接入并验证可选模型或 GPU/PS 实机验收。


---

## 2026-12-24：Koharu HighRes + RoMa V2 最终修复与正式发布验收

- **变更范围**：
  - **模型完整性与路径统一**（`crates/manga-core/src/adapters/onnx.rs`、`crates/manga-core/src/layout_worker.rs`、`crates/manga-core/src/bootstrap.rs`、`crates/manga-gui/src/state.rs`、`scripts/koharu_layout.py`）：
    - `verify_weight()` 与 `koharu_layout.py` 统一采用小写十六进制 SHA-256 比对，并补充全量模型预期字节大小校验；缺失或损坏时明确报告模型名与具体原因。
    - `resolve_model_path()` 统一搜索 `<user_models_dir>` → `<exe_dir>/models/` → `<user_config_dir>/manga-remaker/models/`（仅 dev/test 回退工作区 `models/`）。
    - 移除 `layout_worker.rs` 硬编码本机 Python 路径，改为 `MANGA_LAYOUT_PYTHON` → `<exe_dir>/python|venv` → `CONDA_PREFIX` → `PATH`。
    - `MASK_HYBRID_TEXT_BUBBLE` 强制同时校验 `ctd.onnx` 与 `bubble_unet.onnx`，禁止单模型静默降级；`unavailable_capability_warnings()` 接入 `CapabilityRegistry` 与 `koharu.safetensors`/`roma.pt` 校验。
  - **五层 PSD 导出与架构解耦**（`crates/manga-core/src/psd_writer.rs`、`crates/manga-core/src/adapters/export.rs`、`crates/manga-core/src/overlay_quality.rs`、`crates/manga-gui/src/state.rs`）：
    - `psd_writer.rs` 与 `NativePsdExporter` 完全不依赖模型路径，仅消费图层数据与蒙版。
    - `write_review_psd` 升级为严格五层结构（自底向上：`高清原图`[开]、`汉化覆盖蒙版`[开, opacity=0 含完整黑白 RGB 与 `-2` 蒙版]、`汉化覆盖层`[开, 含可编辑 `-2` 蒙版]、`检测参考`[关]、`异常标记`[关]），异常标记层统一复用 `overlay_quality::audit_issue_mask`。
  - **直接覆盖逐像素来源验证**（`crates/manga-core/src/application/render.rs`）：
    - 收紧 `highres` 二值蒙版钳位，新增 `direct_overlay_preserves_pixel_provenance_and_marks_poor_alignment` 验证每个输出像素严格来自原图或对齐后的汉化图（零第三方生成像素），对齐失败时清零蒙版并标记异常。
  - **统一正式发布与启动入口**（`start-rust.bat`、`scripts/package_release.ps1`）：
    - 统一发布目录为 `dist/manga-remaker-ui/`，旧目录已备份至 `dist/manga-remaker-ui-backup-20261224134229106/`；修复 `package_release.ps1` UTF-8 BOM 兼容 PowerShell 5.1。
- **验证结果**：
  - `cargo test --workspace`：**135 passed, 0 failed, 3 ignored**（含 `manga-core` 100 + 12 + 1 与 `manga-remaker-ui` 22）。
  - `cargo check --workspace --all-targets`：通过（0 errors）。
  - Release 打包与自检：`cargo build --release --locked` 通过，`dist/manga-remaker-ui/` 共打包 177 个文件 + 9 个核心模型（不含 `lama.onnx`）+ `DirectML.dll` + `SHA256SUMS.txt`；`start-rust.bat --check-models` 全部通过（含 `koharu.safetensors`、`roma.pt`）；从 `start-rust.bat` 实测启动 `manga-remaker-ui.exe` 成功。
  - Release 专项测试：`psd_writer`（2/2）、`native_psd_exporter_five_layers_without_models`（1/1）、`direct_overlay_preserves_pixel_provenance_and_marks_poor_alignment`（1/1）、`test_verify_weight_against_cases`（1/1）全部通过。
- **待人工实机项**：Photoshop 实机打开五层 PSD 并用黑白画笔涂抹 `汉化覆盖层` 蒙版；以及真实漫画样本的本地画质人工复核。
- **版本控制状态**：`manga-remake-rs/` 已于 2026-12-24 初始化为 Git 仓库（首个基线提交 `443c6c0`，历史 T00–T12 中“无 Git 仓库”的描述为历史快照记录）；根目录 `D:\manga-remake` 亦已建立独立 Git 仓库管理旧 Python 版与启动脚本。

## 2026-12-24 晚间收尾与默认直覆修复

- **修复全新安装未真正进入 Koharu 高清直覆的 bug**：`crates/manga-gui/src/state.rs` 的 `AppState::load_or_default()` 在加载设置前后补充强制 `state.config.segment_model = SegmentModel::HybridTextBubble;`，并新增单测 `test_default_state_enables_koharu_direct_overlay` 验证 `cfg_v2.mask.koharu_layout == true && cfg_v2.mask.model_id == "mask.hybrid_text_bubble"`。
- **清理中断的半成品候选目录**：删除 `dist/candidate-20261224215902329/`，保持 `dist/` 仅包含正式发布目录 `dist/manga-remaker-ui/`。
- **同步更新发布文档**：更新 `docs/RELEASE_NOTES.md` 与 `docs/PROGRESS.md`，反映最新的三页签 UI、128px 瓦片内置编辑器、`mrp` / `psd` / `分层包` 导出模式及默认直覆行为。

## 2026-12-24 深夜：结构拆分去屎山化与交互打磨

- **Phase 1A–4 结构重构**（`9371f75`–`da57b4b`）：
  - 移除废弃代码（`preview_modal.rs`、`ps_bridge.rs`、`OutputMode::PhotoshopCompat` 及冗余参数抽屉），保留旧 JSON 向 `NativePsd` 的兼容迁移。
  - GUI 拆分：`ui/{mod,theme,scrollbar,controls,anim}.rs`、`views/editor/{mod,toolbar,canvas,queue}.rs`、`state/{mod,settings,matching,editor_actions,batch_jobs,events,tests}.rs`。
  - Core 拆分：`adapters/export/`、`application/render/`、`align/`；加固 `settings.json` 原子写入与文件夹选择器去重。
- **滚动条体验优化**（`85d396d`、`78e1823`、`7c2617f`）：修复移出轨道粘连拖动；加粗至 `16px/10px`；拖动期间 `16ms` 节流并暂停飞过页的后台缩略图解码；改为仅按住拖动时高亮。
- **缩放割裂根治**（`3dd8692`）：静态/缩放/悬停改渲染单张完整合成图（`EditorSession.out_image` / `mask_image`），仅在涂抹时以精确浮点坐标叠加 1~4 块脏瓦片，彻底消除 175%/231% 等非整数缩放下的黑线与错位割裂。
- **原生 VSync 动画与设置微交互**（`3dd8692`、`b42645a`、`7c2617f`、`83948ec`）：
  - 侧边栏胶囊与设置底线改用近临界阻尼滑入（`stiffness=900, damping=57`，无抖动），由 `window.request_animation_frame()` 跟随显示器刷新率逐帧驱动（空载 0% CPU）。
  - 下拉菜单固定宽 `168px` 与触发框严格对齐，展开采用 `ease_out_cubic`（`160ms`）。
  - 设置提示仅在悬停**设置名称文字**上触发，等待 `0.5s` 后原地纯渐变淡入（`240ms`）。
- **文档与配置默认值收敛**：收敛 `apply_product_defaults(&mut state.config)` 单点调用；更新 `docs/config.example.v2.json` 与对应回归测试至当前产品默认（`align.xfeat_homography` + `mask.hybrid_text_bubble` + `koharu_layout: true` + `roma_refine: true` + `export.image`）。

## 2026-12-26：核心重构、算法升级、去普通模式与编辑器交互增强

- **核心稳定与模块化重构**：抽出 `blend.rs` 与 `scripts/models_manifest.json`，完成渲染阶段拆分、`batch_jobs` 与 `RuntimeHandles` 解耦，并引入 VRAM 感知 CUDA 常驻与 OOM 自动降级机制。
- **蒙版与对齐算法升级**：修复小气泡残边、心形孔洞与突刺笔画；RoMa V2 升级为 Tier-1 全局 RANSAC 单应 + Tier-2 分格仿射，并增加气泡外位移不变画稿误识过滤。
- **彻底移除旧普通模式与废弃模块**：清理旧普通模式管线、7 个废弃模块及 `imageproc` 依赖；保留老配置向后兼容迁移（`ResNetUNet`/`ComicTextDetector`→`HybridTextBubble`、`Poisson`→`SoftAlpha`、`enhance` 块静默忽略），旧权重 `bubble_unet.onnx` / `mangajanai_x2.onnx` 已可移除。
- **编辑器交互升级**：支持最高 1600% 鼠标指针锚定缩放，以及「不透明度」0–100% 淡化对比滑条（成图/蒙版与双图左侧顶图联动淡化，非成图时置灰禁用）。
- **macOS 路径与下载链路加固**：独立 `resolve_layout_script()`、显式模型环境变量、下载失败原因展示与 `.part` 隔离；同步补齐打包脚本与 Release 工作流中的 `scripts/models_manifest.json` 及文档/示例配置。
- **最新测试基线**：154 Rust tests + 17 Python policy tests 全通，`cargo clippy --workspace --all-targets -- -D warnings` 0 警告通过。
