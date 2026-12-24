# Manga Remake — 交接审计报告（HANDOVER_AUDIT）

- **审计时间**：2026-12-24
- **工作区路径**：`D:\manga-remake`（Rust 工作区位于 `D:\manga-remake\manga-remake-rs`）
- **审计方式**：只读代码侦察（GemLatch `recon`）+ 本地模型文件字节数与 SHA-256 实测

---

## 一、Git 状态与版本回溯现状

- **Git 状态**：`D:\manga-remake` 与 `D:\manga-remake\manga-remake-rs` 均**非 Git 仓库**（`git diff` 返回 exit 129：`Not a git repository`）。
- **现有快照**：版本回溯依赖 `manga-remake-rs/.snapshots/`（共 11 个快照目录，最新为 `repair-20261223235257`）。
- **最近修改文件**：
  - `crates/manga-core/src/application/render.rs`
  - `crates/manga-gui/src/views/candidate_drawer.rs`
  - `crates/manga-gui/src/state.rs`
  - `crates/manga-gui/src/views/match_list.rs`
  - `scripts/package_release.ps1`

---

## 二、Koharu HighRes、RoMa V2 与直接覆盖调用链核实

| 项目 | 核实状态 | 实际位置与发现 |
|---|---|---|
| Koharu Layout HighRes | 已真实接入（非 stub） | `render.rs:L253, L522-536` → `layout_worker.rs:L24-96` → `scripts/koharu_layout.py:L21-70`（`RFDETRSeg2XLargeConfig`, 1920 分辨率, `koharu.safetensors`）。 |
| RoMa V2 局部精配 | 已真实接入（非 stub） | `scripts/koharu_layout.py:L128-183` 加载 `RoMaV2` + 本地 `dinov3_vitl16` + `roma.pt`，仅在非文字区域按分镜计算中位平移并校验 MAE 改善后更新。 |
| 双图文字检测 | 已接入 | `render.rs:L454-487` 调用 `ctd.predict_dual`；Koharu 侧同时对 `base` 与 `top` 分别推理。 |
| 多尺度补检 | 已接入 | `segment.rs:L201-204` 在 `koharu_layout && max(w,h) > 1024` 时整页 + `1024/192` 分块推理并取并集。 |
| 自动质量检查 | 已接入 | `render.rs:L778-783` → `overlay_quality.rs:L28-117` 检测 `overlay.source_left` 与 `overlay.translation_missing`。 |
| 直接覆盖模式 | 基本达标，有 1 处细节待收紧 | `render.rs:L608-652` 跳过增强，`L766` 跳过收缩羽化，`L779` 二值化，`L797` 跳过 Poisson 走 `blend_soft_alpha_exact`（像素仅来自 `base` 或 `processed_top`），无 `lama.onnx` 调用。但 `L705-763` 的 `preserve_shared_lineart_and_borders` 未排除 `highres` 分支。 |
| 对齐失败保护 | 已接入 | `render.rs:L297-348, L537-540`：`mae_after > 32.0` 标记 `Poor`、`WARN_ALIGN_NEEDS_REVIEW`，`highres` 下跳过 Koharu 并将蒙版置 0 保留原图。 |

### 调用链发现的问题

1. **硬编码开发者本机路径**：`crates/manga-core/src/layout_worker.rs:L36-38` 在未设置 `MANGA_LAYOUT_PYTHON` 时硬编码回退至 `D:\Anaconda\envs\manga-env\python.exe`。
2. **能力注册缺失 Koharu/RoMa 预检**：`bootstrap.rs:L441-523` 未将 `koharu.safetensors`、`roma.pt` 纳入 `CapabilityRegistry` 预检。

---

## 三、模型文件与 SHA-256 完整性实测

### 3.1 工作区 `manga-remake-rs/models/` 实测结果

| 模型文件 | 字节大小 | 大小 (MB) | 实测 SHA-256（小写） | `scripts/models.sha256` 匹配 |
|---|---:|---:|---|---|
| `bubble_unet.onnx` | 98,046,991 | 93.50 | `5ba4f1b6856e73e04ae40256f6a1d53f66f8ea7c80441e810c6b54f6f941d13a` | 一致（配置为大写） |
| `ctd.onnx` | 94,669,756 | 90.28 | `1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f` | 一致（配置为大写） |
| `dinov2_vits14.onnx` | 88,513,997 | 84.41 | `6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18` | 一致（配置为大写） |
| `koharu.safetensors` | 186,458,372 | 177.82 | `03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255` | 一致（配置为小写） |
| `lama.onnx` | 207,482,655 | 197.87 | `107c8306ac1d27c83638d6535846986542dfe2707f1498b1ac9be25b4a963864` | 一致（配置为大写，主流程不使用） |
| `mangajanai_x2.onnx` | 67,191,396 | 64.08 | `1d4becf9357b7f80568f48cd96d63aa120e5ca43964d8132820ae198ba725656` | 一致（配置为大写） |
| `matcher_resnet50.onnx` | 93,950,654 | 89.60 | `5a3b21b18feffe13ab2e939c16eae694236e9699e64046f3ea606ee017214bdb` | 一致（配置为大写） |
| `roma.pt` | 1,095,883,548 | 1,045.12 | `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` | 一致（配置为小写） |
| `xfeat_backbone.onnx` | 187,433 | 0.18 | `86d7d549b380405f208933efb5202e1584d9762f3a72e06e7ed81ca1436972e0` | 一致（配置为大写） |
| `xfeat_backbone.onnx.data` | 2,632,324 | 2.51 | `d4498528d37bf7c737cce9c135f9b0340d828bab7dc808339e50553ac8c1b7d9` | 一致（配置为大写） |

### 3.2 模型校验与路径管理问题

1. **未检查文件大小**：`crates/manga-core/src/adapters/onnx.rs:L169-181` 的 `verify_weight()` 仅做 SHA-256 哈希比对，未校验预期字节大小；且应统一使用小写十六进制比对与输出。
2. **混合模型探测不对称与降级**：`bootstrap.rs:L476-482` 探测 `MASK_HYBRID_TEXT_BUBBLE` 时只要 `ctd.onnx` 存在就代表整个 Hybrid，未同时校验 `bubble_unet.onnx`；`load_hybrid_models`（`bootstrap.rs:L199-259`）缺失单个模型时会降级运行而非明确报错。
3. **GUI 告警未复用校验结果**：`crates/manga-gui/src/state.rs:L2406-2425` 的 `unavailable_capability_warnings()` 仅用 `model_present()` 检查文件存在，未检查 SHA-256 损坏与 `koharu.safetensors`/`roma.pt`。
4. **搜索路径未包含用户配置目录**：`resolve_model_path()`（`onnx.rs:L187-228`）支持 `user_models_dir` 与 `<exe_dir>/models/`，但未自动加入用户配置目录 `<config_dir>/manga-remaker/models/`。

---

## 四、PSD 导出与 GUI 状态问题核实

1. **“混合模型缺失”根因**：`crates/manga-gui/src/state.rs:L3091-3136` 的 `make_test_state()` 刻意指向 `nonexistent_models_dir_test`，导致所有模型能力初始化为 `Unavailable`。`psd_writer.rs` 与 `NativePsdExporter`（`adapters/export.rs:L1049-1120`）本身**不加载、不依赖任何模型**，符合“模型管理器 → 渲染引擎 → 图层数据 → PSD 导出器”的架构。
2. **当前 PSD 仅 4 层，与目标 5 层存在差距**：
   - 现有 `write_review_psd`（`psd_writer.rs:L380-461`）从底到顶为：`背景图层`[开]、`汉化图层`[开，含 `-2` 蒙版]、`检测参考`[关]、`待复核`[关]。
   - 目标 5 层（从顶到底）：`异常标记`[关]、`检测参考`[关]、`汉化覆盖层`[开]、`汉化覆盖蒙版`[开]、`高清原图`[开]。
   - `export.rs:L1088-1092` 生成异常标记层的逻辑使用简单单通道 `|base.G - top.G| > 75`，与 `overlay_quality::audit`（`overlay_quality.rs:L11-15`）口径不一致。

---

## 五、发布目录、启动脚本与测试配置核实

1. **发布目录碎片化**：`manga-remake-rs/dist/` 存在 7 个目录（含未切换的 `candidate-20261224115658929/`、旧 8 模型 `manga-remaker-ui-resize/`、旧 2 模型 `manga-remaker-ui/` 及 4 个 `backup-*` 目录）。
2. **启动脚本指向旧版目录**：`manga-remake-rs/start-rust.bat` 指向 `dist\manga-remaker-ui-resize\manga-remaker-ui.exe`（仍是旧 8 模型无 Koharu/RoMa 版本），与目标统一发布目录 `dist/manga-remaker-ui/` 不一致。
3. **文档滞后**：`manga-remake-rs/docs/PROGRESS.md` 停留在 T12，未记录 Koharu/RoMa/五层 PSD 与本次发布状态。

---

## 六、修复计划

1. **第二阶段（模型完整性与路径统一）**：
   - 在 `onnx.rs` 中统一小写十六进制 SHA-256 比对、加入全部模型预期字节大小校验、补充 `<user_config_dir>/models/` 搜索路径、明确报告损坏/缺失的模型名称与原因。
   - 在 `bootstrap.rs` 中修复 `MASK_HYBRID_TEXT_BUBBLE` 必须同时校验 `ctd.onnx` + `bubble_unet.onnx`（禁止静默降级/冒充），并将 `koharu.safetensors` / `roma.pt` 纳入校验与 `state.rs` 告警。
   - 移除 `layout_worker.rs` 对开发者本机绝对路径的硬编码默认依赖。
2. **第三阶段（PSD 五层导出修复）**：
   - 升级 `write_review_psd` 与 `NativePsdExporter` 为严格 5 层结构（从顶到底：`异常标记`[关]、`检测参考`[关]、`汉化覆盖层`[开，含可编辑 `-2` 蒙版]、`汉化覆盖蒙版`[开，opacity=0 不遮挡原图且 RGB 携带完整黑白蒙版]、`高清原图`[开]）。
   - 统一异常标记层与 `overlay_quality::audit` 的口径；补充完整 PSD 解析与像素合成回归测试。
3. **第四阶段（直接覆盖算法验证）**：
   - 核实并固化直接覆盖模式逐像素来源测试（每个输出像素只能来自 `base` 或对齐后的 `processed_top`，无第三方生成像素），收紧 `highres` 蒙版边界与对齐失败保护。
4. **第五阶段（回归测试与 Release 构建）**：
   - 运行 `cargo test --workspace`、`cargo check --workspace --all-targets`、Release 构建与真实模型/样本测试。
5. **第六阶段（统一正式发布）**：
   - 统一发布目录为 `dist/manga-remaker-ui/`，统一入口为 `start-rust.bat`，备份旧目录，更新 `scripts/package_release.ps1`、实际启动验证与合成样本 PSD 导出，更新 `docs/PROGRESS.md` 与本审计报告。


---

## 七、修复完成与最终验收记录（2026-12-24）

| 阶段 | 状态 | 实测结果 |
|---|---|---|
| 第一阶段：代码与模型审计 | 已完成 | 已生成本报告并实测 `models/` 10 个模型字节数与 SHA-256。 |
| 第二阶段：模型完整性与路径统一 | 已完成 | `onnx.rs`、`koharu_layout.py`、`layout_worker.rs`、`bootstrap.rs`、`state.rs` 已修复；`test_verify_weight_against_cases` 通过。 |
| 第三阶段：五层 PSD 导出修复 | 已完成 | `psd_writer.rs`、`export.rs`、`overlay_quality.rs`、`state.rs` 已升级为标准五层；独立 PSD 解析测试与无模型导出测试全部通过。 |
| 第四阶段：直接覆盖算法验证 | 已完成 | `direct_overlay_preserves_pixel_provenance_and_marks_poor_alignment` 通过，确认零第三方像素与对齐失败保护。 |
| 第五阶段：全工作区回归测试 | 已完成 | `cargo test --workspace` **135 passed / 0 failed / 3 ignored**；`cargo check --workspace --all-targets` 通过。 |
| 第六阶段：正式发布与启动验证 | 已完成 | 统一发布至 `dist/manga-remaker-ui/`（旧版备份于 `dist/manga-remaker-ui-backup-20261224134229106/`），`start-rust.bat --check-models` 与 GUI 启动实测通过。 |

### 遗留项（需人工实机确认）

1. **Photoshop 实机打开与画笔修改验证**：已通过独立 PSD 解析器与像素合成测试验证五层结构、可见性、`-2` 蒙版通道与合成预览一致性；Photoshop 实机打开与黑白画笔交互需在本机安装 Photoshop 后由人工确认（未实机运行前不宣称已实机验证）。
2. **真实漫画本地数值与画质测试**：当前自动化回归覆盖单元测试与合成图片集成测试；真实漫画批量测试（含 Koharu/RoMa V2 真实权重推理）依赖本机 Python 推理环境（通过 `MANGA_LAYOUT_PYTHON` 指定），需结合用户真实漫画目录进行人工抽检。
3. **历史旧发布目录清理**：`dist/` 下仍保留历史 `manga-remaker-ui-resize/` 与 `candidate-20261224115658929/` 及旧备份目录，未自动删除以防影响历史回滚；确认新版稳定后可按需手动清理。
