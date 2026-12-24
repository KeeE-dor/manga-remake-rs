use std::collections::HashSet;
use directories::ProjectDirs;
use crate::editor::{
    BrushStrokeMode, EditorSession, EditorViewMode, DEFAULT_BRUSH_RADIUS, MAX_BRUSH_RADIUS,
    MIN_BRUSH_RADIUS,
};
use flume::{Receiver, Sender};
use image::{GrayImage, Luma, RgbImage};
use manga_core::adapters::{
    ActualDevice, CachedFeatureExtractor, FeatureCacheConfig, FeatureCacheStore, SessionManager,
};
use manga_core::application::{
    is_fatal_batch_error, resolve_page_input_fingerprint, save_persisted_job_record,
    select_failed_pages_for_retry, BatchLifecycleState, PersistedJobRecord, PersistedPageEntry,
};
use manga_core::bootstrap::{probe_capabilities_with_manager, CapabilityRegistry};
use manga_core::composite::{BatchProgress, PageResult};
use manga_core::config::{
    AlignMode, BlendMode, MatcherModel, OutputFormat, OutputMode, RemakeConfig, SegmentModel,
};
use manga_core::domain::{
    ids, migrate_legacy_config, ConfigMigrationReport, ConfigV2, ConflictPolicy, ErrorCode,
    JobPlan, MatchDecision, MatchStatus, PageId, PageOutcome, PageOutcomeStatus, PagePlan,
    warning_requires_review, AlignmentMetrics, AlignmentQualityGrade, PageRecord, RawConfigValue,
    StageReport, WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW, WARN_MASK_EMPTY,
    WARN_MASK_EXCESSIVE_DIFF,
};
use manga_core::matcher::{
    assign_matches, compute_similarity_matrix, decisions_to_match_items, match_by_name,
    match_by_order,
    AssignmentOptions, AssignmentStrategy, MatchItem, MatchProgress, MatchSource, MatchStats,
    ResNet50FeatureExtractor,
};
use manga_core::ports::OutputPlan;
use manga_core::ports::{Embedding, FeatureExtractor, RunContext};
use manga_core::project::{
    load_lightweight_project, output_png_path_for_page, project_path_for_page,
    save_lightweight_project, ProjectMeta,
};
use manga_core::rename::{execute_rename_pages, RenameItem, RenameReport};
use manga_core::split::{scan_pages, PageRef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActiveTab {
    #[serde(alias = "Match", alias = "AutoRemake", alias = "BatchRename")]
    Remake,
    Editor,
    Settings,
    PatchMask,
}

impl Default for ActiveTab {
    fn default() -> Self {
        Self::Remake
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsSection {
    Models,
    Match,
    AlignSegment,
    Enhance,
    ExportRename,
}

impl Default for SettingsSection {
    fn default() -> Self {
        Self::Models
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawerMode {
    Params,
    Candidates,
}

impl Default for DrawerMode {
    fn default() -> Self {
        Self::Params
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchFilter {
    Review,
    Excluded,
    All,
    Matched,
    Unmatched,
}

impl Default for MatchFilter {
    fn default() -> Self {
        Self::All
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThemeMode {
    Dark,
    Light,
}

impl Default for ThemeMode {
    fn default() -> Self {
        Self::Dark
    }
}

#[derive(Debug, Clone)]
pub struct PreviewData {
    pub title: String,
    pub raw_image: Option<Arc<gpui::RenderImage>>,
    pub out_image: Option<Arc<gpui::RenderImage>>,
    pub mask_image: Option<Arc<gpui::RenderImage>>,
    pub width: u32,
    pub height: u32,
    pub warning: Option<String>,
    pub elapsed_ms: u128,
    pub page_reports: Vec<StageReport>,
    pub editor: Option<EditorSession>,
}

struct EditorRenderRequest {
    seq: u64,
    row_idx: usize,
    raw_page: PageRef,
    top_page: Option<PageRef>,
    page_plan: PagePlan,
    cfg_v2: ConfigV2,
    no_mask: bool,
    raw_root: PathBuf,
    prefer_project: bool,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    FolderPicked {
        raw: bool,
        result: Result<Option<PathBuf>, String>,
    },
    RenameOutputFolderPicked(Result<Option<PathBuf>, String>),
    EnvHealthChecked(Result<PathBuf, String>),
    MatchProgress(MatchProgress),
    MatchFinished {
        raw_pages: Vec<PageRef>,
        candidate_pages: Vec<PageRef>,
        items: Vec<MatchItem>,
        raw_embeddings: Vec<Embedding>,
        cand_embeddings: Vec<Embedding>,
        similarity_matrix: Vec<Vec<Option<f32>>>,
        cache_hits: usize,
        cache_total: usize,
        elapsed_ms: u128,
    },
    BatchProgress {
        job_id: u64,
        progress: BatchProgress,
    },
    BatchPageFinished {
        job_id: u64,
        row_idx: usize,
        outcome: PageOutcome,
        reports: Vec<StageReport>,
    },
    BatchCancelled {
        job_id: u64,
        elapsed_ms: u128,
    },
    BatchFinished {
        job_id: u64,
        results: Vec<PageResult>,
        outcomes: Vec<PageOutcome>,
        final_state: BatchLifecycleState,
        elapsed_ms: u128,
    },
    PreviewFinished {
        seq: u64,
        data: PreviewData,
    },
    RenameFinished(RenameReport),
    JobError {
        job_id: Option<u64>,
        preview_seq: Option<u64>,
        message: String,
        fatal: bool,
    },
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct RunState {
    pub is_running: bool,
    pub progress_done: usize,
    pub progress_total: usize,
    pub current_name: String,
    pub elapsed_ms: u128,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize, Deserialize, Default)]
struct PersistedSettings {
    config: RemakeConfig,
    theme: ThemeMode,
    active_tab: ActiveTab,
    show_all_matches: bool,
    drawer_open: bool,
    #[serde(default = "default_true")]
    editor_auto_save_on_switch: bool,
}

#[derive(Debug, Clone)]
pub struct ModelDeviceStatus {
    pub label: &'static str,
    pub file_ready: bool,
    pub device_label: String,
    pub device_warning: Option<String>,
    pub is_fallback: bool,
}

pub struct AppState {
    pub patch_prepaint: bool,
    pub patch_layers: bool,
    pub config: RemakeConfig,
    pub active_tab: ActiveTab,
    pub theme: ThemeMode,
    pub raw_pages: Vec<PageRef>,
    pub candidate_pages: Vec<PageRef>,
    pub match_items: Vec<MatchItem>,
    pub cached_raw_embeddings: Option<Vec<Embedding>>,
    pub cached_cand_embeddings: Option<Vec<Embedding>>,
    pub cached_similarity_matrix: Option<Vec<Vec<Option<f32>>>>,
    pub allow_duplicate_manual: bool,
    pub match_stats: MatchStats,
    pub show_all_matches: bool,
    pub match_filter: MatchFilter,
    pub sort_scores: Option<bool>,
    pub sort_anomalies: bool,
    pub sort_menu_open: bool,
    pub large_pairs: bool,
    excluded: std::collections::HashSet<PageId>,
    pub selected_row: Option<usize>,
    pub selected_candidate: Option<usize>,
    pub drawer_open: bool,
    pub drawer_mode: DrawerMode,
    folder_pending: bool,
    pub run_state: RunState,
    pub active_job_id: u64,
    pub preview_seq: u64,
    pub batch_lifecycle: BatchLifecycleState,
    pub pause_flag: Arc<AtomicBool>,
    pub cancel_flag: Arc<AtomicBool>,
    pub page_outcomes: BTreeMap<usize, PageOutcome>,
    pub page_reports: BTreeMap<usize, Vec<StageReport>>,
    pub last_batch_persisted_path: Option<PathBuf>,
    pub status_message: String,
    pub error_message: Option<String>,
    pub config_warning: Option<String>,
    pub last_job_plan: Option<JobPlan>,
    pub session_manager: Arc<SessionManager>,
    pub capabilities: CapabilityRegistry,
    pub preview: Option<PreviewData>,
    pub preview_open: bool,
    pub split_ratio: f32,
    pub show_mask_overlay: bool,
    pub show_issue_overlay: bool,
    pub compare_raw_only: bool,
    pub editor_view_mode: EditorViewMode,
    pub editor_brush_mode: BrushStrokeMode,
    pub editor_brush_radius: u32,
    pub editor_brush_hardness: u32,
    pub editor_zoom: f32,
    pub editor_pan: (f32, f32),
    pub editor_panning: bool,
    pub editor_pan_last: Option<(f32, f32)>,
    pub editor_hover_img_pos: Option<(f32, f32)>,
    pub brush_slider_dragging: bool,
    pub hardness_slider_dragging: bool,
    pub editor_auto_save_on_switch: bool,
    pub settings_section: SettingsSection,
    pub open_settings_dropdown: Option<&'static str>,
    pub hovered_setting_id: Option<&'static str>,
    pub editor_saved_rows: HashSet<usize>,
    pub editor_last_saved_path: Option<PathBuf>,
    editor_worker_tx: Option<Sender<EditorRenderRequest>>,
    editor_worker_cfg_key: Option<String>,
    pub zoom_percent: u32,
    pub last_results: Vec<PageResult>,
    pub last_rename_report: Option<RenameReport>,
    pub rename_output_dir: Option<PathBuf>,
    pub event_tx: Sender<WorkerEvent>,
    pub event_rx: Receiver<WorkerEvent>,
}

impl AppState {
    pub fn load_or_default() -> Self {
        let (event_tx, event_rx) = flume::unbounded();
        let mut state = Self {
            patch_prepaint: true,
            patch_layers: false,
            config: RemakeConfig::default(),
            active_tab: ActiveTab::Remake,
            theme: ThemeMode::Dark,
            raw_pages: Vec::new(),
            candidate_pages: Vec::new(),
            match_items: Vec::new(),
            cached_raw_embeddings: None,
            cached_cand_embeddings: None,
            cached_similarity_matrix: None,
            allow_duplicate_manual: false,
            match_stats: MatchStats::default(),
            show_all_matches: true,
            match_filter: MatchFilter::All,
            sort_scores: None,
            sort_anomalies: false,
            sort_menu_open: false,
            large_pairs: false,
            excluded: Default::default(),
            selected_row: None,
            selected_candidate: None,
            drawer_open: false,
            drawer_mode: DrawerMode::Candidates,
            folder_pending: false,
            run_state: RunState::default(),
            active_job_id: 0,
            preview_seq: 0,
            batch_lifecycle: BatchLifecycleState::Idle,
            pause_flag: Arc::new(AtomicBool::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            page_outcomes: BTreeMap::new(),
            page_reports: BTreeMap::new(),
            last_batch_persisted_path: None,
            status_message: "就绪 · 请选择底图与上层图目录".to_string(),
            error_message: None,
            config_warning: None,
            last_job_plan: None,
            session_manager: Arc::new(SessionManager::new()),
            capabilities: CapabilityRegistry::default(),
            preview: None,
            preview_open: false,
            split_ratio: 0.5,
            show_mask_overlay: false,
            show_issue_overlay: false,
            compare_raw_only: false,
            editor_view_mode: EditorViewMode::SideBySide,
            editor_brush_mode: BrushStrokeMode::RevealTop,
            editor_brush_radius: DEFAULT_BRUSH_RADIUS,
            editor_brush_hardness: 100,
            editor_zoom: 1.0,
            editor_pan: (0.0, 0.0),
            editor_panning: false,
            editor_pan_last: None,
            editor_hover_img_pos: None,
            brush_slider_dragging: false,
            hardness_slider_dragging: false,
            editor_auto_save_on_switch: true,
            settings_section: SettingsSection::Models,
            open_settings_dropdown: None,
            hovered_setting_id: None,
            editor_saved_rows: HashSet::new(),
            editor_last_saved_path: None,
            editor_worker_tx: None,
            editor_worker_cfg_key: None,
            zoom_percent: 100,
            last_results: Vec::new(),
            last_rename_report: None,
            rename_output_dir: None,
            event_tx,
            event_rx,
        };

        state.config.koharu_layout = true;
        state.config.roma_refine = true;
        state.config.segment_model = SegmentModel::HybridTextBubble;
        if let Some(path) = Self::settings_path() {
            if let Ok(text) = fs::read_to_string(&path) {
                state.apply_loaded_settings_json(&text);
            }
        }
        state.config.koharu_layout = true;
        state.config.roma_refine = true;
        state.config.segment_model = SegmentModel::HybridTextBubble;
        state.capabilities = probe_capabilities_with_manager(
            &state.session_manager,
            None,
            state.config.use_gpu_directml,
            false,
        );
        // Run non-blocking startup environment self-check (weights + Python deps).
        let health_tx = state.event_tx.clone();
        let _ = std::thread::Builder::new()
            .name("env-health-check".into())
            .spawn(move || {
                let res = manga_core::layout_worker::check_environment_health();
                let _ = health_tx.send(WorkerEvent::EnvHealthChecked(res));
            });
        state
    }

    fn apply_loaded_settings_json(&mut self, text: &str) {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        let Some(obj) = value.as_object() else {
            return;
        };

        if let Some(t) = obj
            .get("theme")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.theme = t;
        }
        if let Some(tab) = obj
            .get("active_tab")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.active_tab = tab;
        }
        if let Some(v) = obj.get("show_all_matches").and_then(|v| v.as_bool()) {
            self.show_all_matches = v;
        }
        if let Some(v) = obj.get("drawer_open").and_then(|v| v.as_bool()) {
            self.drawer_open = v;
        }
        if let Some(v) = obj
            .get("editor_auto_save_on_switch")
            .and_then(|v| v.as_bool())
        {
            self.editor_auto_save_on_switch = v;
        }

        let cfg_raw = if let Some(cfg_val) = obj.get("config") {
            cfg_val.to_string()
        } else {
            text.to_string()
        };

        match load_config_v2_from_json(&cfg_raw) {
            Ok(report) => {
                self.config = report.config.to_legacy();
                let mut warnings = Vec::new();
                // Earlier releases shipped Homography as the default without XFeat.
                if matches!(self.config.align_mode, AlignMode::Homography) && !model_present("xfeat_backbone.onnx.data") {
                    self.config.align_mode = AlignMode::DirectResize;
                    warnings.push(
                        "旧版默认 Homography 缺少 XFeat，已改用 Resize（仅缩放，不校正透视）"
                            .to_string(),
                    );
                }
                if !report.preserved_unknown_keys.is_empty() {
                    warnings.push(report.diagnostics.join("；"));
                }
                warnings.extend(unavailable_capability_warnings(&self.config));
                if !warnings.is_empty() {
                    let msg = format!(
                        "已加载配置（已迁移 v{} -> v{}），注意：{}",
                        report.migrated_from_version,
                        report.config.version,
                        warnings.join("；")
                    );
                    self.config_warning = Some(msg.clone());
                    self.status_message = msg.clone();
                    if !unavailable_capability_warnings(&self.config).is_empty() {
                        self.error_message = Some(msg);
                    }
                }
            }
            Err(err) => {
                let msg = format!("配置解析失败（已保留默认配置）：{err}");
                self.config_warning = Some(msg.clone());
                self.error_message = Some(msg.clone());
                self.status_message = msg;
            }
        }
    }

    #[cfg(test)]
    fn apply_loaded_settings(&mut self, saved: PersistedSettings) {
        // Keep the user's loaded config untouched (do not silently rewrite unavailable options).
        self.config = saved.config;
        self.theme = saved.theme;
        self.active_tab = saved.active_tab;
        self.show_all_matches = saved.show_all_matches;
        self.drawer_open = saved.drawer_open;
        self.editor_auto_save_on_switch = saved.editor_auto_save_on_switch;

        let warnings = unavailable_capability_warnings(&self.config);
        if !warnings.is_empty() {
            let msg = format!(
                "已加载旧配置，以下能力暂不可用，请重新选择后再执行：{}",
                warnings.join("；")
            );
            self.config_warning = Some(msg.clone());
            self.status_message = msg.clone();
            self.error_message = Some(msg);
        }
    }

    pub fn blank_patch(&self) -> bool {
        self.active_tab == ActiveTab::PatchMask && !self.patch_prepaint
    }

    pub fn effective_output(&self) -> OutputMode {
        match self.active_tab {
            ActiveTab::PatchMask if self.patch_layers => OutputMode::LayeredFolder,
            ActiveTab::PatchMask => OutputMode::NativePsd,
            _ => self.config.output_mode,
        }
    }

    pub fn effective_blend(&self) -> BlendMode {
        if self.active_tab == ActiveTab::PatchMask {
            BlendMode::SoftAlpha
        } else {
            self.config.blend_mode
        }
    }

    fn render_config(&self) -> ConfigV2 {
        let mut cfg = self.config.clone();
        cfg.output_mode = self.effective_output();
        cfg.blend_mode = self.effective_blend();
        ConfigV2::from_legacy(&cfg)
    }

    fn freeze_job_plan(&self, job_kind: &str, pages: Vec<PagePlan>) -> Result<JobPlan, String> {
        let cfg_v2 = self.render_config();
        if let Err(errs) = cfg_v2.validate() {
            let detail = errs
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("；");
            return Err(format!("参数校验未通过，已阻止提交任务：{detail}"));
        }
        let job_id = format!(
            "{job_kind}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        );
        let output_root = cfg_v2.output.output_root.clone().unwrap_or_else(|| {
            self.config
                .match_to_dir
                .join(match self.effective_output() {
                    OutputMode::DirectImage => "remake_output",
                    OutputMode::LayeredFolder => "remake_layers",
                    OutputMode::NativePsd | OutputMode::PhotoshopCompat => "remake_psd",
                })
        });
        Ok(JobPlan::new(
            job_id,
            output_root,
            cfg_v2,
            BTreeMap::new(),
            pages,
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        ))
    }

    #[cfg(test)]
    pub fn settings_path() -> Option<PathBuf> {
        None
    }

    #[cfg(not(test))]
    pub fn settings_path() -> Option<PathBuf> {
        ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.config_dir().join("settings.json"))
    }

    pub fn feature_cache_dir() -> PathBuf {
        ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.cache_dir().join("feature_cache"))
            .unwrap_or_else(|| std::env::temp_dir().join("manga_remake_feature_cache"))
    }

    pub fn save_settings(&self) {
        let Some(path) = Self::settings_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = PersistedSettings {
            config: self.config.clone(),
            theme: self.theme,
            active_tab: self.active_tab,
            show_all_matches: self.show_all_matches,
            drawer_open: self.drawer_open,
            editor_auto_save_on_switch: self.editor_auto_save_on_switch,
        };
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            let _ = fs::write(path, json);
        }
    }

    pub fn cancel_running_job(&mut self) {
        self.cancel_active_job();
    }

    pub fn cancel_active_job(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        if matches!(
            self.batch_lifecycle,
            BatchLifecycleState::Queued
                | BatchLifecycleState::Running
                | BatchLifecycleState::Pausing
                | BatchLifecycleState::Paused
        ) {
            if let Ok(next) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Cancelling)
            {
                self.batch_lifecycle = next;
            }
        }
        self.status_message = "取消中（等待当前安全边界结束）...".to_string();
    }

    pub fn pause_batch_job(&mut self) {
        if self.batch_lifecycle == BatchLifecycleState::Running {
            self.pause_flag.store(true, Ordering::Relaxed);
            if let Ok(next) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Pausing)
            {
                self.batch_lifecycle = next;
                self.status_message = "暂停中（等待当前页完成）...".to_string();
            }
        }
    }

    pub fn resume_paused_job(&mut self) {
        if self.batch_lifecycle == BatchLifecycleState::Paused {
            self.pause_flag.store(false, Ordering::Relaxed);
            if let Ok(next) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Running)
            {
                self.batch_lifecycle = next;
                self.status_message = "已恢复运行...".to_string();
            }
        }
    }

    pub fn failed_page_count(&self) -> usize {
        self.page_outcomes
            .values()
            .filter(|o| o.status == PageOutcomeStatus::Failed && o.retryable)
            .count()
    }

    pub fn capability_unavailable_warnings(&self) -> Vec<String> {
        unavailable_capability_warnings_with_registry(&self.config, &self.capabilities)
    }

    pub fn retry_failed_pages(&mut self, _no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        let Some(plan) = self.last_job_plan.clone() else {
            self.error_message = Some("没有可重试的批次任务".to_string());
            return;
        };
        let outcomes: Vec<PageOutcome> = self.page_outcomes.values().cloned().collect();
        let failed_plans = select_failed_pages_for_retry(&plan, &outcomes);
        if failed_plans.is_empty() {
            self.status_message = "当前没有可重试的失败页".to_string();
            return;
        }
        let mut row_map: Vec<(usize, PagePlan)> = Vec::new();
        for fp in failed_plans {
            let pid = fp.raw.page_id();
            let row_idx = self
                .match_items
                .iter()
                .position(|it| page_id_from_ref(&it.raw_page) == pid)
                .unwrap_or(0);
            row_map.push((row_idx, fp));
        }
        if plan.config_snapshot != self.render_config() {
            self.error_message = Some("配置已变更，请恢复原批次配置或重新提交".into());
            return;
        }
        let no_mask = row_map[0].1.no_mask;
        self.spawn_batch_pages(row_map, no_mask, true);
    }

    pub fn clear_match_row(&mut self, row_idx: usize) {
        if self.run_state.is_running {
            return;
        }
        self.reset_batch_history();
        self.selected_candidate = None;
        if let Some(item) = self.match_items.get_mut(row_idx) {
            let raw_id = page_id_from_ref(&item.raw_page);
            item.match_page = None;
            item.source = MatchSource::Manual;
            item.similarity = None;
            item.decision = Some(MatchDecision::manual(
                raw_id,
                None,
                MatchStatus::Unmatched,
                Some("人工清除".to_string()),
            ));
            let name = item.raw_page.display_name.clone();
            self.match_stats = MatchStats::from_items(&self.match_items);
            self.status_message = format!("已取消匹配：{name}（已锁定）");
        }
    }

    pub fn begin_pairing(&mut self, row: usize) {
        if self.run_state.is_running || row >= self.match_items.len() {
            return;
        }
        self.selected_row = Some(row);
        self.selected_candidate = None;
        self.drawer_mode = DrawerMode::Candidates;
        self.drawer_open = true;
        self.status_message = format!("正在为第 {} 页选择汉化图", row + 1);
    }

    pub fn candidate_owners(&self, candidate: usize, except: usize) -> Vec<usize> {
        let Some(target) = self.candidate_pages.get(candidate) else {
            return Vec::new();
        };
        self.match_items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| {
                let p = item.match_page.as_ref()?;
                (i != except && p.path == target.path && p.region == target.region).then_some(i)
            })
            .collect()
    }

    pub fn candidate_owner(&self, candidate: usize, except: usize) -> Option<usize> {
        self.candidate_owners(candidate, except).into_iter().next()
    }

    pub fn candidate_order(&self, row: usize) -> Vec<(usize, Option<f32>)> {
        let scores = self
            .cached_similarity_matrix
            .as_ref()
            .and_then(|m| m.get(row));
        let mut order: Vec<_> = (0..self.candidate_pages.len())
            .map(|i| {
                (
                    i,
                    scores
                        .and_then(|v| v.get(i))
                        .copied()
                        .flatten()
                        .filter(|x| x.is_finite()),
                )
            })
            .collect();
        order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        order
    }

    pub fn pick_candidate(&mut self, row: usize, cand: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || row >= self.match_items.len()
            || cand >= self.candidate_pages.len()
        {
            return;
        }
        if self.candidate_owner(cand, row).is_some() {
            self.selected_candidate = Some(cand);
            self.status_message = "这张汉化图已有配对，请确认是否调整".into();
            return;
        }
        self.selected_candidate = None;
        self.override_match_row(row, cand);
    }

    pub fn confirm_reuse(&mut self, row: usize, cand: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || self.selected_candidate != Some(cand)
            || row >= self.match_items.len()
            || cand >= self.candidate_pages.len()
        {
            return;
        }
        let prev_allow = self.allow_duplicate_manual;
        self.allow_duplicate_manual = true;
        self.override_match_row(row, cand);
        self.allow_duplicate_manual = prev_allow;
        self.selected_candidate = None;
        let cand_name = self.candidate_pages[cand].display_name.clone();
        self.status_message = format!("第 {} 页已复用汉化图 {}（保留原有配对）", row + 1, cand_name);
    }

    pub fn confirm_transfer(&mut self, row: usize, cand: usize, owner: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || self.selected_candidate != Some(cand)
            || self.candidate_owner(cand, row) != Some(owner)
            || row >= self.match_items.len()
        {
            return;
        }
        let previous = self.match_items[row].match_page.as_ref();
        let replacement = previous.and_then(|p| {
            self.candidate_pages
                .iter()
                .position(|c| c.path == p.path && c.region == p.region)
        });
        // Validate both sides first, including non-unique greedy matches.
        if previous.is_some() != replacement.is_some()
            || self.match_items.iter().enumerate().any(|(i, it)| {
                i != row
                    && i != owner
                    && it.match_page.as_ref().is_some_and(|p| {
                        [Some(cand), replacement].into_iter().flatten().any(|idx| {
                            let c = &self.candidate_pages[idx];
                            c.path == p.path && c.region == p.region
                        })
                    })
            })
        {
            self.error_message = Some("存在其他重复配对，请先解除重复关联".into());
            return;
        }
        let excluded = self.excluded(&self.match_items[owner]);
        self.clear_match_row(owner);
        self.override_match_row(row, cand);
        if let Some(other) = replacement {
            self.override_match_row(owner, other);
            if excluded {
                self.excluded
                    .insert(page_id_from_ref(&self.match_items[owner].raw_page));
            }
        }
        self.selected_candidate = None;
        self.status_message = if replacement.is_some() {
            format!("第 {} 页和第 {} 页已交换汉化图", row + 1, owner + 1)
        } else {
            format!("第 {} 页已配对，第 {} 页已解除配对", row + 1, owner + 1)
        };
    }

    pub fn override_match_row(&mut self, row_idx: usize, cand_idx: usize) {
        if self.run_state.is_running {
            return;
        }
        let Some(cand) = self.candidate_pages.get(cand_idx).cloned() else {
            return;
        };
        if row_idx >= self.match_items.len() {
            return;
        }
        let target_id = page_id_from_ref(&cand);
        let conflict_row = self.match_items.iter().enumerate().find_map(|(idx, it)| {
            if idx == row_idx {
                return None;
            }
            it.match_page
                .as_ref()
                .filter(|m| page_id_from_ref(m) == target_id)
                .map(|_| idx)
        });
        if let Some(other_idx) = conflict_row {
            if !self.allow_duplicate_manual {
                let msg = format!(
                    "冲突：候选页 `{}` 已被第 {:02} 行占用，未覆盖。请先解除原行或开启「允许重复候选」后再改配。",
                    cand.display_name,
                    other_idx + 1
                );
                self.error_message = Some(msg.clone());
                self.status_message = msg;
                return;
            }
        }
        self.reset_batch_history();
        let item = &mut self.match_items[row_idx];
        let name = item.raw_page.display_name.clone();
        let cand_name = cand.display_name.clone();
        let raw_id = page_id_from_ref(&item.raw_page);
        let cand_id = page_id_from_ref(&cand);
        self.excluded.remove(&raw_id);
        item.match_page = Some(cand);
        item.source = MatchSource::Manual;
        item.similarity = None;
        item.decision = Some(MatchDecision::manual(
            raw_id,
            Some(cand_id),
            MatchStatus::Confirmed,
            if conflict_row.is_some() {
                Some("人工锁定（已允许重复候选）".to_string())
            } else {
                Some("人工锁定".to_string())
            },
        ));
        self.error_message = None;
        self.match_stats = MatchStats::from_items(&self.match_items);
        self.status_message = format!("已手动覆盖 {name} -> {cand_name}（已锁定，无模型分数）");
    }

    /// Recomputes assignments purely from `cached_similarity_matrix` (0 model inference calls),
    /// preserving all user-locked manual assignments (both matched and cleared).
    pub fn recompute_assignments_for_threshold(&mut self) -> bool {
        if self.run_state.is_running {
            return false;
        }
        let Some(ref sim_matrix) = self.cached_similarity_matrix else {
            return false;
        };
        if self.raw_pages.is_empty() || self.candidate_pages.is_empty() {
            return false;
        }
        let locked_assignments = self.collect_locked_assignments();
        let manually_cleared_rows: Vec<usize> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(r, it)| {
                if it.is_locked() && it.match_page.is_none() {
                    Some(r)
                } else {
                    None
                }
            })
            .collect();

        let opts = AssignmentOptions {
            strategy: if self.config.use_hungarian_matching {
                AssignmentStrategy::Hungarian
            } else {
                AssignmentStrategy::Greedy
            },
            threshold: self.config.similar_threshold,
            locked_assignments,
            ..AssignmentOptions::default()
        };
        let decisions = assign_matches(&self.raw_pages, &self.candidate_pages, sim_matrix, &opts);
        let mut items = decisions_to_match_items(&self.raw_pages, &self.candidate_pages, decisions);
        for r in manually_cleared_rows {
            if let Some(it) = items.get_mut(r) {
                let raw_id = page_id_from_ref(&it.raw_page);
                it.match_page = None;
                it.source = MatchSource::Manual;
                it.similarity = None;
                it.decision = Some(MatchDecision::manual(
                    raw_id,
                    None,
                    MatchStatus::Unmatched,
                    Some("人工清除".to_string()),
                ));
            }
        }
        self.reset_batch_history();
        self.selected_candidate = None;
        self.match_items = items;
        self.match_stats = MatchStats::from_items(&self.match_items);
        self.status_message = format!(
            "阈值已更新至 {:.2}（仅重算分配，0 次推理）：已自动 {} · 待复核 {} · 人工 {} · 未匹配 {}",
            self.config.similar_threshold,
            self.match_stats.auto_accepted_count,
            self.match_stats.needs_review_count,
            self.match_stats.manual_count,
            self.match_stats.unmatched_count,
        );
        true
    }

    fn collect_locked_assignments(&self) -> Vec<(usize, usize)> {
        let mut locks = Vec::new();
        for (r, item) in self.match_items.iter().enumerate() {
            if !item.is_locked() {
                continue;
            }
            if let Some(ref matched) = item.match_page {
                let target_id = page_id_from_ref(matched);
                if let Some(c) = self
                    .candidate_pages
                    .iter()
                    .position(|cand| page_id_from_ref(cand) == target_id)
                {
                    locks.push((r, c));
                }
            }
        }
        locks
    }

    pub fn run_by_order_match(&mut self) {
        if self.run_state.is_running {
            return;
        }
        self.error_message = None;
        let raw_pages =
            match scan_pages(&self.config.match_to_dir, self.config.match_from_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let msg = format!("底图扫描失败: {e}");
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    return;
                }
            };
        let candidate_pages = match scan_pages(
            &self.config.match_from_dir,
            self.config.match_from_son,
            true,
        ) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("上层图扫描失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        match match_by_order(&raw_pages, &candidate_pages) {
            Ok(items) => {
                let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                let total = items.len();
                self.raw_pages = raw_pages;
                self.candidate_pages = candidate_pages;
                self.reset_batch_history();
                self.selected_candidate = None;
                self.match_items = items;
                self.cached_raw_embeddings = None;
                self.cached_cand_embeddings = None;
                self.cached_similarity_matrix = None;
                self.match_stats = MatchStats::from_items(&self.match_items);
                self.selected_row = if self.match_items.is_empty() {
                    None
                } else {
                    Some(0)
                };
                self.status_message =
                    format!("按页序配对完成：{matched_cnt}/{total} 页（无模型分数，待人工复核）");
            }
            Err(e) => {
                let msg = format!("按页序配对失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
            }
        }
    }

    pub fn run_by_name_match(&mut self) {
        if self.run_state.is_running {
            return;
        }
        self.error_message = None;
        let raw_pages =
            match scan_pages(&self.config.match_to_dir, self.config.match_from_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let msg = format!("底图扫描失败: {e}");
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    return;
                }
            };
        let candidate_pages = match scan_pages(
            &self.config.match_from_dir,
            self.config.match_from_son,
            true,
        ) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("上层图扫描失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        match match_by_name(&raw_pages, &candidate_pages) {
            Ok(items) => {
                let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                let total = items.len();
                self.raw_pages = raw_pages;
                self.candidate_pages = candidate_pages;
                self.reset_batch_history();
                self.selected_candidate = None;
                self.match_items = items;
                self.cached_raw_embeddings = None;
                self.cached_cand_embeddings = None;
                self.cached_similarity_matrix = None;
                self.match_stats = MatchStats::from_items(&self.match_items);
                self.selected_row = if self.match_items.is_empty() {
                    None
                } else {
                    Some(0)
                };
                self.status_message = format!(
                    "按名字匹配完成：{matched_cnt}/{total} 页（仅匹配同名文件，忽略后缀）"
                );
            }
            Err(e) => {
                let msg = format!("按名字匹配失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
            }
        }
    }

    pub fn run_match_job(&mut self) {
        if self.run_state.is_running {
            return;
        }
        if matches!(self.config.matcher_model, MatcherModel::Dinov2) && !self.capabilities.is_available(ids::MATCHER_DINOV2) {
            let msg = "匹配模型 DINOv2 暂不可用（缺少已验证模型），已阻止自动匹配并保留已有结果"
                .to_string();
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        let frozen_plan = match self.freeze_job_plan("match", Vec::new()) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        let cfg = frozen_plan.config_snapshot.to_legacy();

        self.save_settings();
        self.error_message = None;
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: 0,
            current_name: "扫描目录".to_string(),
            elapsed_ms: 0,
        };
        self.status_message = "正在扫描图片与匹配...".to_string();

        let tx = self.event_tx.clone();
        let cancel = self.cancel_flag.clone();
        let session_manager = Arc::clone(&self.session_manager);
        let capabilities = self.capabilities.clone();
        let locks: Vec<_> = self
            .collect_locked_assignments()
            .into_iter()
            .filter_map(|(r, c)| {
                Some((
                    self.raw_pages.get(r)?.clone(),
                    self.candidate_pages.get(c)?.clone(),
                ))
            })
            .collect();

        std::thread::spawn(move || {
            let start = Instant::now();
            let raw_pages = match scan_pages(&cfg.match_to_dir, cfg.match_from_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("底图扫描失败: {e}")));
                    return;
                }
            };
            let candidate_pages = match scan_pages(&cfg.match_from_dir, cfg.match_from_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("上层图扫描失败: {e}")));
                    return;
                }
            };
            if candidate_pages.is_empty() {
                let _ = tx.send(WorkerEvent::Error(
                    "候选目录为空，无法执行自动匹配（已保留已有匹配结果）".to_string(),
                ));
                return;
            }
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(WorkerEvent::Error("匹配已取消".to_string()));
                return;
            }

            let matcher_id = match cfg.matcher_model {
                MatcherModel::ResNet50 => ids::MATCHER_RESNET50,
                MatcherModel::Dinov2 => ids::MATCHER_DINOV2,
            };
            let managed = match capabilities.load_matcher_session(
                &session_manager,
                matcher_id,
                None,
                cfg.use_gpu_directml,
            ) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "自动匹配失败（模型不可用或损坏）: {e}。已保留已有匹配结果；如需按页序配对请显式点击「按页序配对」。"
                    )));
                    return;
                }
            };

            let tx_prog = tx.clone();
            let ctx_raw = RunContext::with_cancel(cancel.clone()).with_progress(Arc::new(
                move |stage, done, total| {
                    let _ = tx_prog.send(WorkerEvent::MatchProgress(MatchProgress {
                        done,
                        total,
                        stage: stage.to_string(),
                    }));
                },
            ));
            let cache_store = FeatureCacheStore::new(FeatureCacheConfig::new(
                Self::feature_cache_dir(),
                256 * 1024 * 1024,
            ));
            let cache_version=if matches!(cfg.matcher_model,MatcherModel::Dinov2) {"dinov2_cls_224_v2"} else {"imagenet_pad_224_v1"};
            let mut raw_extractor = CachedFeatureExtractor::new(
                Box::new(
                    ResNet50FeatureExtractor::new(Arc::clone(&managed))
                        .with_stage_label("extract_raw"),
                ),
                cache_store.clone(),
                "v1",
                cache_version,
            );
            let raw_embeddings = match raw_extractor.extract(&raw_pages, &ctx_raw) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "ONNX 底图特征提取失败: {e}（已保留已有匹配结果）"
                    )));
                    return;
                }
            };
            let raw_cache_metrics = raw_extractor.metrics();

            let tx_prog2 = tx.clone();
            let ctx_cand = RunContext::with_cancel(cancel.clone()).with_progress(Arc::new(
                move |stage, done, total| {
                    let _ = tx_prog2.send(WorkerEvent::MatchProgress(MatchProgress {
                        done,
                        total,
                        stage: stage.to_string(),
                    }));
                },
            ));
            let mut cand_extractor = CachedFeatureExtractor::new(
                Box::new(
                    ResNet50FeatureExtractor::new(managed).with_stage_label("extract_candidate"),
                ),
                cache_store,
                "v1",
                cache_version,
            );
            let cand_embeddings = match cand_extractor.extract(&candidate_pages, &ctx_cand) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "ONNX 候选图特征提取失败: {e}（已保留已有匹配结果）"
                    )));
                    return;
                }
            };
            let cand_cache_metrics = cand_extractor.metrics();
            let cache_hits = raw_cache_metrics.hits + cand_cache_metrics.hits;
            let cache_total = raw_cache_metrics.total() + cand_cache_metrics.total();

            let similarity_matrix = compute_similarity_matrix(&raw_embeddings, &cand_embeddings);
            let locate = |pages: &[PageRef], prev: &PageRef| {
                pages.iter().position(|p| {
                    p.path == prev.path
                        && p.region == prev.region
                        && p.content_fingerprint == prev.content_fingerprint
                })
            };
            let locked_assignments = locks
                .iter()
                .filter_map(|(a, b)| Some((locate(&raw_pages, a)?, locate(&candidate_pages, b)?)))
                .collect();
            let options = AssignmentOptions {
                strategy: if cfg.use_hungarian_matching {
                    AssignmentStrategy::Hungarian
                } else {
                    AssignmentStrategy::Greedy
                },
                threshold: cfg.similar_threshold,
                locked_assignments,
                ..AssignmentOptions::default()
            };
            let decisions =
                assign_matches(&raw_pages, &candidate_pages, &similarity_matrix, &options);
            let items = decisions_to_match_items(&raw_pages, &candidate_pages, decisions);

            let _ = tx.send(WorkerEvent::MatchFinished {
                raw_pages,
                candidate_pages,
                items,
                raw_embeddings,
                cand_embeddings,
                similarity_matrix,
                cache_hits,
                cache_total,
                elapsed_ms: start.elapsed().as_millis(),
            });
        });
    }

    pub fn run_preview_job(&mut self, row_idx: usize, no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            self.error_message = Some("请先选择一条匹配记录再试做预览".to_string());
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            self.error_message = Some(format!("{} 尚未匹配上层图", item.raw_page.display_name));
            return;
        };

        let mut active=self.config.clone();
        active.matcher_model=MatcherModel::ResNet50;
        if no_mask {active.segment_model=SegmentModel::ResNetUNet;active.enable_bubble_upscale=false;}
        let blockers=unavailable_capability_warnings(&active);
        if !blockers.is_empty() {
            let msg = format!("已阻止试做预览：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }

        let preview_pages = vec![PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        }];
        let frozen_plan = match self.freeze_job_plan("preview", preview_pages) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let page_plan = frozen_plan.pages[0].clone();

        self.save_settings();
        self.error_message = None;
        self.preview_seq = self.preview_seq.wrapping_add(1);
        let seq = self.preview_seq;
        self.run_state.is_running = true;
        self.run_state.current_name = item.raw_page.display_name.clone();
        self.status_message = format!("正在生成试做预览：{}", item.raw_page.display_name);

        let tx = self.event_tx.clone();
        let session_manager = Arc::clone(&self.session_manager);
        let capabilities = self.capabilities.clone();
        let cfg_key = format!("{cfg_v2:?}:{no_mask}");

        if self.editor_worker_cfg_key.as_deref() != Some(cfg_key.as_str())
            || self.editor_worker_tx.is_none()
        {
            self.editor_worker_tx = None;
            let (req_tx, req_rx) = flume::unbounded::<EditorRenderRequest>();
            let worker_tx = tx.clone();
            let worker_sm = Arc::clone(&session_manager);
            let worker_caps = capabilities.clone();
            std::thread::Builder::new()
                .name("editor-render-worker".into())
                .spawn(move || {
                    let mut cached_engine = None;
                    while let Ok(req) = req_rx.recv() {
                        let start = Instant::now();
                        let mrp_path = project_path_for_page(&req.raw_root, &req.raw_page);
                        if req.prefer_project && mrp_path.is_file() {
                            if let Ok(loaded) = load_lightweight_project(&mrp_path) {
                                let (w, h) = loaded.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&loaded.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let session = EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    loaded.base,
                                    loaded.top,
                                    Some(loaded.mask),
                                    loaded.review_text,
                                    true,
                                    loaded.meta.saved_png_path.clone(),
                                );
                                let out_image = session.make_out_render_image();
                                let mask_image = session.make_mask_render_image();
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data: PreviewData {
                                        title: req.raw_page.display_name,
                                        raw_image,
                                        out_image,
                                        mask_image,
                                        width: w,
                                        height: h,
                                        warning: None,
                                        elapsed_ms: start.elapsed().as_millis(),
                                        page_reports: Vec::new(),
                                        editor: Some(session),
                                    },
                                });
                                continue;
                            }
                        }

                        if cached_engine.is_none() {
                            match worker_caps.build_render_engine(
                                &worker_sm,
                                &req.cfg_v2,
                                req.no_mask,
                                None,
                            ) {
                                Ok(e) => cached_engine = Some(e),
                                Err(e) => {
                                    let _ = worker_tx.send(WorkerEvent::JobError {
                                        job_id: None,
                                        preview_seq: Some(req.seq),
                                        message: format!("渲染引擎初始化失败: {e}"),
                                        fatal: false,
                                    });
                                    continue;
                                }
                            }
                        }
                        let engine = cached_engine.as_mut().unwrap();
                        let ctx = RunContext::new();
                        match engine.render_page_from_plan(&req.page_plan, &req.cfg_v2, &ctx) {
                            Ok(layers) => {
                                let (w, h) = layers.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&layers.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let warnings: Vec<String> = layers
                                    .reports
                                    .iter()
                                    .flat_map(|r| r.warning_codes.iter().cloned())
                                    .collect();
                                let warning = if warnings.is_empty() {
                                    None
                                } else {
                                    Some(warnings.join("; "))
                                };
                                let session = EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    layers.base,
                                    layers.top,
                                    layers.mask,
                                    layers.review_text,
                                    false,
                                    None,
                                );
                                let out_image = session.make_out_render_image();
                                let mask_image = session.make_mask_render_image();
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data: PreviewData {
                                        title: req.raw_page.display_name,
                                        raw_image,
                                        out_image,
                                        mask_image,
                                        width: w,
                                        height: h,
                                        warning,
                                        elapsed_ms: start.elapsed().as_millis(),
                                        page_reports: layers.reports,
                                        editor: Some(session),
                                    },
                                });
                            }
                            Err(e) => {
                                let _ = worker_tx.send(WorkerEvent::JobError {
                                    job_id: None,
                                    preview_seq: Some(req.seq),
                                    message: format!("试做失败: {e}"),
                                    fatal: false,
                                });
                            }
                        }
                    }
                })
                .ok();
            self.editor_worker_tx = Some(req_tx);
            self.editor_worker_cfg_key = Some(cfg_key);
        }

        if let Some(worker) = &self.editor_worker_tx {
            let _ = worker.send(EditorRenderRequest {
                seq,
                row_idx,
                raw_page: item.raw_page,
                top_page: Some(matched),
                page_plan,
                cfg_v2,
                no_mask,
                raw_root: self.config.match_to_dir.clone(),
                prefer_project: true,
            });
        }
    }

    pub fn editable_rows(&self) -> Vec<usize> {
        self.match_items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                (!self.excluded(item) && item.match_page.is_some()).then_some(idx)
            })
            .collect()
    }

    pub fn editor_row_has_saved_project(&self, row_idx: usize) -> bool {
        if self.editor_saved_rows.contains(&row_idx) {
            return true;
        }
        self.match_items.get(row_idx).is_some_and(|item| {
            project_path_for_page(&self.config.match_to_dir, &item.raw_page).is_file()
        })
    }

    pub fn editor_adjust_brush(&mut self, delta: i32) {
        let next = (self.editor_brush_radius as i32 + delta)
            .clamp(MIN_BRUSH_RADIUS as i32, MAX_BRUSH_RADIUS as i32) as u32;
        self.editor_brush_radius = next;
    }

    pub fn editor_zoom_by(&mut self, factor: f32) {
        self.editor_zoom = (self.editor_zoom * factor).clamp(0.25, 6.0);
        self.zoom_percent = (self.editor_zoom * 100.0).round() as u32;
    }

    pub fn editor_reset_view(&mut self) {
        self.editor_zoom = 1.0;
        self.zoom_percent = 100;
        self.editor_pan = (0.0, 0.0);
    }

    pub fn editor_toggle_mask_overlay(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        self.show_mask_overlay = !self.show_mask_overlay;
        if self.show_mask_overlay {
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                return editor.sync_dirty_mask_tiles();
            }
        }
        Vec::new()
    }

    pub fn editor_adjust_hardness(&mut self, delta: i32) {
        let next = (self.editor_brush_hardness as i32 + delta).clamp(0, 100);
        self.editor_brush_hardness = next as u32;
    }

    pub fn editor_begin_stroke(
        &mut self,
        mode: BrushStrokeMode,
        x: f32,
        y: f32,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let Some(preview) = self.preview.as_mut() else {
            return (false, Vec::new());
        };
        let Some(editor) = preview.editor.as_mut() else {
            return (false, Vec::new());
        };
        editor.begin_stroke(mode, x, y, radius, hardness, sync_mask)
    }

    pub fn editor_continue_stroke(&mut self, x: f32, y: f32) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let Some(preview) = self.preview.as_mut() else {
            return (false, Vec::new());
        };
        let Some(editor) = preview.editor.as_mut() else {
            return (false, Vec::new());
        };
        editor.continue_stroke(x, y, radius, hardness, sync_mask)
    }

    pub fn editor_end_stroke(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        let sync_mask = self.show_mask_overlay;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            return editor.end_stroke(sync_mask);
        }
        Vec::new()
    }

    pub fn editor_undo(&mut self) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let sync_mask = self.show_mask_overlay;
        let Some(preview) = self.preview.as_mut() else {
            return (false, Vec::new());
        };
        let Some(editor) = preview.editor.as_mut() else {
            return (false, Vec::new());
        };
        let (ok, dropped) = editor.undo(sync_mask);
        if ok {
            self.status_message = "已撤销".to_string();
        }
        (ok, dropped)
    }

    pub fn save_current_editor_page(&mut self) -> Result<PathBuf, String> {
        let raw_root = self.config.match_to_dir.clone();
        let Some(preview) = self.preview.as_mut() else {
            return Err("当前没有打开编辑中的页面".to_string());
        };
        let Some(editor) = preview.editor.as_mut() else {
            return Err("当前预览不支持编辑保存".to_string());
        };
        let png_path = editor
            .saved_output_path
            .clone()
            .unwrap_or_else(|| output_png_path_for_page(&raw_root, &editor.raw_page));
        let mrp_path = project_path_for_page(&raw_root, &editor.raw_page);
        if let Some(parent) = png_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("无法创建成图输出目录: {e}"))?;
        }
        let flattened = editor.compose_flattened_rgb();
        flattened
            .save(&png_path)
            .map_err(|e| format!("保存成图失败: {e}"))?;

        let (w, h) = editor.dimensions();
        let meta = ProjectMeta {
            version: 1,
            raw_path: editor.raw_page.path.clone(),
            raw_region: editor.raw_page.region,
            top_path: editor.top_page.as_ref().map(|p| p.path.clone()),
            width: w,
            height: h,
            saved_png_path: Some(png_path.clone()),
            edited: true,
        };
        save_lightweight_project(
            &mrp_path,
            &meta,
            &editor.top,
            &editor.mask,
            editor.review_text.as_ref(),
        )
        .map_err(|e| format!("保存轻量化工程 (.mrp) 失败: {e}"))?;

        let row_idx = editor.row_idx;
        editor.dirty = false;
        editor.from_project = true;
        editor.saved_output_path = Some(png_path.clone());
        self.editor_saved_rows.insert(row_idx);
        self.editor_last_saved_path = Some(png_path.clone());
        self.error_message = None;
        self.status_message = format!("已保存：{}", png_path.display());
        Ok(png_path)
    }

    pub fn editor_navigate_to(&mut self, target_row: usize, auto_save: bool) {
        if self.run_state.is_running {
            return;
        }
        if auto_save && self.preview.as_ref().and_then(|p| p.editor.as_ref()).is_some() {
            if let Err(err) = self.save_current_editor_page() {
                self.error_message = Some(err.clone());
                self.status_message = format!("自动保存失败：{err}");
                return;
            }
        }
        self.selected_row = Some(target_row);
        self.compare_raw_only = false;
        let force_no_mask = self.blank_patch();
        self.run_preview_job(target_row, force_no_mask);
    }

    pub fn editor_step_page(&mut self, forward: bool) {
        let rows = self.editable_rows();
        if rows.is_empty() {
            return;
        }
        let cur_row = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref().map(|e| e.row_idx))
            .or(self.selected_row)
            .unwrap_or(rows[0]);
        let pos = rows.iter().position(|&r| r == cur_row).unwrap_or(0);
        let next_pos = if forward {
            if pos + 1 < rows.len() {
                pos + 1
            } else {
                // Already on the last page: still auto-save it cleanly.
                if let Err(err) = self.save_current_editor_page() {
                    self.error_message = Some(err);
                } else {
                    self.status_message = "已是最后一页，当前页已自动保存导出 PNG + 轻量工程".to_string();
                }
                return;
            }
        } else if pos > 0 {
            pos - 1
        } else {
            return;
        };
        let target_row = rows[next_pos];
        let auto_save = self.editor_auto_save_on_switch;
        self.editor_navigate_to(target_row, auto_save);
    }

    pub fn open_editor_for_row(&mut self, row_idx: usize) {
        self.active_tab = ActiveTab::Editor;
        self.drawer_open = false;
        self.selected_row = Some(row_idx);
        self.selected_candidate = None;
        self.compare_raw_only = false;
        self.run_preview_job(row_idx, self.blank_patch());
    }

    pub fn ensure_editor_queue_from_folders(&mut self) {
        if !self.match_items.is_empty() {
            return;
        }
        if !self.config.match_to_dir.is_dir() || !self.config.match_from_dir.is_dir() {
            return;
        }
        let Ok(raw_pages) =
            scan_pages(&self.config.match_to_dir, self.config.match_from_son, true)
        else {
            return;
        };
        let Ok(candidate_pages) =
            scan_pages(&self.config.match_from_dir, self.config.match_from_son, true)
        else {
            return;
        };
        if raw_pages.is_empty() || candidate_pages.is_empty() {
            return;
        }
        // Prefer exact filename-stem matching (ignoring extension); fall back to page order
        // only when no filenames match so users can open Editor directly from any two folders.
        let by_name = match_by_name(&raw_pages, &candidate_pages).ok();
        let use_items = match by_name {
            Some(items) if items.iter().any(|i| i.match_page.is_some()) => Some(items),
            _ => match_by_order(&raw_pages, &candidate_pages).ok(),
        };
        if let Some(items) = use_items {
            self.raw_pages = raw_pages;
            self.candidate_pages = candidate_pages;
            self.match_items = items;
            self.match_stats = MatchStats::from_items(&self.match_items);
            self.selected_row = self.editable_rows().first().copied();
        }
    }

    pub fn switch_tab(&mut self, tab: ActiveTab) {
        if self.active_tab == ActiveTab::Editor && tab != ActiveTab::Editor {
            // Release warm render worker when leaving Editor so GPU VRAM/RAM is freed.
            self.editor_worker_tx = None;
            self.editor_worker_cfg_key = None;
            self.compare_raw_only = false;
        }
        self.active_tab = tab;
        self.drawer_open = false;
        self.open_settings_dropdown = None;
        if tab == ActiveTab::Editor && !self.run_state.is_running {
            self.ensure_editor_queue_from_folders();
            let need_load = self.preview.as_ref().and_then(|p| p.editor.as_ref()).is_none();
            if need_load {
                let rows = self.editable_rows();
                let target = self
                    .selected_row
                    .filter(|r| rows.contains(r))
                    .or_else(|| rows.first().copied());
                if let Some(row) = target {
                    self.selected_row = Some(row);
                    self.run_preview_job(row, false);
                }
            }
        }
    }

    pub fn close_editor(&mut self) {
        self.preview_open = false;
        self.preview = None;
        self.compare_raw_only = false;
        self.editor_worker_tx = None;
        self.editor_worker_cfg_key = None;
        if self.active_tab == ActiveTab::Editor {
            self.active_tab = ActiveTab::Remake;
        }
    }

    pub fn excluded(&self, item: &MatchItem) -> bool {
        self.excluded.contains(&page_id_from_ref(&item.raw_page))
    }

    pub fn restore_pair(&mut self, idx: usize) {
        if self.run_state.is_running {
            return;
        }
        if let Some(item) = self.match_items.get(idx) {
            self.excluded.remove(&page_id_from_ref(&item.raw_page));
            self.reset_batch_history();
            self.status_message = format!("第 {} 页已恢复原配对状态", idx + 1);
        }
    }

    pub fn alignment_review(&self,idx:usize)->bool{
        let has_review_warning = self.page_reports.get(&idx).is_some_and(|reports| {
            reports
                .iter()
                .any(|r| r.warning_codes.iter().any(|w| warning_requires_review(w)))
        });
        let has_bad_grade = self
            .page_alignment_metrics(idx)
            .is_some_and(|m| m.quality_grade != AlignmentQualityGrade::Good);
        has_review_warning || has_bad_grade
    }

    pub fn page_alignment_metrics(&self, idx: usize) -> Option<&AlignmentMetrics> {
        self.page_reports.get(&idx).and_then(|reports| {
            reports
                .iter()
                .rev()
                .find_map(|r| r.alignment_metrics.as_ref())
        })
    }

    pub fn page_review_reasons(&self, idx: usize) -> Vec<String> {
        let mut reasons: Vec<String> = Vec::new();
        let mut push_unique = |label: String| {
            if !reasons.iter().any(|existing| existing == &label) {
                reasons.push(label);
            }
        };
        if let Some(reports) = self.page_reports.get(&idx) {
            for r in reports {
                for w in &r.warning_codes {
                    if w == WARN_MASK_EMPTY || w.starts_with("自动蒙版为空") {
                        push_unique("空蒙版".to_string());
                    } else if w == WARN_ALIGN_FALLBACK {
                        push_unique("对齐回退".to_string());
                    } else if w == WARN_MASK_EXCESSIVE_DIFF {
                        push_unique("蒙版差异过大".to_string());
                    } else if w == WARN_ALIGN_NEEDS_REVIEW || w.starts_with("对齐需复核") {
                        push_unique("对齐需复核".to_string());
                    } else if w.starts_with("overlay.") {
                        push_unique(match w.as_str(){
                            "overlay.source_left"=>"可能仍有原文字迹",
                            "overlay.translation_missing"=>"可能漏贴译文",
                            "overlay.no_layout"=>"版面检测为空",
                            _=>"局部对齐不可靠，请核对覆盖区域",
                        }.to_string());
                    } else if warning_requires_review(w) {
                        push_unique(w.clone());
                    }
                }
            }
        }
        if let Some(m) = self.page_alignment_metrics(idx) {
            if m.quality_grade != AlignmentQualityGrade::Good {
                push_unique("对齐需复核".to_string());
            }
        }
        if self
            .match_items
            .get(idx)
            .is_some_and(|item| item.status() == MatchStatus::NeedsReview)
        {
            push_unique("匹配需复核".to_string());
        }
        if self
            .page_outcomes
            .get(&idx)
            .is_some_and(|o| o.status == PageOutcomeStatus::NeedsReview)
            && reasons.is_empty()
        {
            reasons.push("需复核".to_string());
        }
        reasons
    }

    pub fn page_needs_review(&self, idx: usize) -> bool {
        let outcome_review = self
            .page_outcomes
            .get(&idx)
            .is_some_and(|o| o.status == PageOutcomeStatus::NeedsReview);
        let match_review = self
            .match_items
            .get(idx)
            .is_some_and(|item| item.status() == MatchStatus::NeedsReview);
        outcome_review || self.alignment_review(idx) || match_review
    }

    pub fn model_device_statuses(&self) -> Vec<ModelDeviceStatus> {
        let diagnostics = self.session_manager.session_diagnostics();
        let models: [(&'static str, &'static str, bool); 6] = [
            ("匹配 (ResNet50)", "matcher_resnet50.onnx", false),
            ("气泡分割 (UNet)", "bubble_unet.onnx", false),
            ("文字检测 (CTD)", "ctd.onnx", false),
            ("特征对齐 (XFeat)", "xfeat_backbone.onnx", true),
            ("Koharu 高清直覆", "koharu.safetensors", false),
            ("RoMa V2 分镜校准","roma.pt",false),
        ];
        models
            .into_iter()
            .map(|(label, file_name, needs_data)| {
                let file_ready = if needs_data {
                    model_present(file_name) && model_present("xfeat_backbone.onnx.data")
                } else {
                    model_present(file_name)
                };
                let matched_diag = diagnostics.iter().rev().find(|d| {
                    d.model_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(file_name))
                });
                if let Some(diag) = matched_diag {
                    let device_label = match diag.actual_device {
                        ActualDevice::DirectMl => "DirectML".to_string(),
                        ActualDevice::Cpu => "CPU".to_string(),
                        ActualDevice::Unknown => "未知".to_string(),
                    };
                    ModelDeviceStatus {
                        label,
                        file_ready,
                        device_label,
                        device_warning: diag.device_warning.clone(),
                        is_fallback: diag.device_warning.is_some(),
                    }
                } else {
                    ModelDeviceStatus {
                        label,
                        file_ready,
                        device_label: if file_ready {
                            "就绪 · 未加载".to_string()
                        } else {
                            "缺失".to_string()
                        },
                        device_warning: None,
                        is_fallback: false,
                    }
                }
            })
            .collect()
    }

    pub fn included(&self, item: &MatchItem) -> bool {
        item.match_page.is_some() && !self.excluded(item)
    }

    pub fn exclude_pair(&mut self, idx: usize) {
        if self.run_state.is_running {
            return;
        }
        let Some(item) = self.match_items.get(idx) else {
            return;
        };
        self.excluded.insert(page_id_from_ref(&item.raw_page));
        self.reset_batch_history();
        self.status_message = format!("第 {} 页已排除", idx + 1);
    }

    pub fn run_batch_job(&mut self, no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        if !self.match_items.iter().any(|item| self.included(item)) {
            self.error_message = Some("没有可合成的已匹配页面".to_string());
            return;
        }
        if no_mask && matches!(self.effective_output(), OutputMode::DirectImage) {
            let msg = "空白蒙版工程（no_mask）禁止直接导出普通图片（会导出纯底图），请改用原生 PSD 或分层包导出"
                .to_string();
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        let mut active=self.config.clone();
        active.matcher_model=MatcherModel::ResNet50;
        if no_mask {active.segment_model=SegmentModel::ResNetUNet;active.enable_bubble_upscale=false;}
        let blockers=unavailable_capability_warnings(&active);
        if !blockers.is_empty() {
            let msg = format!("已阻止批量导出：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }

        let indexed_pages: Vec<(usize, PagePlan)> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(row_idx, item)| {
                if !self.included(item) {
                    return None;
                }
                item.match_page.as_ref().map(|m| {
                    (
                        row_idx,
                        PagePlan {
                            raw: PageRecord::from_page_ref(
                                &item.raw_page,
                                "raw",
                                item.raw_page.path.clone(),
                                item.raw_page.content_fingerprint.clone(),
                            ),
                            matched: Some(PageRecord::from_page_ref(
                                m,
                                "cand",
                                m.path.clone(),
                                m.content_fingerprint.clone(),
                            )),
                            decision: item.decision.clone(),
                            no_mask,
                        },
                    )
                })
            })
            .collect();
        self.spawn_batch_pages(indexed_pages, no_mask, false);
    }

    fn spawn_batch_pages(
        &mut self,
        indexed_pages: Vec<(usize, PagePlan)>,
        no_mask: bool,
        is_retry: bool,
    ) {
        let page_plans: Vec<PagePlan> = indexed_pages.iter().map(|(_, p)| p.clone()).collect();
        if page_plans.iter().any(|p| {
            !p.raw.path.starts_with(&self.config.match_to_dir)
                || p.raw
                    .path
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
        }) {
            self.error_message = Some("输入路径与当前目录不符，请重新匹配".into());
            return;
        }
        let frozen_plan =
            match self.freeze_job_plan(if is_retry { "retry" } else { "batch" }, page_plans) {
                Ok(p) => p,
                Err(msg) => {
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    return;
                }
            };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let cfg = cfg_v2.to_legacy();
        let persisted_path = frozen_plan.output_root.join(".manga_batch_state.json");
        let persisted_record_init = PersistedJobRecord::from_plan(&frozen_plan);
        self.last_batch_persisted_path = Some(persisted_path.clone());
        if !is_retry {
            self.last_job_plan = Some(frozen_plan.clone());
            self.page_outcomes.clear();
            self.page_reports.clear();
        }
        self.save_settings();
        self.error_message = None;
        self.active_job_id = self.active_job_id.wrapping_add(1);
        let job_id = self.active_job_id;
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.pause_flag.store(false, Ordering::Relaxed);
        if self.batch_lifecycle.is_terminal() {
            if let Ok(idle) = self.batch_lifecycle.transition(BatchLifecycleState::Idle) {
                self.batch_lifecycle = idle;
            }
        }
        if let Ok(queued) = self.batch_lifecycle.transition(BatchLifecycleState::Queued) {
            self.batch_lifecycle = queued;
        }
        if let Ok(running) = self
            .batch_lifecycle
            .transition(BatchLifecycleState::Running)
        {
            self.batch_lifecycle = running;
        }
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: indexed_pages.len(),
            current_name: String::new(),
            elapsed_ms: 0,
        };
        self.status_message = if is_retry {
            format!("正在仅重试 {} 个失败页...", indexed_pages.len())
        } else if no_mask {
            "正在执行贴图蒙版批量合成...".to_string()
        } else {
            "正在执行自动重置批量合成...".to_string()
        };

        let tx = self.event_tx.clone();
        let cancel = self.cancel_flag.clone();
        let pause = self.pause_flag.clone();
        let session_manager = Arc::clone(&self.session_manager);
        let capabilities = self.capabilities.clone();
        let plan_for_worker = frozen_plan;

        std::thread::spawn(move || {
            let start = Instant::now();
            let mut engine =
                match capabilities.build_render_engine(&session_manager, &cfg_v2, no_mask, None) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::JobError {
                            job_id: Some(job_id),
                            preview_seq: None,
                            message: format!("渲染引擎初始化失败: {e}"),
                            fatal: is_fatal_batch_error(&e),
                        });
                        return;
                    }
                };
            let ctx = RunContext::with_cancel(cancel.clone());
            let total = indexed_pages.len();
            let mut results = Vec::with_capacity(total);
            let mut outcomes = Vec::with_capacity(total);
            let mut persisted = persisted_record_init;
            let weights = if no_mask {
                Some("blank".to_string())
            } else {
                manga_core::adapters::resolve_model_path("bubble_unet.onnx", None)
                    .and_then(|p| manga_core::split::compute_file_fingerprint(&p).ok())
            };
            let mut files=Vec::new();
            if !matches!(cfg.align_mode,AlignMode::DirectResize) {files.extend(["xfeat_backbone.onnx","xfeat_backbone.onnx.data"]);}
            if !no_mask {
                if cfg.segment_model!=SegmentModel::ResNetUNet {files.push("ctd.onnx");}
                if cfg.enable_bubble_upscale {files.push("mangajanai_x2.onnx");}
                if cfg.koharu_layout {files.push("koharu.safetensors");if cfg.roma_refine {files.push("roma.pt");}}
            }
            let optional_weights:Vec<_>=files.into_iter().map(|name|(name,
                manga_core::adapters::resolve_model_path(name,None).and_then(|p|manga_core::split::compute_file_fingerprint(&p).ok()))).collect();
            persisted.config_fingerprint = format!("v6:{cfg_v2:?}:{weights:?}:{optional_weights:?}");
            if let Ok(Some(old)) =
                manga_core::application::load_persisted_job_record(&persisted_path)
            {
                if old.config_fingerprint == persisted.config_fingerprint
                    && old.algorithm_signature == persisted.algorithm_signature
                    && weights.is_some()
                {
                    persisted.pages = old.pages;
                }
            }
            let mut has_failed = false;
            let exporter = manga_core::bootstrap::output_exporter(&cfg);
            let ext = match cfg.output_format {
                OutputFormat::Png => "png",
                OutputFormat::Jpg => "jpg",
                OutputFormat::Webp => "webp",
            };

            // Rendezvous channel: at most one additional page can be decoded while rendering.
            let (sender, receiver) = flume::bounded(0);
            let decode_ctx = RunContext::with_cancel(cancel.clone());
            let queue = indexed_pages.clone();
            let prior = persisted.clone();
            let root = plan_for_worker.output_root.clone();
            let stop = cancel.clone();
            let paused = pause.clone();
            std::thread::spawn(move || {
                use manga_core::application::checkpoint::{reusable, verify_sources};
                for (_, page) in queue {
                    while paused.load(Ordering::Relaxed)
                        && !stop.load(Ordering::Relaxed)
                        && !sender.is_disconnected()
                    {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    if stop.load(Ordering::Relaxed) || sender.is_disconnected() {
                        break;
                    }
                    let decoded = verify_sources(&page).and_then(|_| {
                        if prior.pages.iter().any(|e| reusable(&page, &root, e)) {
                            return Ok(None);
                        }
                        manga_core::application::render::decode_pair(&page, &decode_ctx).map(Some)
                    });
                    if sender.send(decoded).is_err() {
                        break;
                    }
                }
            });
            for (idx, (row_idx, page_plan)) in indexed_pages.iter().enumerate() {
                while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(WorkerEvent::BatchCancelled {
                        job_id,
                        elapsed_ms: start.elapsed().as_millis(),
                    });
                    return;
                }
                let page_id = page_plan.raw.page_id();
                let page_start = Instant::now();
                let decoded = match receiver.recv() {
                    Ok(d) => d,
                    Err(_) if cancel.load(Ordering::Relaxed) => {
                        let _ = tx.send(WorkerEvent::BatchCancelled {
                            job_id,
                            elapsed_ms: start.elapsed().as_millis(),
                        });
                        return;
                    }
                    Err(_) => {
                        let _ = tx.send(WorkerEvent::JobError {
                            job_id: Some(job_id),
                            preview_seq: None,
                            message: "解码线程异常退出".into(),
                            fatal: true,
                        });
                        return;
                    }
                };
                let pair = match decoded {
                    Ok(None) => {
                        let entry = persisted
                            .pages
                            .iter()
                            .find(|e| e.page_id == page_id)
                            .expect("verified checkpoint");
                        let mut outcome = entry.outcome.clone();
                        let reports:Vec<StageReport> = entry.reports_json.as_deref()
                            .and_then(|json|serde_json::from_str(json).ok()).unwrap_or_default();
                        if reports.is_empty() && outcome.message.as_deref().is_some_and(|msg|msg.split("; ").any(warning_requires_review)) {
                            outcome.status=PageOutcomeStatus::NeedsReview;
                        }
                        results.push(PageResult {
                            display_name: page_plan.raw.display_name.clone(),
                            output_path: entry.output_paths[0].clone(),
                            elapsed_ms: 0,
                            warning: Some("断点校验通过，已复用".into()),
                        });
                        outcomes.push(outcome.clone());
                        let _ = tx.send(WorkerEvent::BatchPageFinished {
                            job_id,
                            row_idx: *row_idx,
                            outcome,
                            reports,
                        });
                        let _ = tx.send(WorkerEvent::BatchProgress {
                            job_id,
                            progress: BatchProgress {
                                done: idx + 1,
                                total,
                                current_name: page_plan.raw.display_name.clone(),
                                elapsed_ms: start.elapsed().as_millis(),
                            },
                        });
                        continue;
                    }
                    Ok(Some(pair)) => Ok(pair),
                    Err(e) => Err(e),
                };
                let layers = match pair.and_then(|(base, top)| {
                    engine.render_page(&base, &top, page_plan, &cfg_v2, &ctx)
                }) {
                    Ok(l) => l,
                    Err(e) => {
                        let elapsed_ms = page_start.elapsed().as_millis();
                        if e.code == ErrorCode::Cancelled {
                            let _ = tx.send(WorkerEvent::BatchCancelled {
                                job_id,
                                elapsed_ms: start.elapsed().as_millis(),
                            });
                            return;
                        }
                        let fatal = is_fatal_batch_error(&e);
                        let outcome = PageOutcome {
                            page_id: page_id.clone(),
                            status: PageOutcomeStatus::Failed,
                            output_paths: Vec::new(),
                            error_code: Some(e.code),
                            message: Some(e.message.clone()),
                            retryable: !fatal,
                            elapsed_ms,
                        };
                        persisted.upsert_page(PersistedPageEntry {
                            reports_json: None,
                            page_id,
                            input_fingerprint: resolve_page_input_fingerprint(
                                &plan_for_worker,
                                page_plan,
                            ),
                            outcome: outcome.clone(),
                            output_paths: Vec::new(),
                        });
                        if let Err(err) = save_persisted_job_record(&persisted_path, &persisted) {
                            let _ = tx.send(WorkerEvent::JobError {
                                job_id: Some(job_id),
                                preview_seq: None,
                                message: err.to_string(),
                                fatal: true,
                            });
                            return;
                        }
                        outcomes.push(outcome.clone());
                        let _ = tx.send(WorkerEvent::BatchPageFinished {
                            job_id,
                            row_idx: *row_idx,
                            outcome,
                            reports: Vec::new(),
                        });
                        has_failed = true;
                        if fatal {
                            let _ = tx.send(WorkerEvent::JobError {
                                job_id: Some(job_id),
                                preview_seq: None,
                                message: format!("整批致命错误，已停批: {e}"),
                                fatal: true,
                            });
                            return;
                        }
                        let _ = tx.send(WorkerEvent::BatchProgress {
                            job_id,
                            progress: BatchProgress {
                                done: idx + 1,
                                total,
                                current_name: page_plan.raw.display_name.clone(),
                                elapsed_ms: start.elapsed().as_millis(),
                            },
                        });
                        continue;
                    }
                };
                let warnings: Vec<String> = layers
                    .reports
                    .iter()
                    .flat_map(|r| r.warning_codes.iter().cloned())
                    .collect();
                let warning = if warnings.is_empty() {
                    None
                } else {
                    Some(warnings.join("; "))
                };

                let display_name = &page_plan.raw.display_name;
                let target = OutputPlan {
                    page_id: page_id.clone(),
                    output_root: plan_for_worker.output_root.clone(),
                    relative_path: page_plan
                        .raw
                        .path
                        .strip_prefix(&cfg.match_to_dir)
                        .expect("validated input root")
                        .to_owned(),
                    format_ext: ext.into(),
                    jpeg_quality: cfg.jpeg_quality,
                    conflict_policy: ConflictPolicy::FailOnConflict,
                };
                let export_res = exporter
                    .export(&layers, &target, &ctx)
                    .map_err(|err| err.to_string())
                    .and_then(|manifest| {
                        manifest
                            .written_files
                            .first()
                            .cloned()
                            .map(|first| (first, manifest.written_files))
                            .ok_or_else(|| "导出器未返回任何文件".to_string())
                    });
                match export_res {
                    Ok((output_path, files)) => {
                        if matches!(cfg.output_mode, OutputMode::DirectImage) {
                            let raw_ref = PageRef {
                                path: page_plan.raw.path.clone(),
                                region: page_plan.raw.region,
                                display_name: page_plan.raw.display_name.clone(),
                                source_root_id: page_plan.raw.source_root_id.clone(),
                                relative_path: target.relative_path.clone(),
                                content_fingerprint: page_plan.raw.content_fingerprint.clone(),
                            };
                            let mrp_path = project_path_for_page(&cfg.match_to_dir, &raw_ref);
                            let (w, h) = layers.base.dimensions();
                            let mask_for_mrp = layers
                                .mask
                                .clone()
                                .unwrap_or_else(|| GrayImage::from_pixel(w, h, Luma([0])));
                            let meta = ProjectMeta {
                                version: 1,
                                raw_path: page_plan.raw.path.clone(),
                                raw_region: page_plan.raw.region,
                                top_path: page_plan.matched.as_ref().map(|m| m.path.clone()),
                                width: w,
                                height: h,
                                saved_png_path: Some(output_path.clone()),
                                edited: false,
                            };
                            let _ = save_lightweight_project(
                                &mrp_path,
                                &meta,
                                &layers.top,
                                &mask_for_mrp,
                                layers.review_text.as_ref(),
                            );
                        }
                        let elapsed_ms = page_start.elapsed().as_millis();
                        let outcome = PageOutcome {
                            page_id: page_id.clone(),
                            status: if layers.reports.iter().any(|r|r.warning_codes.iter().any(|w|warning_requires_review(w)) ||
                                r.alignment_metrics.as_ref().is_some_and(|m|m.quality_grade!=AlignmentQualityGrade::Good)) {
                                PageOutcomeStatus::NeedsReview
                            } else { PageOutcomeStatus::Succeeded },
                            output_paths: files.clone(),
                            error_code: None,
                            message: warning.clone(),
                            retryable: false,
                            elapsed_ms,
                        };
                        persisted.upsert_page(PersistedPageEntry {
                            reports_json: serde_json::to_string(&layers.reports).ok(),
                            page_id,
                            input_fingerprint: manga_core::application::checkpoint::receipt(
                                page_plan,
                                &plan_for_worker.output_root,
                                &files,
                            ),
                            outcome: outcome.clone(),
                            output_paths: files.clone(),
                        });
                        if let Err(err) = save_persisted_job_record(&persisted_path, &persisted) {
                            let _ = tx.send(WorkerEvent::JobError {
                                job_id: Some(job_id),
                                preview_seq: None,
                                message: err.to_string(),
                                fatal: true,
                            });
                            return;
                        }
                        outcomes.push(outcome.clone());
                        results.push(PageResult {
                            display_name: display_name.clone(),
                            output_path,
                            elapsed_ms,
                            warning,
                        });
                        let _ = tx.send(WorkerEvent::BatchPageFinished {
                            job_id,
                            row_idx: *row_idx,
                            outcome,
                            reports: layers.reports,
                        });
                        let _ = tx.send(WorkerEvent::BatchProgress {
                            job_id,
                            progress: BatchProgress {
                                done: idx + 1,
                                total,
                                current_name: display_name.clone(),
                                elapsed_ms: start.elapsed().as_millis(),
                            },
                        });
                    }
                    Err(e) => {
                        let elapsed_ms = page_start.elapsed().as_millis();
                        let outcome = PageOutcome {
                            page_id: page_id.clone(),
                            status: PageOutcomeStatus::Failed,
                            output_paths: Vec::new(),
                            error_code: Some(ErrorCode::Io),
                            message: Some(e.clone()),
                            retryable: true,
                            elapsed_ms,
                        };
                        persisted.upsert_page(PersistedPageEntry {
                            reports_json: None,
                            page_id,
                            input_fingerprint: resolve_page_input_fingerprint(
                                &plan_for_worker,
                                page_plan,
                            ),
                            outcome: outcome.clone(),
                            output_paths: Vec::new(),
                        });
                        if let Err(err) = save_persisted_job_record(&persisted_path, &persisted) {
                            let _ = tx.send(WorkerEvent::JobError {
                                job_id: Some(job_id),
                                preview_seq: None,
                                message: err.to_string(),
                                fatal: true,
                            });
                            return;
                        }
                        outcomes.push(outcome.clone());
                        has_failed = true;
                        let _ = tx.send(WorkerEvent::BatchPageFinished {
                            job_id,
                            row_idx: *row_idx,
                            outcome,
                            reports: layers.reports,
                        });
                        let _ = tx.send(WorkerEvent::BatchProgress {
                            job_id,
                            progress: BatchProgress {
                                done: idx + 1,
                                total,
                                current_name: display_name.clone(),
                                elapsed_ms: start.elapsed().as_millis(),
                            },
                        });
                    }
                }
            }
            let final_state = if has_failed {
                BatchLifecycleState::PartialFailed
            } else {
                BatchLifecycleState::Completed
            };
            let _ = tx.send(WorkerEvent::BatchFinished {
                job_id,
                results,
                outcomes,
                final_state,
                elapsed_ms: start.elapsed().as_millis(),
            });
        });
    }

    pub fn rename_included(&self, item: &MatchItem) -> bool {
        !self.excluded(item)
            && (item.match_page.is_some() || (self.config.rename_copy && !item.is_locked()))
    }

    pub fn run_rename_job(&mut self) {
        if self.run_state.is_running {
            return;
        }
        let items: Vec<RenameItem> = self
            .match_items
            .iter()
            .filter(|item| self.rename_included(item))
            .map(|item| RenameItem {
                raw: item.raw_page.clone(),
                matched: item.match_page.clone(),
            })
            .collect();

        if items.is_empty() {
            self.error_message = Some("没有可重命名的页面记录".to_string());
            return;
        }
        let keep_unmatched = self.config.rename_copy;
        self.last_rename_report = None;
        self.save_settings();
        self.error_message = None;
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: items.len(),
            current_name: "重命名整理".to_string(),
            elapsed_ms: 0,
        };
        let raw_dir = self.config.match_to_dir.clone();
        let top_dir = self.config.match_from_dir.clone();
        let custom_output_dir = self.rename_output_dir.clone();
        if let Some(ref custom_dir) = custom_output_dir {
            let norm = |p: &Path| {
                p.canonicalize()
                    .unwrap_or_else(|_| p.to_path_buf())
                    .to_string_lossy()
                    .to_ascii_lowercase()
            };
            let target_key = norm(custom_dir);
            if target_key == norm(&raw_dir) || target_key == norm(&top_dir) {
                let msg = "命名输出文件夹不能与底图或上层图目录相同，请选择另一个文件夹".to_string();
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                self.run_state.is_running = false;
                return;
            }
        }
        let tx = self.event_tx.clone();

        std::thread::spawn(move || {
            let output_root = match custom_output_dir {
                Some(dir) => match std::fs::create_dir_all(&dir) {
                    Ok(()) => dir,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!(
                            "无法创建命名输出目录：{e}"
                        )));
                        return;
                    }
                },
                None => match reserve_rename_dir(&raw_dir) {
                    Ok(dir) => dir,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!(
                            "无法创建命名输出目录：{e}"
                        )));
                        return;
                    }
                },
            };
            match execute_rename_pages(
                &items,
                &output_root,
                keep_unmatched,
                ConflictPolicy::FailOnConflict,
            ) {
                Ok(report) => {
                    let _ = tx.send(WorkerEvent::RenameFinished(report));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("重命名失败: {e}")));
                }
            }
        });
    }

    pub fn poll_events(&mut self) -> bool {
        self.poll_channels()
    }

    pub fn poll_channels(&mut self) -> bool {
        let mut changed = false;
        while let Ok(ev) = self.event_rx.try_recv() {
            match ev {
                WorkerEvent::FolderPicked { raw, result } => {
                    self.folder_pending = false;
                    changed = true;
                    match result {
                        Ok(Some(folder)) if !self.run_state.is_running => {
                            self.change_folder(folder, raw);
                            self.save_settings();
                            if self.active_tab == ActiveTab::Editor {
                                self.ensure_editor_queue_from_folders();
                                if let Some(row) = self.editable_rows().first().copied() {
                                    self.selected_row = Some(row);
                                    self.run_preview_job(row, false);
                                }
                            }
                        }
                        Ok(Some(_)) => self.error_message = Some("任务进行中，未更改目录".into()),
                        Ok(None) => (),
                        Err(e) => self.error_message = Some(e),
                    }
                }
                WorkerEvent::RenameOutputFolderPicked(result) => {
                    self.folder_pending = false;
                    changed = true;
                    match result {
                        Ok(Some(folder)) if !self.run_state.is_running => {
                            self.rename_output_dir = Some(folder.clone());
                            self.error_message = None;
                            self.status_message =
                                format!("已设置命名输出文件夹：{}", folder.display());
                        }
                        Ok(_) => {}
                        Err(msg) => {
                            self.error_message = Some(msg.clone());
                            self.status_message = format!("错误：{msg}");
                        }
                    }
                }
                WorkerEvent::EnvHealthChecked(result) => {
                    if !self.run_state.is_running && self.error_message.is_none() {
                        changed = true;
                        match result {
                            Ok(_) => {
                                if self.status_message.starts_with("就绪") {
                                    self.status_message =
                                        "环境就绪 · Koharu + RoMa 可用".to_string();
                                }
                            }
                            Err(msg) => {
                                self.error_message = Some(format!("环境体检未通过：{msg}"));
                                self.status_message = format!("环境缺失：{msg}");
                            }
                        }
                    }
                }
                WorkerEvent::MatchProgress(prog) => {
                    changed = true;
                    self.run_state.progress_done = prog.done;
                    self.run_state.progress_total = prog.total;
                    self.run_state.current_name = prog.stage;
                }
                WorkerEvent::MatchFinished {
                    raw_pages,
                    candidate_pages,
                    items,
                    raw_embeddings,
                    cand_embeddings,
                    similarity_matrix,
                    cache_hits,
                    cache_total,
                    elapsed_ms,
                } => {
                    changed = true;
                    self.raw_pages = raw_pages;
                    self.candidate_pages = candidate_pages;
                    self.cached_raw_embeddings = Some(raw_embeddings);
                    self.cached_cand_embeddings = Some(cand_embeddings);
                    self.cached_similarity_matrix = Some(similarity_matrix);
                    let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                    self.reset_batch_history();
                    self.selected_candidate = None;
                    self.match_items = items;
                    self.match_stats = MatchStats::from_items(&self.match_items);
                    self.selected_row = if self.match_items.is_empty() {
                        None
                    } else {
                        Some(0)
                    };
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    self.status_message = format!(
                        "匹配完成：{matched_cnt}/{} 页（自动 {} · 待复核 {} · 人工 {} · 缓存命中 {cache_hits}/{cache_total} · 耗时 {elapsed_ms} ms）",
                        self.match_items.len(),
                        self.match_stats.auto_accepted_count,
                        self.match_stats.needs_review_count,
                        self.match_stats.manual_count,
                    );
                }
                WorkerEvent::BatchProgress { job_id, progress } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    self.run_state.progress_done = progress.done;
                    self.run_state.progress_total = progress.total;
                    self.run_state.current_name = progress.current_name;
                    self.run_state.elapsed_ms = progress.elapsed_ms;
                }
                WorkerEvent::BatchPageFinished {
                    job_id,
                    row_idx,
                    outcome,
                    reports,
                } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    self.page_outcomes.insert(row_idx, outcome);
                    if !reports.is_empty() {
                        self.page_reports.insert(row_idx, reports);
                    }
                }
                WorkerEvent::BatchCancelled { job_id, elapsed_ms } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    if self.batch_lifecycle != BatchLifecycleState::Cancelling {
                        if let Ok(c) = self
                            .batch_lifecycle
                            .transition(BatchLifecycleState::Cancelling)
                        {
                            self.batch_lifecycle = c;
                        }
                    }
                    if let Ok(done) = self
                        .batch_lifecycle
                        .transition(BatchLifecycleState::Cancelled)
                    {
                        self.batch_lifecycle = done;
                    }
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    self.status_message = format!("任务已在安全边界取消（耗时 {elapsed_ms} ms）");
                }
                WorkerEvent::BatchFinished {
                    job_id,
                    results,
                    outcomes,
                    final_state,
                    elapsed_ms,
                } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    let count = results.len();
                    let failed_cnt = outcomes
                        .iter()
                        .filter(|o| o.status == PageOutcomeStatus::Failed)
                        .count();
                    let empty = outcomes
                        .iter()
                        .filter(|o| o.message.as_deref().unwrap_or("").contains("自动蒙版为空"))
                        .count();
                    self.last_results = results;
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    if let Ok(next) = self.batch_lifecycle.transition(final_state) {
                        self.batch_lifecycle = next;
                    } else {
                        self.batch_lifecycle = final_state;
                    }
                    self.status_message = if failed_cnt > 0 {
                        format!(
                            "批量部分失败：成功 {count} 页 · 失败 {failed_cnt} 页（耗时 {elapsed_ms} ms）"
                        )
                    } else {
                        format!("批量合成完成：{count} 页（总耗时 {elapsed_ms} ms）")
                    };
                    if empty > 0 {
                        self.status_message
                            .push_str(&format!(" · {empty} 页自动蒙版为空，保留底图，请复核"));
                    }
                }
                WorkerEvent::PreviewFinished { seq, data } => {
                    if seq != self.preview_seq {
                        continue;
                    }
                    changed = true;
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = data.elapsed_ms;
                    self.status_message =
                        format!("预览就绪：{}（{} ms）", data.title, data.elapsed_ms);
                    self.preview = Some(data);
                    self.preview_open = true;
                }
                WorkerEvent::RenameFinished(report) => {
                    changed = true;
                    self.run_state.is_running = false;
                    self.run_state.progress_done = report.copied_count;
                    self.last_rename_report = Some(report.clone());
                    self.status_message = format!(
                        "重命名完成：已复制 {} 个文件至 {}",
                        report.copied_count,
                        report.output_dir.display()
                    );
                }
                WorkerEvent::JobError {
                    job_id,
                    preview_seq,
                    message,
                    fatal,
                } => {
                    if let Some(id) = job_id {
                        if id != self.active_job_id {
                            continue;
                        }
                    }
                    if let Some(seq) = preview_seq {
                        if seq != self.preview_seq {
                            continue;
                        }
                    }
                    changed = true;
                    self.run_state.is_running = false;
                    if fatal || job_id.is_some() {
                        if let Ok(next) =
                            self.batch_lifecycle.transition(BatchLifecycleState::Failed)
                        {
                            self.batch_lifecycle = next;
                        }
                    }
                    self.error_message = Some(message.clone());
                    self.status_message = format!("错误：{message}");
                }
                WorkerEvent::Error(msg) => {
                    changed = true;
                    self.run_state.is_running = false;
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                }
            }
        }
        changed
    }

    fn change_folder(&mut self, folder: PathBuf, raw: bool) {
        if self.run_state.is_running {
            return;
        }
        let slot = if raw {
            &mut self.config.match_to_dir
        } else {
            &mut self.config.match_from_dir
        };
        if *slot == folder {
            return;
        }
        *slot = folder;
        self.raw_pages.clear();
        self.candidate_pages.clear();
        self.excluded.clear();
        self.match_items.clear();
        self.cached_raw_embeddings = None;
        self.cached_cand_embeddings = None;
        self.cached_similarity_matrix = None;
        self.match_stats = MatchStats::default();
        self.preview = None;
        self.preview_open = false;
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.selected_row = None;
        self.selected_candidate = None;
        self.reset_batch_history();
        self.status_message = "目录已变更，请重新匹配".into();
    }

    fn reset_batch_history(&mut self) {
        self.last_job_plan = None;
        self.last_batch_persisted_path = None;
        self.last_results.clear();
        self.page_reports.clear();
        self.page_outcomes.clear();
    }

    // A modal Shell dialog pumps Windows messages. Never run it inside a GPUI entity update.
    fn request_folder(
        &mut self,
        raw: bool,
        pick: impl FnOnce() -> Option<PathBuf> + Send + 'static,
    ) {
        if self.folder_pending || self.run_state.is_running {
            return;
        }
        self.folder_pending = true;
        let tx = self.event_tx.clone();
        if let Err(err) = std::thread::Builder::new()
            .name("folder-picker".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(pick))
                    .map_err(|_| "无法打开文件夹选择器，请重试".to_owned());
                let _ = tx.send(WorkerEvent::FolderPicked { raw, result });
            })
        {
            self.folder_pending = false;
            self.error_message = Some(format!("无法启动目录选择器: {err}"));
        }
    }

    pub fn pick_folder_for_raw(&mut self) {
        self.request_folder(true, || {
            rfd::FileDialog::new()
                .set_title("选择底图文件夹")
                .pick_folder()
        });
    }

    pub fn pick_folder_for_top(&mut self) {
        self.request_folder(false, || {
            rfd::FileDialog::new()
                .set_title("选择汉化图文件夹")
                .pick_folder()
        });
    }

    pub fn pick_folder_for_rename_output(&mut self) {
        if self.run_state.is_running || self.folder_pending {
            return;
        }
        self.folder_pending = true;
        self.error_message = None;
        let tx = self.event_tx.clone();
        if let Err(err) = std::thread::Builder::new()
            .name("folder-picker-rename".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rfd::FileDialog::new()
                        .set_title("选择命名输出文件夹")
                        .pick_folder()
                }))
                .map_err(|_| "无法打开文件夹选择器，请重试".to_owned());
                let _ = tx.send(WorkerEvent::RenameOutputFolderPicked(result));
            })
        {
            self.folder_pending = false;
            self.error_message = Some(format!("无法启动目录选择器: {err}"));
        }
    }

    pub fn cycle_blend_mode(&mut self) {
        self.config.blend_mode = match self.config.blend_mode {
            BlendMode::SoftAlpha => BlendMode::Poisson,
            BlendMode::Poisson => BlendMode::SoftAlpha,
        };
        self.save_settings();
    }

    pub fn cycle_output_mode(&mut self) {
        self.config.output_mode = match self.config.output_mode {
            OutputMode::DirectImage => OutputMode::NativePsd,
            OutputMode::NativePsd => OutputMode::LayeredFolder,
            OutputMode::LayeredFolder | OutputMode::PhotoshopCompat => OutputMode::DirectImage,
        };
        self.save_settings();
    }

    pub fn cycle_output_format(&mut self) {
        self.config.output_format = match self.config.output_format {
            OutputFormat::Png => OutputFormat::Jpg,
            OutputFormat::Jpg => OutputFormat::Webp,
            OutputFormat::Webp => OutputFormat::Png,
        };
        self.save_settings();
    }
}

const LEGACY_KNOWN_KEYS: &[&str] = &[
    "match_to_dir",
    "match_from_dir",
    "match_from_son",
    "similar_threshold",
    "use_hungarian_matching",
    "matcher_model",
    "use_gpu_directml",
    "align_mode",
    "segment_model",
    "tiled_inference",
    "tile_size",
    "tile_overlap",
    "extract_non_white_text_alpha",
    "enable_bubble_upscale",
    "repair_residual",
    "koharu_layout",
    "roma_refine",
    "auto_gray",
    "auto_color",
    "blur_filter",
    "color_level",
    "usm_filter",
    "selection_contract",
    "selection_feather",
    "blend_mode",
    "output_mode",
    "output_format",
    "jpeg_quality",
    "ps_action_group",
    "ps_action_name",
    "rename_copy",
    "preserve_bubble_border",
    "enable_nonrigid_refine",
    "align_review_mae_threshold",
];

/// Loads either a v2 ConfigV2 JSON object or a legacy v1 RemakeConfig JSON object,
/// preserving unknown keys and producing migration diagnostics without silently resetting config.
pub fn load_config_v2_from_json(raw: &str) -> Result<ConfigMigrationReport, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("JSON 解析错误: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("配置根节点必须是 JSON 对象".to_string());
    };

    let is_v2 = obj.get("version").and_then(|v| v.as_u64()) == Some(2)
        || (obj.contains_key("matching") && obj.contains_key("align") && obj.contains_key("mask"));

    if is_v2 {
        let cfg: ConfigV2 =
            serde_json::from_value(val).map_err(|e| format!("ConfigV2 反序列化失败: {e}"))?;
        let preserved_unknown_keys: Vec<String> = cfg.unknown_fields.keys().cloned().collect();
        let mut diagnostics = Vec::new();
        if !preserved_unknown_keys.is_empty() {
            diagnostics.push(format!(
                "已保留 {} 个未知配置键：{}",
                preserved_unknown_keys.len(),
                preserved_unknown_keys.join(", ")
            ));
        }
        Ok(ConfigMigrationReport {
            migrated_from_version: cfg.version,
            config: cfg,
            diagnostics,
            preserved_unknown_keys,
        })
    } else {
        let mut known_obj = serde_json::Map::new();
        let mut unknown_fields = BTreeMap::new();
        for (k, v) in obj {
            if LEGACY_KNOWN_KEYS.contains(&k.as_str()) {
                known_obj.insert(k.clone(), v.clone());
            } else {
                let raw_val: RawConfigValue = serde_json::from_value(v.clone())
                    .map_err(|e| format!("保留未知键 `{k}` 失败: {e}"))?;
                unknown_fields.insert(k.clone(), raw_val);
            }
        }
        let legacy: RemakeConfig = serde_json::from_value(serde_json::Value::Object(known_obj))
            .map_err(|e| format!("旧版 RemakeConfig 反序列化失败: {e}"))?;
        Ok(migrate_legacy_config(&legacy, unknown_fields))
    }
}

fn model_present(file: &str) -> bool {
    manga_core::adapters::resolve_model_path(file, None).is_some()
}

pub fn unavailable_capability_warnings_with_registry(
    cfg: &RemakeConfig,
    registry: &CapabilityRegistry,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let has_registry = !registry.all().is_empty();

    let check_cap = |cap_id: &str, filename: &str| -> Option<String> {
        if has_registry {
            if let Some(cap) = registry.get(cap_id) {
                return cap.status.unavailable_reason().map(str::to_string);
            }
        }
        manga_core::bootstrap::verify_optional_model_file(filename, None).err()
    };

    if matches!(cfg.matcher_model, MatcherModel::Dinov2) {
        if let Some(reason) = check_cap(ids::MATCHER_DINOV2, "dinov2_vits14.onnx") {
            warnings.push(format!("匹配模型 DINOv2 暂不可用（{reason}）"));
        }
    }
    if matches!(cfg.segment_model, SegmentModel::ComicTextDetector) {
        if let Some(reason) = check_cap(ids::MASK_COMIC_TEXT_DETECTOR, "ctd.onnx") {
            warnings.push(format!("分割模型 ComicTextDetector 暂不可用（{reason}）"));
        }
    }
    if matches!(cfg.segment_model, SegmentModel::HybridTextBubble) {
        if has_registry {
            if let Some(reason) = registry.unavailable_reason(ids::MASK_HYBRID_TEXT_BUBBLE) {
                warnings.push(format!("分割模型 HybridTextBubble 暂不可用（{reason}）"));
            }
        } else {
            let mut missing = Vec::new();
            for f in ["ctd.onnx", "bubble_unet.onnx"] {
                if let Err(err) = manga_core::bootstrap::verify_optional_model_file(f, None) {
                    missing.push(err);
                }
            }
            if !missing.is_empty() {
                warnings.push(format!(
                    "分割模型 HybridTextBubble 暂不可用（{}）",
                    missing.join("；")
                ));
            }
        }
    }
    if matches!(cfg.align_mode, AlignMode::Homography | AlignMode::Tps) {
        let cap_id = if matches!(cfg.align_mode, AlignMode::Tps) {
            ids::ALIGN_XFEAT_TPS
        } else {
            ids::ALIGN_XFEAT_HOMOGRAPHY
        };
        if let Some(reason) = check_cap(cap_id, "xfeat_backbone.onnx") {
            warnings.push(format!(
                "对齐模式 {:?} 暂不可用（{reason}）",
                cfg.align_mode
            ));
        }
    }
    if cfg.enable_bubble_upscale {
        if let Some(reason) = check_cap(ids::UPSCALE_MANGAJANAI_2X, "mangajanai_x2.onnx") {
            warnings.push(format!("气泡超分暂不可用（{reason}）"));
        }
    }
    if cfg.koharu_layout {
        if has_registry {
            if !model_present("koharu.safetensors") {
                warnings.push("Koharu 布局模型暂不可用（缺少模型文件 koharu.safetensors）".to_string());
            }
        } else if let Err(reason) = manga_core::bootstrap::verify_koharu_weight(None) {
            warnings.push(format!("Koharu 布局模型暂不可用（{reason}）"));
        }
    }
    if cfg.roma_refine {
        if has_registry {
            if !model_present("roma.pt") {
                warnings.push("RoMa 精配准模型暂不可用（缺少模型文件 roma.pt）".to_string());
            }
        } else if let Err(reason) = manga_core::bootstrap::verify_roma_weight(None) {
            warnings.push(format!("RoMa 精配准模型暂不可用（{reason}）"));
        }
    }
    warnings
}

pub fn unavailable_capability_warnings(cfg: &RemakeConfig) -> Vec<String> {
    unavailable_capability_warnings_with_registry(cfg, &CapabilityRegistry::default())
}

fn page_id_from_ref(page: &PageRef) -> PageId {
    PageId {
        source_root_id: page.source_root_id.clone(),
        relative_path: page.relative_path.clone(),
        region: page.region,
    }
}

// Reserve an entire export atomically so concurrent runs never mix page sets.
fn reserve_rename_dir(raw_dir: &Path) -> std::io::Result<PathBuf> {
    let base = default_rename_output_dir(raw_dir);
    let mut candidate = base.clone();
    let mut version = 1u64;
    loop {
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                version += 1;
                let mut name = base.as_os_str().to_owned();
                name.push(format!("_{version}"));
                candidate = PathBuf::from(name);
            }
            Err(e) => return Err(e),
        }
    }
}

fn default_rename_output_dir(raw_dir: &Path) -> PathBuf {
    let base_name = raw_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("manga");
    match raw_dir.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            parent.join(format!("{base_name}_renamed"))
        }
        _ => PathBuf::from(format!("{base_name}_renamed")),
    }
}

fn rgb_to_rgba(img: &RgbImage) -> Vec<u8> {
    let mut out = Vec::with_capacity((img.width() * img.height() * 4) as usize);
    for p in img.pixels() {
        out.extend_from_slice(&[p[0], p[1], p[2], 255]);
    }
    out
}

fn mask_to_overlay_rgba(mask: Option<&GrayImage>, w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    let Some(m) = mask else {
        return out;
    };
    for y in 0..h {
        for x in 0..w {
            let v = if x < m.width() && y < m.height() {
                m.get_pixel(x, y)[0]
            } else {
                0
            };
            if v > 0 {
                let idx = ((y * w + x) * 4) as usize;
                out[idx] = 239;
                out[idx + 1] = 68;
                out[idx + 2] = 68;
                out[idx + 3] = (v as u16 * 120 / 255) as u8;
            }
        }
    }
    let _ = Luma([0u8]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use manga_core::split::CropRegion;

    #[test]
    #[ignore = "requires RAW_PAGE and TOP_PAGE local fixture paths"]
    fn live_patch_psd() {
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!("patch-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&tmp).unwrap();
        let raw = tmp.join("raw");
        let cand = tmp.join("cand");
        fs::create_dir(&raw).unwrap();
        fs::create_dir(&cand).unwrap();
        fs::copy(std::env::var_os("RAW_PAGE").unwrap(), raw.join("001.jpg")).unwrap();
        fs::copy(std::env::var_os("TOP_PAGE").unwrap(), cand.join("001.png")).unwrap();
        st.config.match_to_dir = raw.clone();
        st.config.match_from_dir = cand;
        st.config.use_gpu_directml = false;
        // This live test needs the production model registry. Other unit tests
        // intentionally start with a missing optional model directory.
        st.capabilities = probe_capabilities_with_manager(
            &st.session_manager, None, st.config.use_gpu_directml, false,
        );
        st.config.output_mode = OutputMode::DirectImage;
        let layout=std::env::var_os("CHECK_LAYOUT").is_some();
        if layout {
            st.config.koharu_layout=true;
            st.config.segment_model=SegmentModel::HybridTextBubble;
            st.config.extract_non_white_text_alpha=true;
            st.config.roma_refine=std::env::var_os("CHECK_ROMA").is_some();
        }
        st.run_by_order_match();
        st.active_tab = ActiveTab::PatchMask;
        st.run_batch_job(st.blank_patch());
        for _ in 0..24000 {
            st.poll_events();
            if !st.run_state.is_running { break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let file = raw.join("remake_psd/001.psd");
        let bytes = fs::read(&file);
        fs::remove_dir_all(&tmp).unwrap();
        assert!(bytes.is_ok(), "{:?} {:?}", st.error_message, st.page_outcomes);
        let psd = manga_core::psd_writer::inspect_psd_bytes(&bytes.unwrap()).unwrap();
        assert_eq!(psd.layer_count, 5);
        let names: Vec<&str> = psd
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"]
        );
        assert!(psd.layers[0].visible && psd.layers[0].opacity == 255);
        assert!(psd.layers[1].visible && psd.layers[1].opacity == 0);
        assert!(psd.layers[2].visible && psd.layers[2].opacity == 255);
        assert!(!psd.layers[3].visible);
        assert!(!psd.layers[4].visible);
        let top = &psd.layers[2];
        assert!(top.channel_ids.contains(&-2));
        let mask = top.mask_image.as_ref().unwrap();
        let painted = mask.iter().filter(|&&v| v == 255).count();
        let clear = mask.iter().filter(|&&v| v == 0).count();
        eprintln!("PSD {}x{} painted={} clear={}",psd.width,psd.height,painted,clear);
        assert!(painted > 0 && clear > 0);
        for (x,y,m) in mask.enumerate_pixels() {
            let expected = match m[0] {
                0 => psd.layers[0].rgb_image[(x,y)],
                255 => top.rgb_image[(x,y)],
                _ => continue,
            };
            assert_eq!(psd.preview_image[(x,y)], expected);
        }
    }

    #[test]
    fn patch_defaults_to_painted_psd_without_changing_remake_settings() {
        let mut st = make_test_state();
        st.config.output_mode = OutputMode::DirectImage;
        st.config.blend_mode = BlendMode::Poisson;
        st.active_tab = ActiveTab::PatchMask;
        assert!(!st.blank_patch());
        let plan = st.freeze_job_plan("batch", vec![]).unwrap();
        assert!(plan.output_root.ends_with("remake_psd"));
        let cfg = plan.config_snapshot.to_legacy();
        assert!(matches!(cfg.output_mode, OutputMode::NativePsd));
        assert!(matches!(cfg.blend_mode, BlendMode::SoftAlpha));
        st.patch_prepaint = false;
        st.patch_layers = true;
        assert!(st.blank_patch());
        assert!(matches!(st.effective_output(), OutputMode::LayeredFolder));
        st.active_tab = ActiveTab::Remake;
        assert!(!st.blank_patch());
        assert!(matches!(st.effective_output(), OutputMode::DirectImage));
        assert!(matches!(st.effective_blend(), BlendMode::Poisson));
    }

    #[test]
    fn gui_review_export_conflict_and_folder_change() {
        let mut st = make_test_state();
        assert!(matches!(st.config.align_mode, AlignMode::DirectResize));
        let tmp = std::env::temp_dir().join(format!(
            "remake-review-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let raw = tmp.join("raw");
        let cand = tmp.join("cand");
        for d in [&raw, &cand] {
            fs::create_dir_all(d).unwrap();
            RgbImage::new(32, 64).save(d.join("001.png")).unwrap();
        }
        st.config.match_to_dir = raw.clone();
        st.config.match_from_dir = cand;
        st.config.use_gpu_directml = false;
        st.config.output_mode = OutputMode::LayeredFolder;
        st.run_by_order_match();
        assert_eq!(st.match_items[0].status(), MatchStatus::NeedsReview);
        assert!(st.included(&st.match_items[0]));
        let out = raw.join("remake_layers/001");
        let run = |st: &mut AppState| {
            st.run_batch_job(true);
            assert!(st.run_state.is_running, "{:?}", st.error_message);
            for _ in 0..1000 {
                st.poll_events();
                if !st.run_state.is_running {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("batch timeout");
        };
        run(&mut st);
        for file in [
            "top.png",
            "base.png",
            "preview.png",
            "manifest.json",
            "mask.png",
        ] {
            assert!(
                out.join(file).exists(),
                "missing {file}: {:?}",
                st.page_outcomes
            );
        }
        let original_reports=st.page_reports[&0].clone();
        assert!(!original_reports.is_empty());
        run(&mut st);
        assert_eq!(st.page_reports[&0],original_reports);
        assert_eq!(st.last_results[0].elapsed_ms, 0);
        assert!(st.last_results[0]
            .warning
            .as_ref()
            .unwrap()
            .contains("复用"));
        fs::write(out.join("top.png"), b"edited").unwrap();
        run(&mut st);
        assert_eq!(fs::read(out.join("top.png")).unwrap(), b"edited");
        assert_eq!(st.failed_page_count(), 1);
        st.change_folder(tmp.join("other"), true);
        assert!(st.match_items.is_empty() && st.last_job_plan.is_none());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn folder_picker_runs_off_ui_and_releases_guard_on_cancel() {
        let mut state = make_test_state();
        let main = std::thread::current().id();
        let original = state.config.match_to_dir.clone();
        let (tx, rx) = flume::bounded(1);
        state.request_folder(true, move || {
            tx.send(std::thread::current().id()).unwrap();
            None
        });
        state.request_folder(false, || Some("duplicate".into()));
        assert_ne!(
            main,
            rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap()
        );
        let wait = |s: &mut AppState| {
            for _ in 0..300 {
                s.poll_channels();
                if !s.folder_pending {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("picker timeout");
        };
        wait(&mut state);
        assert_eq!(state.config.match_to_dir, original);
        assert_ne!(state.config.match_from_dir, PathBuf::from("duplicate"));
        for raw in [true, false] {
            state.request_folder(raw, move || {
                Some(if raw {
                    "底图".into()
                } else {
                    "汉化".into()
                })
            });
            wait(&mut state);
        }
        assert_eq!(state.config.match_to_dir, PathBuf::from("底图"));
        assert_eq!(state.config.match_from_dir, PathBuf::from("汉化"));
    }

    #[test]
    fn sorted_pairs_load_both_sides_and_respect_exclusions() {
        use crate::views::match_list::visible_pairs;
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!(
            "pair-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        st.config.match_to_dir = tmp.join("底图");
        st.config.match_from_dir = tmp.join("汉化");
        st.config.use_gpu_directml = false;
        st.config.output_mode = OutputMode::LayeredFolder;
        for (dir, v) in [
            (&st.config.match_to_dir, 30),
            (&st.config.match_from_dir, 200),
        ] {
            fs::create_dir_all(dir).unwrap();
            for n in 1..=3 {
                RgbImage::from_pixel(36, 52, image::Rgb([v, n, 0]))
                    .save(dir.join(format!("{n}.png")))
                    .unwrap();
            }
        }
        st.run_by_order_match();
        st.match_items[0].similarity = Some(0.91);
        st.match_items[1].similarity = Some(0.76);
        st.sort_scores = Some(false);
        assert_eq!(visible_pairs(&st), vec![1, 0, 2]);
        let row = visible_pairs(&st)[0];
        assert!(st.included(&st.match_items[row]));
        st.exclude_pair(0);
        st.exclude_pair(2);
        st.match_filter = MatchFilter::Excluded;
        assert_eq!(visible_pairs(&st), vec![0, 2]);
        st.restore_pair(2);
        st.match_filter = MatchFilter::Review;
        assert_eq!(visible_pairs(&st), vec![1, 2]);
        st.match_filter = MatchFilter::All;
        assert!(st.included(&st.match_items[2]));
        st.clear_match_row(2);
        st.sort_scores = Some(true);
        assert_eq!(visible_pairs(&st), vec![0, 1, 2]);
        assert_eq!(st.match_items.iter().filter(|i| st.included(i)).count(), 1);
        let cache = crate::thumbs::ThumbCache::default();
        let item = &st.match_items[row];
        for page in [&item.raw_page, item.match_page.as_ref().unwrap()] {
            cache.request(page);
        }
        for _ in 0..500 {
            if cache.entry_count() == 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(cache.take_dirty());
        let a = cache.request(&item.raw_page).unwrap();
        let b = cache.request(item.match_page.as_ref().unwrap()).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        let wait = |st: &mut AppState| {
            for _ in 0..1000 {
                st.poll_events();
                if !st.run_state.is_running {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("timeout")
        };
        st.run_batch_job(true);
        wait(&mut st);
        assert_eq!(st.last_results.len(), 1);
        assert_eq!(st.last_results[0].display_name, "2");
        st.config.rename_copy = true;
        st.run_rename_job();
        wait(&mut st);
        assert_eq!(st.last_rename_report.as_ref().unwrap().copied_count, 1);
        let first = tmp.join("底图_renamed");
        assert_eq!(st.last_rename_report.as_ref().unwrap().output_dir, first);
        fs::write(first.join("2.png"), b"manual edit").unwrap();
        for version in [2, 3] {
            st.run_rename_job();
            wait(&mut st);
            assert!(st.error_message.is_none(), "{:?}", st.error_message);
            let report = st.last_rename_report.as_ref().unwrap();
            assert_eq!(report.output_dir, tmp.join(format!("底图_renamed_{version}")));
            assert_eq!(report.copied_count, 1);
            assert_eq!(fs::read(report.output_dir.join("2.png")).unwrap(),
                       fs::read(st.config.match_from_dir.join("2.png")).unwrap());
            assert_eq!(fs::read(first.join("2.png")).unwrap(), b"manual edit");
        }
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn legacy_alignment_loads_usable_resize_and_preserves_filters() {
        let mut st = make_test_state();
        let mut cfg = RemakeConfig::default();
        cfg.align_mode = AlignMode::Homography;
        cfg.similar_threshold = 0.81;
        let json = serde_json::json!({"config":cfg});
        st.apply_loaded_settings_json(&json.to_string());
        if model_present("xfeat_backbone.onnx.data") {
            assert!(matches!(st.config.align_mode, AlignMode::Homography));
            assert!(st.error_message.is_none());
            assert_eq!(st.config.similar_threshold, 0.81);
            return;
        }
        assert!(matches!(st.config.align_mode, AlignMode::DirectResize));
        assert!(st
            .config_warning
            .as_deref()
            .unwrap_or("")
            .contains("Resize"));
        assert!(st.error_message.is_none());
        assert!(st.capability_unavailable_warnings().is_empty());
        assert_eq!(st.config.similar_threshold, 0.81);
    }

    #[test]
    fn legacy_alignment_real_preview() {
        if manga_core::adapters::resolve_model_path("bubble_unet.onnx", None).is_none() {
            return;
        }
        let mut st = AppState::load_or_default();
        let mut cfg = RemakeConfig::default();
        let dir = std::env::temp_dir().join(format!(
            "preview-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        cfg.match_to_dir = dir.join("raw");
        cfg.match_from_dir = dir.join("top");
        cfg.align_mode = AlignMode::Homography;
        cfg.use_gpu_directml = false;
        for (path, width) in [(&cfg.match_to_dir, 96), (&cfg.match_from_dir, 80)] {
            fs::create_dir_all(path).unwrap();
            RgbImage::from_pixel(width, 144, image::Rgb([width as u8, 128, 200]))
                .save(path.join("01.png"))
                .unwrap();
        }
        st.apply_loaded_settings_json(&serde_json::json!({"config":cfg}).to_string());
        st.run_by_order_match();
        st.run_preview_job(0, false);
        for _ in 0..3000 {
            st.poll_events();
            if !st.run_state.is_running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        fs::remove_dir_all(dir).unwrap();
        assert!(st.preview_open, "{:?}", st.error_message);
        let preview = st.preview.unwrap();
        assert_eq!((preview.width, preview.height), (96, 144));
        assert!(
            preview.raw_image.is_some()
                && preview.out_image.is_some()
                && preview.mask_image.is_some()
        );
    }

    #[test]
    fn test_page_needs_review_and_metrics_with_standard_warning_codes() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: format!("{name}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let make_align_report =
            |raw_page: &PageRef, warning_codes: Vec<String>, metrics: AlignmentMetrics| {
                StageReport {
                    page_id: page_id_from_ref(raw_page),
                    stage: manga_core::domain::PipelineStage::Align,
                    requested_algorithm: "homography".to_string(),
                    actual_algorithm: "homography".to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 12,
                    warning_codes,
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: Some(metrics),
                    details: None,
                }
            };

        let mut state = make_test_state();
        let raw0 = make_page("raw", "01");
        let raw1 = make_page("raw", "02");
        let raw2 = make_page("raw", "03");
        let cand0 = make_page("cand", "01");
        let cand1 = make_page("cand", "02");
        let cand2 = make_page("cand", "03");
        let raw2_id = page_id_from_ref(&raw2);
        let cand2_id = page_id_from_ref(&cand2);

        state.match_items = vec![
            MatchItem {
                raw_page: raw0.clone(),
                match_page: Some(cand0),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: raw1.clone(),
                match_page: Some(cand1),
                similarity: Some(0.92),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: raw2,
                match_page: Some(cand2),
                similarity: Some(0.55),
                source: MatchSource::Auto,
                decision: Some(MatchDecision::auto(
                    raw2_id,
                    Some(cand2_id),
                    Some(0.55),
                    Vec::new(),
                    MatchStatus::NeedsReview,
                    Some("low similarity".to_string()),
                )),
            },
        ];

        // Page 0: standardized warning codes + Poor alignment metrics
        let rep0 = make_align_report(
            &raw0,
            vec![
                WARN_ALIGN_NEEDS_REVIEW.to_string(),
                WARN_ALIGN_FALLBACK.to_string(),
                WARN_MASK_EMPTY.to_string(),
            ],
            AlignmentMetrics {
                mode_used: "homography".to_string(),
                mae_before: Some(40.0),
                mae_after: 38.5,
                inliers: Some(12),
                total_matches: Some(40),
                inlier_ratio: Some(0.3),
                median_reproj_error_px: Some(5.2),
                p95_reproj_error_px: Some(14.0),
                max_displacement_px: Some(28.0),
                quality_grade: AlignmentQualityGrade::Poor,
                reasons: vec!["high mae".to_string()],
            },
        );
        state.page_reports.insert(0, vec![rep0]);

        // Page 1: Good alignment metrics, no review warnings
        let rep1 = make_align_report(
            &raw1,
            Vec::new(),
            AlignmentMetrics {
                mode_used: "homography".to_string(),
                mae_before: Some(20.0),
                mae_after: 9.2,
                inliers: Some(80),
                total_matches: Some(90),
                inlier_ratio: Some(0.89),
                median_reproj_error_px: Some(1.1),
                p95_reproj_error_px: Some(2.4),
                max_displacement_px: Some(6.0),
                quality_grade: AlignmentQualityGrade::Good,
                reasons: Vec::new(),
            },
        );
        state.page_reports.insert(1, vec![rep1]);

        assert!(state.alignment_review(0));
        assert!(state.page_needs_review(0));
        assert_eq!(state.page_alignment_metrics(0).map(|m| m.mae_after), Some(38.5));
        let reasons0 = state.page_review_reasons(0);
        assert!(reasons0.contains(&"对齐需复核".to_string()));
        assert!(reasons0.contains(&"对齐回退".to_string()));
        assert!(reasons0.contains(&"空蒙版".to_string()));

        assert!(!state.alignment_review(1));
        assert!(!state.page_needs_review(1));
        assert_eq!(state.page_alignment_metrics(1).map(|m| m.mae_after), Some(9.2));
        assert!(state.page_review_reasons(1).is_empty());

        // Page 2: match NeedsReview
        assert!(!state.alignment_review(2));
        assert!(state.page_needs_review(2));
        assert!(state.page_review_reasons(2).contains(&"匹配需复核".to_string()));
    }

    #[test]
    fn test_sort_anomalies_prioritizes_review_and_high_mae_pages() {
        let make_page = |root: &str, i: usize| PageRef {
            path: PathBuf::from(format!("{root}/{i:02}.png")),
            region: CropRegion::Full,
            display_name: format!("{i:02}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{i:02}.png")),
            content_fingerprint: None,
        };
        let mut state = make_test_state();
        for i in 0..5 {
            state.match_items.push(MatchItem {
                raw_page: make_page("raw", i),
                match_page: Some(make_page("cand", i)),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            });
        }
        let mk_rep = |idx: usize, mae: f32, grade: AlignmentQualityGrade, warn: Option<&str>| {
            vec![StageReport {
                page_id: page_id_from_ref(&state.match_items[idx].raw_page),
                stage: manga_core::domain::PipelineStage::Align,
                requested_algorithm: "homography".to_string(),
                actual_algorithm: "homography".to_string(),
                device: "cpu".to_string(),
                elapsed_ms: 5,
                warning_codes: warn.into_iter().map(str::to_string).collect(),
                fallback_reason: None,
                align_metrics: None,
                alignment_metrics: Some(AlignmentMetrics {
                    mode_used: "homography".to_string(),
                    mae_before: None,
                    mae_after: mae,
                    inliers: None,
                    total_matches: None,
                    inlier_ratio: None,
                    median_reproj_error_px: None,
                    p95_reproj_error_px: None,
                    max_displacement_px: None,
                    quality_grade: grade,
                    reasons: Vec::new(),
                }),
                details: None,
            }]
        };

        // Page 0: Good, MAE 8.0
        state.page_reports.insert(0, mk_rep(0, 8.0, AlignmentQualityGrade::Good, None));
        // Page 1: Review (Warning), MAE 25.0
        state.page_reports.insert(1, mk_rep(1, 25.0, AlignmentQualityGrade::Warning, Some(WARN_ALIGN_NEEDS_REVIEW)));
        // Page 2: Review (Poor), MAE 42.5
        state.page_reports.insert(2, mk_rep(2, 42.5, AlignmentQualityGrade::Poor, Some(WARN_ALIGN_NEEDS_REVIEW)));
        // Page 3: Good, MAE 15.0
        state.page_reports.insert(3, mk_rep(3, 15.0, AlignmentQualityGrade::Good, None));
        // Page 4: Good, no metrics

        state.sort_anomalies = true;
        state.match_filter = MatchFilter::All;
        assert_eq!(crate::views::match_list::visible_pairs(&state), vec![2, 1, 3, 0, 4]);

        state.match_filter = MatchFilter::Review;
        assert_eq!(crate::views::match_list::visible_pairs(&state), vec![2, 1]);
    }

    #[test]
    fn test_new_p0_p1_settings_roundtrip_persistence() {
        let mut cfg = RemakeConfig::default();
        cfg.segment_model = SegmentModel::HybridTextBubble;
        cfg.preserve_bubble_border = false;
        cfg.enable_nonrigid_refine = true;
        cfg.align_review_mae_threshold = 34.0;
        cfg.selection_contract = 3;
        cfg.selection_feather = 2.5;

        let v2 = ConfigV2::from_legacy(&cfg);
        let json = serde_json::to_string_pretty(&v2).expect("serialize ConfigV2");
        let parsed: ConfigV2 = serde_json::from_str(&json).expect("deserialize ConfigV2");
        let roundtrip = parsed.to_legacy();

        assert_eq!(roundtrip.segment_model, SegmentModel::HybridTextBubble);
        assert_eq!(roundtrip.preserve_bubble_border, false);
        assert_eq!(roundtrip.enable_nonrigid_refine, true);
        assert!((roundtrip.align_review_mae_threshold - 34.0).abs() < 1e-4);
        assert_eq!(roundtrip.selection_contract, 3);
        assert!((roundtrip.selection_feather - 2.5).abs() < 1e-4);
    }

    fn make_test_state() -> AppState {
        let (event_tx, event_rx) = flume::unbounded();
        AppState {
            patch_prepaint: true,
            patch_layers: false,
            config: RemakeConfig::default(),
            active_tab: ActiveTab::Remake,
            theme: ThemeMode::Dark,
            raw_pages: Vec::new(),
            candidate_pages: Vec::new(),
            match_items: Vec::new(),
            cached_raw_embeddings: None,
            cached_cand_embeddings: None,
            cached_similarity_matrix: None,
            allow_duplicate_manual: false,
            match_stats: MatchStats::default(),
            show_all_matches: true,
            match_filter: MatchFilter::All,
            sort_scores: None,
            sort_anomalies: false,
            sort_menu_open: false,
            large_pairs: false,
            excluded: Default::default(),
            selected_row: None,
            selected_candidate: None,
            drawer_open: false,
            drawer_mode: DrawerMode::Candidates,
            folder_pending: false,
            run_state: RunState::default(),
            active_job_id: 0,
            preview_seq: 0,
            batch_lifecycle: BatchLifecycleState::Idle,
            pause_flag: Arc::new(AtomicBool::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            page_outcomes: BTreeMap::new(),
            page_reports: BTreeMap::new(),
            last_batch_persisted_path: None,
            status_message: String::new(),
            error_message: None,
            config_warning: None,
            last_job_plan: None,
            session_manager: Arc::new(SessionManager::new()),
            capabilities: manga_core::bootstrap::probe_capabilities(
                Some(Path::new("nonexistent_models_dir_test")),
                false,
                false,
            ),
            preview: None,
            preview_open: false,
            split_ratio: 0.5,
            show_mask_overlay: false,
            show_issue_overlay: false,
            compare_raw_only: false,
            editor_view_mode: EditorViewMode::SideBySide,
            editor_brush_mode: BrushStrokeMode::RevealTop,
            editor_brush_radius: DEFAULT_BRUSH_RADIUS,
            editor_brush_hardness: 100,
            editor_zoom: 1.0,
            editor_pan: (0.0, 0.0),
            editor_panning: false,
            editor_pan_last: None,
            editor_hover_img_pos: None,
            brush_slider_dragging: false,
            hardness_slider_dragging: false,
            editor_auto_save_on_switch: true,
            settings_section: SettingsSection::Models,
            open_settings_dropdown: None,
            hovered_setting_id: None,
            editor_saved_rows: HashSet::new(),
            editor_last_saved_path: None,
            editor_worker_tx: None,
            editor_worker_cfg_key: None,
            zoom_percent: 100,
            last_results: Vec::new(),
            last_rename_report: None,
            rename_output_dir: None,
            event_tx,
            event_rx,
        }
    }

    #[test]
    fn test_old_config_with_unavailable_options_is_not_rewritten_and_warns() {
        let mut cfg = RemakeConfig::default();
        cfg.matcher_model = MatcherModel::Dinov2;
        cfg.segment_model = SegmentModel::ComicTextDetector;
        cfg.align_mode = AlignMode::Tps;
        cfg.enable_bubble_upscale = true;

        let mut state = make_test_state();
        state.apply_loaded_settings(PersistedSettings {
            config: cfg.clone(),
            theme: ThemeMode::Dark,
            active_tab: ActiveTab::Remake,
            show_all_matches: true,
            drawer_open: true,
            editor_auto_save_on_switch: true,
        });

        assert_eq!(state.config.matcher_model, MatcherModel::Dinov2);
        assert_eq!(state.config.segment_model, SegmentModel::ComicTextDetector);
        assert_eq!(state.config.align_mode, AlignMode::Tps);
        assert!(state.config.enable_bubble_upscale);
        assert_eq!(state.error_message.is_some(), !unavailable_capability_warnings(&cfg).is_empty());
    }

    #[test]
    fn test_try_build_predictor_rejects_comic_text_detector() {
        let mut cfg = RemakeConfig::default();
        cfg.align_mode = AlignMode::DirectResize;
        cfg.segment_model = SegmentModel::ComicTextDetector;
        let cfg_v2 = ConfigV2::from_legacy(&cfg);
        let state = make_test_state();
        let res =
            state
                .capabilities
                .build_render_engine(&state.session_manager, &cfg_v2, false, None);
        assert!(res.is_err());
        if let Err(err) = res {
            assert!(err.to_string().contains("ComicTextDetector"));
        }
    }

    #[test]
    fn test_manual_override_and_clear_have_no_fake_score() {
        let mut state = make_test_state();
        let raw = PageRef {
            path: PathBuf::from("raw.png"),
            region: CropRegion::Full,
            display_name: "raw".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("raw.png"),
            content_fingerprint: None,
        };
        let cand = PageRef {
            path: PathBuf::from("cand.png"),
            region: CropRegion::Full,
            display_name: "cand".to_string(),
            source_root_id: "cand".to_string(),
            relative_path: PathBuf::from("cand.png"),
            content_fingerprint: None,
        };
        state.candidate_pages.push(cand);
        state.match_items.push(MatchItem {
            raw_page: raw,
            match_page: None,
            source: MatchSource::Auto,
            similarity: Some(0.42),
            decision: None,
        });

        state.override_match_row(0, 0);
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.match_items[0].similarity.is_none());

        state.clear_match_row(0);
        assert!(state.match_items[0].match_page.is_none());
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.match_items[0].similarity.is_none());
    }

    #[test]
    fn test_default_state_enables_koharu_direct_overlay() {
        let state = AppState::load_or_default();
        assert!(state.config.koharu_layout);
        assert!(state.config.roma_refine);
        assert_eq!(state.config.segment_model, SegmentModel::HybridTextBubble);
        let cfg_v2 = state.render_config();
        assert!(cfg_v2.mask.koharu_layout);
        assert_eq!(cfg_v2.mask.model_id, "mask.hybrid_text_bubble");
    }

    #[test]
    fn test_run_batch_job_blocks_no_mask_direct_image() {
        let mut state = make_test_state();
        state.config.align_mode = AlignMode::DirectResize;
        state.config.output_mode = OutputMode::DirectImage;
        state.match_items.push(MatchItem {
            raw_page: PageRef {
                path: PathBuf::from("raw.png"),
                region: CropRegion::Full,
                display_name: "raw".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw.png"),
                content_fingerprint: None,
            },
            match_page: Some(PageRef {
                path: PathBuf::from("cand.png"),
                region: CropRegion::Full,
                display_name: "cand".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("cand.png"),
                content_fingerprint: None,
            }),
            source: MatchSource::Manual,
            similarity: None,
            decision: None,
        });

        state.run_batch_job(true);
        assert!(!state.run_state.is_running);
        let err = state.error_message.expect("must block no_mask DirectImage");
        assert!(err.contains("空白蒙版"));
    }

    #[test]
    fn test_run_match_job_blocks_dinov2_and_preserves_existing_items() {
        let mut state = make_test_state();
        state.config.matcher_model = MatcherModel::Dinov2;
        state.match_items.push(MatchItem {
            raw_page: PageRef {
                path: PathBuf::from("raw.png"),
                region: CropRegion::Full,
                display_name: "raw".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw.png"),
                content_fingerprint: None,
            },
            match_page: Some(PageRef {
                path: PathBuf::from("cand.png"),
                region: CropRegion::Full,
                display_name: "cand".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("cand.png"),
                content_fingerprint: None,
            }),
            source: MatchSource::Manual,
            similarity: None,
            decision: None,
        });

        state.run_match_job();
        assert!(!state.run_state.is_running);
        assert_eq!(state.match_items.len(), 1);
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.error_message.expect("must warn").contains("DINOv2"));
    }

    #[test]
    fn test_load_config_v2_from_legacy_json_with_unknown_keys_and_idempotency() {
        let legacy_base = serde_json::to_value(RemakeConfig {
            similar_threshold: 0.81,
            matcher_model: MatcherModel::ResNet50,
            align_mode: AlignMode::DirectResize,
            segment_model: SegmentModel::ResNetUNet,
            ..RemakeConfig::default()
        })
        .expect("serialize legacy");
        let mut obj = legacy_base.as_object().expect("object").clone();
        obj.insert("custom_legacy_flag".to_string(), serde_json::json!(true));
        obj.insert("old_note".to_string(), serde_json::json!("keep"));
        let raw_v1 = serde_json::to_string(&obj).expect("stringify v1");

        let r1 = load_config_v2_from_json(&raw_v1).expect("migrate v1");
        assert_eq!(r1.migrated_from_version, 1);
        assert_eq!(r1.config.version, 2);
        assert!((r1.config.matching.similar_threshold - 0.81).abs() < 1e-6);
        assert_eq!(r1.preserved_unknown_keys.len(), 2);
        assert!(r1.config.unknown_fields.contains_key("custom_legacy_flag"));
        assert!(r1.config.unknown_fields.contains_key("old_note"));

        // Re-load serialized v2 -> idempotent.
        let raw_v2 = serde_json::to_string(&r1.config).expect("stringify v2");
        let r2 = load_config_v2_from_json(&raw_v2).expect("load v2");
        assert_eq!(r2.migrated_from_version, 2);
        assert_eq!(r1.config, r2.config);
    }

    #[test]
    fn test_run_match_job_blocks_invalid_config_before_spawn() {
        let mut state = make_test_state();
        state.config.similar_threshold = 2.0;
        state.run_match_job();
        assert!(!state.run_state.is_running);
        let err = state
            .error_message
            .expect("invalid threshold must be blocked");
        assert!(err.contains("similar_threshold"));
    }

    #[test]
    fn test_t06_recompute_assignments_for_threshold_uses_cache_and_preserves_locks() {
        use std::sync::atomic::AtomicUsize;

        struct CountingExtractor(Arc<AtomicUsize>);
        impl FeatureExtractor for CountingExtractor {
            fn id(&self) -> &str {
                "test.counting"
            }
            fn extract(
                &mut self,
                _pages: &[PageRef],
                _ctx: &RunContext,
            ) -> Result<Vec<Embedding>, manga_core::domain::EngineError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Vec::new())
            }
        }

        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };

        let mut state = make_test_state();
        state.raw_pages = vec![make_page("raw", "r0"), make_page("raw", "r1")];
        state.candidate_pages = vec![make_page("cand", "c0"), make_page("cand", "c1")];
        state.cached_similarity_matrix = Some(vec![
            vec![Some(0.99), Some(0.76)],
            vec![Some(0.76), Some(0.74)],
        ]);
        state.match_items = vec![
            MatchItem {
                raw_page: state.raw_pages[0].clone(),
                match_page: None,
                source: MatchSource::Auto,
                similarity: None,
                decision: None,
            },
            MatchItem {
                raw_page: state.raw_pages[1].clone(),
                match_page: None,
                source: MatchSource::Auto,
                similarity: None,
                decision: None,
            },
        ];

        let extract_calls = Arc::new(AtomicUsize::new(0));
        let _unused = CountingExtractor(Arc::clone(&extract_calls));

        // At threshold 0.75, two-level Hungarian must pick (0 -> 1: 0.76) and (1 -> 0: 0.76).
        state.config.similar_threshold = 0.75;
        assert!(state.recompute_assignments_for_threshold());
        assert_eq!(extract_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c1")
        );
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );

        // Lock row 0 -> c0 manually (explicitly allowing temporary duplicate with auto row 1), raise threshold to 0.80.
        // Row 0 stays locked on c0 (no score), row 1 cannot take c0 and falls unmatched below 0.80.
        state.allow_duplicate_manual = true;
        state.override_match_row(0, 0);
        state.allow_duplicate_manual = false;
        assert!(state.match_items[0].is_locked());
        state.config.similar_threshold = 0.80;
        assert!(state.recompute_assignments_for_threshold());
        assert_eq!(extract_calls.load(Ordering::Relaxed), 0);
        assert!(state.match_items[0].is_locked());
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.match_items[0].similarity.is_none());
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );
        assert!(state.match_items[1].match_page.is_none());
    }

    #[test]
    fn test_t06_manual_override_conflict_blocked_until_allowed() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let mut state = make_test_state();
        state.raw_pages = vec![make_page("raw", "r0"), make_page("raw", "r1")];
        state.candidate_pages = vec![make_page("cand", "c0"), make_page("cand", "c1")];
        state.match_items = vec![
            MatchItem {
                raw_page: state.raw_pages[0].clone(),
                match_page: Some(state.candidate_pages[0].clone()),
                source: MatchSource::Auto,
                similarity: Some(0.90),
                decision: None,
            },
            MatchItem {
                raw_page: state.raw_pages[1].clone(),
                match_page: Some(state.candidate_pages[1].clone()),
                source: MatchSource::Auto,
                similarity: Some(0.88),
                decision: None,
            },
        ];

        state.cached_similarity_matrix = Some(vec![vec![None, None], vec![Some(0.42), Some(0.84)]]);
        assert_eq!(state.candidate_order(1)[0].0, 1);
        state.begin_pairing(1);
        state.pick_candidate(1, 0);
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c1"
        );
        state.confirm_transfer(1, 0, 0);
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c0"
        );
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c1"
        );
        state.clear_match_row(1);
        state.pick_candidate(1, 1);
        state.confirm_transfer(1, 1, 0);
        assert!(state.match_items[0].match_page.is_none());
        state.begin_pairing(0);
        state.pick_candidate(0, 0);
        assert!(state
            .match_items
            .iter()
            .all(|it| state.included(it) && it.is_locked()));
        // Conflict: row 1 tries to pick c0 which row 0 already uses.
        state.override_match_row(1, 0);
        assert!(state
            .error_message
            .as_deref()
            .unwrap_or("")
            .contains("冲突"));
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c1")
        );

        // Explicitly allow duplicate manual selection.
        state.allow_duplicate_manual = true;
        state.override_match_row(1, 0);
        assert!(state.error_message.is_none());
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );
        assert!(state.match_items[1].is_locked());
    }

    #[test]
    fn test_t10_fast_preview_switch_drops_stale_seq() {
        let mut state = make_test_state();
        state.preview_seq = 2;

        let make_preview = |title: &str| PreviewData {
            title: title.to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 8,
            height: 8,
            warning: None,
            elapsed_ms: 12,
            page_reports: Vec::new(),
            editor: None,
        };

        // Newer seq=2 arrives first, followed by stale slow seq=1.
        let _ = state.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 2,
            data: make_preview("preview_seq_2"),
        });
        let _ = state.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 1,
            data: make_preview("preview_seq_1_stale"),
        });

        assert!(state.poll_channels());
        assert_eq!(
            state.preview.as_ref().map(|p| p.title.as_str()),
            Some("preview_seq_2")
        );
    }

    #[test]
    fn test_t10_cancel_and_restart_drops_stale_job_events() {
        let mut state = make_test_state();
        state.active_job_id = 1;
        state.batch_lifecycle = BatchLifecycleState::Running;
        state.run_state.is_running = true;

        // Cancel enters Cancelling (does NOT lie and jump straight to Cancelled).
        state.cancel_active_job();
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Cancelling);
        assert!(state.cancel_flag.load(Ordering::Relaxed));

        // Worker confirms cancellation at safe boundary -> Cancelled.
        let _ = state.event_tx.send(WorkerEvent::BatchCancelled {
            job_id: 1,
            elapsed_ms: 42,
        });
        assert!(state.poll_channels());
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Cancelled);
        assert!(!state.run_state.is_running);

        // Start a brand-new job (job_id=2).
        state.batch_lifecycle = state
            .batch_lifecycle
            .transition(BatchLifecycleState::Idle)
            .expect("cancelled->idle")
            .transition(BatchLifecycleState::Queued)
            .expect("idle->queued")
            .transition(BatchLifecycleState::Running)
            .expect("queued->running");
        state.active_job_id = 2;
        state.run_state.is_running = true;
        state.run_state.progress_done = 0;

        // Late events from job_id=1 must be dropped completely.
        let _ = state.event_tx.send(WorkerEvent::BatchProgress {
            job_id: 1,
            progress: BatchProgress {
                done: 99,
                total: 99,
                current_name: "stale_job_1".to_string(),
                elapsed_ms: 999,
            },
        });
        let _ = state.event_tx.send(WorkerEvent::BatchFinished {
            job_id: 1,
            results: Vec::new(),
            outcomes: Vec::new(),
            final_state: BatchLifecycleState::Completed,
            elapsed_ms: 999,
        });

        assert!(!state.poll_channels());
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Running);
        assert!(state.run_state.is_running);
        assert_eq!(state.run_state.progress_done, 0);
    }

    #[test]
    fn test_t12_release_example_config_and_cwd_independent_model_resolution() {
        let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("docs")
            .join("config.example.v2.json");
        let raw_json = std::fs::read_to_string(&example_path)
            .expect("docs/config.example.v2.json must exist and be readable");

        let report = load_config_v2_from_json(&raw_json)
            .expect("docs/config.example.v2.json must parse as ConfigV2");
        assert_eq!(report.migrated_from_version, 2);
        assert!(
            report.preserved_unknown_keys.is_empty(),
            "example config must not contain unknown keys: {:?}",
            report.preserved_unknown_keys
        );
        assert!(
            report.config.unknown_fields.is_empty(),
            "example config must not leave unknown fields: {:?}",
            report.config.unknown_fields
        );
        assert!(
            report.config.validate().is_ok(),
            "example config must pass ConfigV2::validate(): {:?}",
            report.config.validate().err()
        );
        assert_eq!(
            report.config.matching.matcher_id,
            manga_core::domain::config_v2::ids::MATCHER_RESNET50
        );
        assert_eq!(
            report.config.align.algorithm_id,
            manga_core::domain::config_v2::ids::ALIGN_DIRECT_RESIZE
        );
        assert_eq!(
            report.config.mask.model_id,
            manga_core::domain::config_v2::ids::MASK_BUBBLE_UNET
        );
        assert!(!report.config.enhance.enable_bubble_upscale);
        assert_eq!(report.config.enhance.upscale_model_id, None);
        assert!(!report.config.resource.use_gpu_directml);
        assert!(report.config.resource.allow_cpu_fallback);

        // Verify model resolution does not depend on process CWD (e.g. launching from %TEMP%).
        struct CwdGuard(PathBuf);
        impl Drop for CwdGuard {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let orig_cwd = std::env::current_dir().expect("current_dir");
        let _guard = CwdGuard(orig_cwd);
        let temp_dir = std::env::temp_dir();
        std::env::set_current_dir(&temp_dir).expect("switch cwd to temp_dir");

        for model_file in ["matcher_resnet50.onnx", "bubble_unet.onnx"] {
            let resolved = manga_core::adapters::onnx::resolve_model_path(model_file, None)
                .unwrap_or_else(|| {
                    panic!("resolve_model_path({model_file}) must succeed from temp CWD")
                });
            assert!(
                resolved.is_file(),
                "resolved model must exist: {resolved:?}"
            );
        }
    }
}
