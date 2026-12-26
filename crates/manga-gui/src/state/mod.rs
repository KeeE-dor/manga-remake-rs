use std::collections::HashSet;
use crate::editor::{
    BrushStrokeMode, EditorSession, EditorStageLayer, EditorViewMode, DEFAULT_BRUSH_RADIUS,
    MAX_BRUSH_RADIUS, MAX_EDITOR_ZOOM, MIN_BRUSH_RADIUS, MIN_EDITOR_ZOOM,
};
use flume::{Receiver, Sender};
use image::{GrayImage, Luma, RgbImage};
use manga_core::adapters::SessionManager;
use manga_core::application::{
    is_fatal_batch_error, resolve_page_input_fingerprint, save_persisted_job_record,
    select_failed_pages_for_retry, BatchLifecycleState, PersistedJobRecord, PersistedPageEntry,
};
use manga_core::bootstrap::{probe_capabilities_with_manager, CapabilityRegistry};
use manga_core::{BatchProgress, PageResult};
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
use manga_core::ports::{FeatureExtractor, RunContext};
use manga_core::project::{
    compute_project_issue_pixels, load_lightweight_project_layers, load_match_state,
    output_png_path_for_page, project_path_for_page, resolve_existing_project_path,
    save_lightweight_project, save_match_state, PersistedExcludedKey, PersistedMatchEntry,
    PersistedMatchState, ProjectMeta,
};
use manga_core::rename::{execute_rename_pages, RenameItem, RenameReport};
use manga_core::split::{scan_pages, CropRegion, PageRef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ActiveTab {
    #[default]
    #[serde(
        alias = "Match",
        alias = "AutoRemake",
        alias = "BatchRename",
        alias = "PatchMask"
    )]
    Remake,
    Editor,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SettingsSection {
    #[default]
    #[serde(alias = "Match", alias = "Enhance")]
    Models,
    AlignSegment,
    ExportRename,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MatchFilter {
    Review,
    Excluded,
    #[default]
    All,
    Matched,
    Unmatched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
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

pub(crate) struct EditorRenderRequest {
    seq: u64,
    match_epoch: u64,
    prefetch_gen: u64,
    row_idx: usize,
    raw_page: PageRef,
    top_page: Option<PageRef>,
    page_plan: PagePlan,
    cfg_v2: ConfigV2,
    no_mask: bool,
    raw_root: PathBuf,
    capabilities: CapabilityRegistry,
    prefer_project: bool,
    is_prefetch: bool,
}

pub(crate) struct EditorRemakeRequest {
    gen: u64,
    max_save_seq: u64,
    row_idx: usize,
    raw_page: PageRef,
    top_page: Option<PageRef>,
    page_plan: PagePlan,
    cfg_v2: ConfigV2,
    no_mask: bool,
    raw_root: PathBuf,
    capabilities: CapabilityRegistry,
}

#[derive(Clone)]
pub(super) struct PendingSaveSnapshot {
    pub(super) save_seq: u64,
    pub(super) save_failed: bool,
    pub(super) meta: ProjectMeta,
    pub(super) base: Arc<image::RgbImage>,
    pub(super) top: Arc<image::RgbImage>,
    pub(super) mask: GrayImage,
    pub(super) review_text: Option<GrayImage>,
}

pub(super) struct EditorSaveRequest {
    pub(super) save_seq: u64,
    pub(super) match_epoch: u64,
    pub(super) row_idx: usize,
    pub(super) recompute_issue_pixels: bool,
    pub(super) png_path: PathBuf,
    pub(super) mrp_path: PathBuf,
    pub(super) meta: ProjectMeta,
    pub(super) base: Arc<image::RgbImage>,
    pub(super) top: Arc<image::RgbImage>,
    pub(super) mask: GrayImage,
    pub(super) review_text: Option<GrayImage>,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    FolderPicked {
        raw: bool,
        result: Result<Option<PathBuf>, String>,
    },
    RenameOutputFolderPicked(Result<Option<PathBuf>, String>),
    EnvHealthChecked(Result<PathBuf, String>),
    CapabilitiesProbed(CapabilityRegistry),
    ModelDownloadProgress {
        done: usize,
        total: usize,
        filename: String,
    },
    ModelDownloadFinished {
        downloaded: usize,
        failed: Vec<(String, String)>,
        capabilities: CapabilityRegistry,
    },
    MatchProgress(MatchProgress),
    MatchFinished {
        raw_pages: Vec<PageRef>,
        candidate_pages: Vec<PageRef>,
        items: Vec<MatchItem>,
        saved_rows: HashSet<usize>,
        similarity_matrix: Vec<Vec<Option<f32>>>,
        cache_hits: usize,
        cache_total: usize,
        elapsed_ms: u128,
    },
    SimpleMatchFinished {
        by_name: bool,
        raw_pages: Vec<PageRef>,
        candidate_pages: Vec<PageRef>,
        items: Vec<MatchItem>,
        saved_rows: HashSet<usize>,
        elapsed_ms: u128,
    },
    PairScoresUpdated {
        seq: u64,
        scores: Vec<(usize, PathBuf, CropRegion, PathBuf, CropRegion, f32)>,
    },
    PairScoresFinished {
        seq: u64,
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
        mrp_saved: bool,
        issue_pixel_count: Option<usize>,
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
    PreviewPrefetched {
        match_epoch: u64,
        prefetch_gen: u64,
        row_idx: usize,
        data: PreviewData,
    },
    EditorPageSaved {
        save_seq: u64,
        match_epoch: u64,
        row_idx: usize,
        png_path: PathBuf,
        mrp_path: PathBuf,
        issue_pixel_count: usize,
        result: Result<(), String>,
    },
    EditorRemakePageFinished {
        gen: u64,
        row_idx: usize,
        png_path: PathBuf,
        issue_pixel_count: usize,
        data: Option<PreviewData>,
        result: Result<(), String>,
    },
    EditorAnomaliesScanned {
        scan_seq: u64,
        counts: BTreeMap<usize, usize>,
    },
    EditorQueueLoaded {
        load_seq: u64,
        raw_pages: Vec<PageRef>,
        candidate_pages: Vec<PageRef>,
        items: Vec<MatchItem>,
        saved_rows: HashSet<usize>,
        excluded: HashSet<PageId>,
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
    drawer_open: bool,
    #[serde(default = "default_true")]
    editor_auto_save_on_switch: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErrorSource {
    #[default]
    General,
    EnvHealth,
}

pub(crate) struct RuntimeHandles {
    pub(crate) session_manager: Arc<SessionManager>,
    pub(crate) capabilities: CapabilityRegistry,
    pub(crate) editor_worker_tx: Option<Sender<EditorRenderRequest>>,
    pub(crate) editor_worker_cfg_key: Option<String>,
    pub(crate) editor_remake_tx: Option<Sender<EditorRemakeRequest>>,
    pub(crate) editor_remake_cfg_key: Option<String>,
    pub(crate) editor_save_tx: Option<Sender<EditorSaveRequest>>,
    pub(crate) editor_pending_saves:
        Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, PendingSaveSnapshot>>>,
    pub(crate) pending_drop_images: Vec<Arc<gpui::RenderImage>>,
    pub(crate) event_tx: Sender<WorkerEvent>,
    pub(crate) event_rx: Receiver<WorkerEvent>,
}

pub struct AppState {
    pub config: RemakeConfig,
    pub active_tab: ActiveTab,
    pub theme: ThemeMode,
    pub raw_pages: Vec<PageRef>,
    pub candidate_pages: Vec<PageRef>,
    pub match_items: Vec<MatchItem>,
    pub cached_similarity_matrix: Option<Vec<Vec<Option<f32>>>>,
    pub allow_duplicate_manual: bool,
    pub match_stats: MatchStats,
    pub match_filter: MatchFilter,
    pub sort_scores: Option<bool>,
    pub sort_anomalies: bool,
    pub sort_locked: bool,
    pub sort_desc: bool,
    pub sort_menu_open: bool,
    pub editor_sort_anomalies: bool,
    pub editor_sort_desc: bool,
    pub editor_sort_menu_open: bool,
    pub large_pairs: bool,
    excluded: std::collections::HashSet<PageId>,
    pub selected_row: Option<usize>,
    pub selected_rows: HashSet<usize>,
    pub selection_anchor: Option<usize>,
    pub selected_candidate: Option<usize>,
    pub scoring_rows: HashSet<usize>,
    pub score_seq: u64,
    pub score_cancel: Arc<AtomicBool>,
    pub drawer_open: bool,
    folder_pending: bool,
    pub run_state: RunState,
    pub active_job_id: u64,
    pub preview_seq: u64,
    pub latest_preview_seq: Arc<AtomicU64>,
    pub editor_remake_active_row: Option<usize>,
    pub editor_remake_queue: std::collections::VecDeque<usize>,
    pub editor_remake_gen: u64,
    pub batch_lifecycle: BatchLifecycleState,
    pub pause_flag: Arc<AtomicBool>,
    pub pause_notify: Arc<(std::sync::Mutex<()>, std::sync::Condvar)>,
    pub cancel_flag: Arc<AtomicBool>,
    pub page_outcomes: BTreeMap<usize, PageOutcome>,
    pub page_reports: BTreeMap<usize, Vec<StageReport>>,
    pub status_message: String,
    pub env_health_status_active: bool,
    pub error_message: Option<String>,
    pub error_source: ErrorSource,
    pub config_warning: Option<String>,
    pub last_job_plan: Option<JobPlan>,
    pub model_download_status: Option<String>,
    pub model_download_active: bool,
    pub preview: Option<PreviewData>,
    pub preview_open: bool,
    pub preview_loading: bool,
    pub preview_owns_running: bool,
    pub show_mask_overlay: bool,
    pub show_issue_overlay: bool,
    pub editor_stage_layer: EditorStageLayer,
    pub editor_left_show_top: bool,
    pub editor_view_mode: EditorViewMode,
    pub editor_brush_mode: BrushStrokeMode,
    pub editor_brush_radius: u32,
    pub editor_brush_hardness: u32,
    pub editor_top_opacity: u8,
    pub editor_zoom: f32,
    pub editor_pan: (f32, f32),
    pub editor_panning: bool,
    pub editor_pan_last: Option<(f32, f32)>,
    pub editor_hover_window_pos: Option<(f32, f32)>,
    pub brush_slider_dragging: bool,
    pub hardness_slider_dragging: bool,
    pub opacity_slider_dragging: bool,
    pub editor_auto_save_on_switch: bool,
    pub settings_section: SettingsSection,
    pub open_settings_dropdown: Option<&'static str>,
    pub hovered_setting_id: Option<&'static str>,
    pub editor_saved_rows: HashSet<usize>,
    pub editor_last_saved_path: Option<PathBuf>,
    pub editor_issue_pixels: BTreeMap<usize, usize>,
    pub editor_anomaly_scanning: bool,
    editor_anomaly_scan_seq: u64,
    pub editor_queue_loading: bool,
    editor_queue_load_seq: u64,
    pub editor_save_in_flight: usize,
    editor_save_seq: u64,
    pub match_epoch: u64,
    pub editor_prefetch_gen: u64,
    pub editor_prefetch_cache: std::collections::VecDeque<(usize, PreviewData)>,
    pub last_results: Vec<PageResult>,
    pub last_rename_report: Option<RenameReport>,
    pub rename_output_dir: Option<PathBuf>,
    pub(crate) runtime: RuntimeHandles,
}

impl AppState {
    pub fn load_or_default() -> Self {
        let (event_tx, event_rx) = flume::unbounded();
        let mut state = Self {
            config: RemakeConfig::default(),
            active_tab: ActiveTab::Remake,
            theme: ThemeMode::Dark,
            raw_pages: Vec::new(),
            candidate_pages: Vec::new(),
            match_items: Vec::new(),
            cached_similarity_matrix: None,
            allow_duplicate_manual: false,
            match_stats: MatchStats::default(),
            match_filter: MatchFilter::All,
            sort_scores: None,
            sort_anomalies: false,
            sort_locked: false,
            sort_desc: false,
            sort_menu_open: false,
            editor_sort_anomalies: false,
            editor_sort_desc: false,
            editor_sort_menu_open: false,
            large_pairs: false,
            excluded: Default::default(),
            selected_row: None,
            selected_rows: HashSet::new(),
            selection_anchor: None,
            selected_candidate: None,
            scoring_rows: HashSet::new(),
            score_seq: 0,
            score_cancel: Arc::new(AtomicBool::new(false)),
            drawer_open: false,
            folder_pending: false,
            run_state: RunState::default(),
            active_job_id: 0,
            preview_seq: 0,
            latest_preview_seq: Arc::new(AtomicU64::new(0)),
            editor_remake_active_row: None,
            editor_remake_queue: std::collections::VecDeque::new(),
            editor_remake_gen: 0,
            batch_lifecycle: BatchLifecycleState::Idle,
            pause_flag: Arc::new(AtomicBool::new(false)),
            pause_notify: Arc::new((std::sync::Mutex::new(()), std::sync::Condvar::new())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            page_outcomes: BTreeMap::new(),
            page_reports: BTreeMap::new(),
            status_message: "就绪 · 请选择底图与上层图目录".to_string(),
            env_health_status_active: true,
            error_message: None,
            error_source: ErrorSource::General,
            config_warning: None,
            last_job_plan: None,
            model_download_status: None,
            model_download_active: false,
            preview: None,
            preview_open: false,
            preview_loading: false,
            preview_owns_running: false,
            show_mask_overlay: false,
            show_issue_overlay: false,
            editor_stage_layer: EditorStageLayer::Output,
            editor_left_show_top: false,
            editor_view_mode: EditorViewMode::SideBySide,
            editor_brush_mode: BrushStrokeMode::RevealTop,
            editor_brush_radius: DEFAULT_BRUSH_RADIUS,
            editor_brush_hardness: 100,
            editor_top_opacity: 100,
            editor_zoom: 1.0,
            editor_pan: (0.0, 0.0),
            editor_panning: false,
            editor_pan_last: None,
            editor_hover_window_pos: None,
            brush_slider_dragging: false,
            hardness_slider_dragging: false,
            opacity_slider_dragging: false,
            editor_auto_save_on_switch: true,
            settings_section: SettingsSection::Models,
            open_settings_dropdown: None,
            hovered_setting_id: None,
            editor_saved_rows: HashSet::new(),
            editor_last_saved_path: None,
            editor_issue_pixels: BTreeMap::new(),
            editor_anomaly_scanning: false,
            editor_anomaly_scan_seq: 0,
            editor_queue_loading: false,
            editor_queue_load_seq: 0,
            editor_save_in_flight: 0,
            editor_save_seq: 0,
            match_epoch: 0,
            editor_prefetch_gen: 0,
            editor_prefetch_cache: std::collections::VecDeque::new(),
            last_results: Vec::new(),
            last_rename_report: None,
            rename_output_dir: None,
            runtime: RuntimeHandles {
                session_manager: Arc::new(SessionManager::new()),
                capabilities: CapabilityRegistry::default(),
                editor_worker_tx: None,
                editor_worker_cfg_key: None,
                editor_remake_tx: None,
                editor_remake_cfg_key: None,
                editor_save_tx: None,
                editor_pending_saves: Arc::new(std::sync::Mutex::new(
                    std::collections::HashMap::new(),
                )),
                pending_drop_images: Vec::new(),
                event_tx,
                event_rx,
            },
        };

        let settings_text = Self::settings_path().and_then(|path| fs::read_to_string(&path).ok());
        let prefer_gpu = settings_text
            .as_deref()
            .and_then(peek_prefer_gpu_from_settings_json)
            .unwrap_or(state.config.use_gpu_directml);
        #[cfg(test)]
        {
            state.runtime.capabilities = probe_capabilities_with_manager(
                &state.runtime.session_manager,
                None,
                prefer_gpu,
                false,
            );
        }
        if let Some(text) = settings_text {
            state.apply_loaded_settings_json_with_capabilities(&text);
        }
        apply_product_defaults(&mut state.config);
        #[cfg(not(test))]
        {
            let cap_tx = state.runtime.event_tx.clone();
            let cap_sm = Arc::clone(&state.runtime.session_manager);
            let _ = std::thread::Builder::new()
                .name("capabilities-probe".into())
                .spawn(move || {
                    let caps = probe_capabilities_with_manager(&cap_sm, None, prefer_gpu, false);
                    let _ = cap_tx.send(WorkerEvent::CapabilitiesProbed(caps));
                });
        }
        // Run non-blocking startup environment self-check (weights + Python deps).
        let health_tx = state.runtime.event_tx.clone();
        let _ = std::thread::Builder::new()
            .name("env-health-check".into())
            .spawn(move || {
                let res = manga_core::layout_worker::check_environment_health();
                let _ = health_tx.send(WorkerEvent::EnvHealthChecked(res));
            });
        if state.config.match_to_dir.is_dir() && state.config.match_from_dir.is_dir() {
            state.start_editor_queue_load_async();
        }
        #[cfg(not(test))]
        {
            let missing = manga_core::model_download::missing_models(
                manga_core::model_download::DEFAULT_REQUIRED_MODELS,
                None,
            );
            if !missing.is_empty() {
                state.start_missing_models_download(missing);
            }
        }
        state
    }

    pub(crate) fn clear_error(&mut self) {
        self.error_message = None;
        self.error_source = ErrorSource::General;
    }

    pub(crate) fn set_error(&mut self, msg: impl Into<String>) {
        self.error_message = Some(msg.into());
        self.error_source = ErrorSource::General;
    }

    pub fn start_missing_models_download(&mut self, filenames: Vec<String>) {
        if filenames.is_empty() || self.model_download_active {
            return;
        }
        self.model_download_active = true;
        let total = filenames.len();
        self.model_download_status = Some(format!("下载模型 0/{total}"));
        let tx = self.runtime.event_tx.clone();
        let session_manager = Arc::clone(&self.runtime.session_manager);
        let prefer_gpu = self.config.use_gpu_directml;
        let _ = std::thread::Builder::new()
            .name("model-auto-download".into())
            .spawn(move || {
                let dest_dir = manga_core::model_download::writable_models_dir();
                let mut downloaded = 0usize;
                let mut failed = Vec::new();
                for (idx, filename) in filenames.iter().enumerate() {
                    let _ = tx.send(WorkerEvent::ModelDownloadProgress {
                        done: idx,
                        total,
                        filename: filename.clone(),
                    });
                    match manga_core::model_download::download_model_verified(filename, &dest_dir) {
                        Ok(_) => downloaded += 1,
                        Err(err) => failed.push((filename.clone(), if err.trim().is_empty() { "未知错误".to_string() } else { err })),
                    }
                }
                let capabilities =
                    probe_capabilities_with_manager(&session_manager, None, prefer_gpu, false);
                let _ = tx.send(WorkerEvent::ModelDownloadFinished {
                    downloaded,
                    failed,
                    capabilities,
                });
            });
    }

    pub fn queue_drop_preview(&mut self, preview: PreviewData) {
        if let Some(img) = preview.raw_image {
            self.runtime.pending_drop_images.push(img);
        }
        if let Some(img) = preview.out_image {
            self.runtime.pending_drop_images.push(img);
        }
        if let Some(img) = preview.mask_image {
            self.runtime.pending_drop_images.push(img);
        }
        if let Some(editor) = preview.editor {
            if let Some(img) = editor.out_image {
                self.runtime.pending_drop_images.push(img);
            }
            if let Some(img) = editor.top_image {
                self.runtime.pending_drop_images.push(img);
            }
            if let Some(img) = editor.mask_image {
                self.runtime.pending_drop_images.push(img);
            }
            if let Some(img) = editor.issue_image {
                self.runtime.pending_drop_images.push(img);
            }
            for tile in editor.stroke_tiles.into_iter().flatten() {
                self.runtime.pending_drop_images.push(tile);
            }
        }
    }

    pub fn clear_prefetch_cache(&mut self) {
        while let Some((_, old)) = self.editor_prefetch_cache.pop_front() {
            self.queue_drop_preview(old);
        }
    }
}

fn peek_prefer_gpu_from_settings_json(text: &str) -> Option<bool> {
    let value = serde_json::from_str::<serde_json::Value>(text).ok()?;
    let obj = value.as_object()?;
    let cfg_raw = if let Some(cfg_val) = obj.get("config") {
        cfg_val.to_string()
    } else {
        text.to_string()
    };
    load_config_v2_from_json(&cfg_raw)
        .ok()
        .map(|r| r.config.resource.use_gpu_directml)
}

/// Enforces the current product-default pipeline (Koharu HighRes + RoMa V2 + Hybrid mask)
/// after loading persisted settings.
fn apply_product_defaults(config: &mut RemakeConfig) {
    config.koharu_layout = true;
    config.roma_refine = true;
    config.segment_model = SegmentModel::HybridTextBubble;
}

mod batch_jobs;
mod editor_actions;
pub(crate) mod events;
mod matching;
mod settings;
#[cfg(test)]
mod tests;


const LEGACY_KNOWN_KEYS: &[&str] = &[
    "match_to_dir",
    "match_from_dir",
    "match_to_son",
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
    "fill_anomaly_mask",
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
    "overwrite_existing_remake",
    "preserve_bubble_border",
    "enable_nonrigid_refine",
    "align_review_mae_threshold",
];

/// Loads either a v2 ConfigV2 JSON object or a legacy v1 RemakeConfig JSON object,
/// preserving unknown keys and producing migration diagnostics without silently resetting config.
pub fn load_config_v2_from_json(raw: &str) -> Result<ConfigMigrationReport, String> {
    let mut val: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("JSON 解析错误: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("配置根节点必须是 JSON 对象".to_string());
    };

    let is_v2 = obj.get("version").and_then(|v| v.as_u64()) == Some(2)
        || (obj.contains_key("matching") && obj.contains_key("align") && obj.contains_key("mask"));

    if is_v2 {
        if let Some(map) = val.as_object_mut() {
            map.remove("enhance");
        }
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
    unavailable_capability_warnings_inner(cfg, registry, true, true, false)
}

pub fn unavailable_render_capability_warnings_with_registry(
    cfg: &RemakeConfig,
    registry: &CapabilityRegistry,
) -> Vec<String> {
    unavailable_capability_warnings_inner(cfg, registry, false, false, false)
}

pub fn unavailable_render_capability_warnings_for_mode(
    cfg: &RemakeConfig,
    registry: &CapabilityRegistry,
    skip_mask: bool,
) -> Vec<String> {
    unavailable_capability_warnings_inner(cfg, registry, false, false, skip_mask)
}

fn unavailable_capability_warnings_inner(
    cfg: &RemakeConfig,
    registry: &CapabilityRegistry,
    check_matcher: bool,
    include_optional: bool,
    skip_mask: bool,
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

    if check_matcher && matches!(cfg.matcher_model, MatcherModel::Dinov2) {
        if let Some(reason) = check_cap(ids::MATCHER_DINOV2, "dinov2_vits14.onnx") {
            warnings.push(format!("匹配模型 DINOv2 暂不可用（{reason}）"));
        }
    }
    if !skip_mask {
        if let Some(reason) = check_cap(ids::MASK_HYBRID_TEXT_BUBBLE, "ctd.onnx") {
            warnings.push(format!("分割模型 HybridTextBubble 暂不可用（{reason}）"));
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
    if include_optional && !skip_mask && cfg.koharu_layout {
        if has_registry {
            if !model_present("koharu.safetensors") {
                warnings.push("Koharu 布局模型暂不可用（缺少模型文件 koharu.safetensors）".to_string());
            }
        } else if let Err(reason) = manga_core::bootstrap::verify_koharu_weight(None) {
            warnings.push(format!("Koharu 布局模型暂不可用（{reason}）"));
        }
    }
    if include_optional && !skip_mask && cfg.roma_refine {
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

