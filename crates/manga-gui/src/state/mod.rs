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
    compute_project_issue_pixels, load_lightweight_project_layers, output_png_path_for_page,
    project_path_for_page,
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
    is_prefetch: bool,
}

#[derive(Clone)]
pub(super) struct PendingSaveSnapshot {
    pub(super) save_seq: u64,
    pub(super) meta: ProjectMeta,
    pub(super) base: Arc<image::RgbImage>,
    pub(super) top: Arc<image::RgbImage>,
    pub(super) mask: GrayImage,
    pub(super) review_text: Option<GrayImage>,
}

pub(super) struct EditorSaveRequest {
    pub(super) save_seq: u64,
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
    SimpleMatchFinished {
        by_name: bool,
        raw_pages: Vec<PageRef>,
        candidate_pages: Vec<PageRef>,
        items: Vec<MatchItem>,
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
    PreviewPrefetched {
        row_idx: usize,
        data: PreviewData,
    },
    EditorPageSaved {
        png_path: PathBuf,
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
    pub sort_desc: bool,
    pub sort_menu_open: bool,
    pub editor_sort_anomalies: bool,
    pub editor_sort_desc: bool,
    pub editor_sort_menu_open: bool,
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
    pub preview_loading: bool,
    pub split_ratio: f32,
    pub show_mask_overlay: bool,
    pub show_issue_overlay: bool,
    pub compare_raw_only: bool,
    pub editor_left_show_top: bool,
    pub editor_view_mode: EditorViewMode,
    pub editor_brush_mode: BrushStrokeMode,
    pub editor_brush_radius: u32,
    pub editor_brush_hardness: u32,
    pub editor_zoom: f32,
    pub editor_pan: (f32, f32),
    pub editor_panning: bool,
    pub editor_pan_last: Option<(f32, f32)>,
    pub editor_hover_window_pos: Option<(f32, f32)>,
    pub brush_slider_dragging: bool,
    pub hardness_slider_dragging: bool,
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
    editor_worker_tx: Option<Sender<EditorRenderRequest>>,
    editor_worker_cfg_key: Option<String>,
    editor_save_tx: Option<Sender<EditorSaveRequest>>,
    pub editor_save_in_flight: usize,
    editor_save_seq: u64,
    editor_pending_saves:
        Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, PendingSaveSnapshot>>>,
    pub editor_prefetch_cache: std::collections::VecDeque<(usize, PreviewData)>,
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
            sort_desc: false,
            sort_menu_open: false,
            editor_sort_anomalies: false,
            editor_sort_desc: false,
            editor_sort_menu_open: false,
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
            preview_loading: false,
            split_ratio: 0.5,
            show_mask_overlay: false,
            show_issue_overlay: false,
            compare_raw_only: false,
            editor_left_show_top: false,
            editor_view_mode: EditorViewMode::SideBySide,
            editor_brush_mode: BrushStrokeMode::RevealTop,
            editor_brush_radius: DEFAULT_BRUSH_RADIUS,
            editor_brush_hardness: 100,
            editor_zoom: 1.0,
            editor_pan: (0.0, 0.0),
            editor_panning: false,
            editor_pan_last: None,
            editor_hover_window_pos: None,
            brush_slider_dragging: false,
            hardness_slider_dragging: false,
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
            editor_worker_tx: None,
            editor_worker_cfg_key: None,
            editor_save_tx: None,
            editor_save_in_flight: 0,
            editor_save_seq: 0,
            editor_pending_saves: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            editor_prefetch_cache: std::collections::VecDeque::new(),
            zoom_percent: 100,
            last_results: Vec::new(),
            last_rename_report: None,
            rename_output_dir: None,
            event_tx,
            event_rx,
        };

        if let Some(path) = Self::settings_path() {
            if let Ok(text) = fs::read_to_string(&path) {
                state.apply_loaded_settings_json(&text);
            }
        }
        apply_product_defaults(&mut state.config);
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
        if state.config.match_to_dir.is_dir() && state.config.match_from_dir.is_dir() {
            state.start_editor_queue_load_async();
        }
        state
    }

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
mod events;
mod matching;
mod settings;
#[cfg(test)]
mod tests;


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

