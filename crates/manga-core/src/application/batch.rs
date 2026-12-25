use crate::adapters::json_escape;
use crate::domain::{
    ConfigV2, EngineError, ErrorCode, JobPlan, PageId, PageOutcome, PageOutcomeStatus, PagePlan,
    PipelineStage, StageReport,
};
use crate::ports::RunContext;
use crate::split::CropRegion;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct PageResult {
    pub display_name: String,
    pub output_path: PathBuf,
    pub elapsed_ms: u128,
    pub warning: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BatchProgress {
    pub done: usize,
    pub total: usize,
    pub current_name: String,
    pub elapsed_ms: u128,
}

/// Strict batch job lifecycle state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BatchLifecycleState {
    #[default]
    Idle,
    Queued,
    Running,
    Pausing,
    Paused,
    Cancelling,
    Cancelled,
    Completed,
    PartialFailed,
    Failed,
}

impl BatchLifecycleState {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Idle => "就绪",
            Self::Queued => "排队",
            Self::Running => "运行",
            Self::Pausing => "暂停中",
            Self::Paused => "已暂停",
            Self::Cancelling => "取消中",
            Self::Cancelled => "已取消",
            Self::Completed => "完成",
            Self::PartialFailed => "部分失败",
            Self::Failed => "失败",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Cancelled | Self::Completed | Self::PartialFailed | Self::Failed
        )
    }

    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Queued | Self::Running | Self::Pausing | Self::Paused | Self::Cancelling
        )
    }

    /// Validates and performs a state transition.
    /// Disallows skipping safety boundaries (e.g. `Running -> Cancelled`) and illegal terminal rollbacks.
    pub fn transition(self, next: BatchLifecycleState) -> Result<BatchLifecycleState, EngineError> {
        let allowed = match self {
            Self::Idle => matches!(next, Self::Queued | Self::Running),
            Self::Queued => matches!(next, Self::Running | Self::Cancelling | Self::Failed),
            Self::Running => matches!(
                next,
                Self::Pausing | Self::Cancelling | Self::Completed | Self::PartialFailed | Self::Failed
            ),
            Self::Pausing => matches!(
                next,
                Self::Paused | Self::Cancelling | Self::Completed | Self::PartialFailed | Self::Failed
            ),
            Self::Paused => matches!(next, Self::Running | Self::Cancelling),
            Self::Cancelling => matches!(next, Self::Cancelled | Self::Failed),
            Self::Cancelled | Self::Completed | Self::PartialFailed | Self::Failed => {
                matches!(next, Self::Idle)
            }
        };
        if allowed {
            Ok(next)
        } else {
            Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::InvalidConfig,
                format!(
                    "非法批次状态转换：{} ({:?}) -> {} ({:?})",
                    self.label_zh(),
                    self,
                    next.label_zh(),
                    next
                ),
            ))
        }
    }
}

/// Classifies whether an error is fatal to the whole batch (stop immediately)
/// vs. a single-page error (record Failed with retryable=true and continue).
pub fn is_fatal_batch_error(err: &EngineError) -> bool {
    matches!(
        err.code,
        ErrorCode::MissingModel | ErrorCode::InvalidShape | ErrorCode::InvalidConfig
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedPageEntry {
    /// Optional serialized stage reports. Older receipts have no diagnostics.
    #[serde(default)]
    pub reports_json: Option<String>,
    pub page_id: PageId,
    pub input_fingerprint: Option<String>,
    pub outcome: PageOutcome,
    pub output_paths: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedJobRecord {
    pub job_id: String,
    pub config_fingerprint: String,
    pub algorithm_signature: String,
    pub pages: Vec<PersistedPageEntry>,
}

impl PersistedJobRecord {
    pub fn new(
        job_id: impl Into<String>,
        config_fingerprint: impl Into<String>,
        algorithm_signature: impl Into<String>,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            config_fingerprint: config_fingerprint.into(),
            algorithm_signature: algorithm_signature.into(),
            pages: Vec::new(),
        }
    }

    pub fn from_plan(plan: &JobPlan) -> Self {
        Self::new(
            plan.job_id.clone(),
            compute_config_fingerprint(&plan.config_snapshot),
            compute_algorithm_signature(&plan.config_snapshot, &plan.resolved_models),
        )
    }

    pub fn upsert_page(&mut self, entry: PersistedPageEntry) {
        if let Some(existing) = self.pages.iter_mut().find(|p| p.page_id == entry.page_id) {
            *existing = entry;
        } else {
            self.pages.push(entry);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResumeSplit {
    pub skipped_verified: Vec<PageOutcome>,
    pub to_run: Vec<PagePlan>,
}

#[derive(Debug, Clone)]
pub struct BatchExecutionReport {
    pub final_state: BatchLifecycleState,
    pub outcomes: Vec<PageOutcome>,
    pub reports_by_page: Vec<(PageId, Vec<StageReport>)>,
    pub fatal_error: Option<EngineError>,
    pub skipped_count: usize,
    pub executed_count: usize,
}

fn region_key(region: CropRegion) -> &'static str {
    match region {
        CropRegion::Full => "full",
        CropRegion::RightHalf => "right_half",
        CropRegion::LeftHalf => "left_half",
    }
}

fn parse_region(s: &str) -> Result<CropRegion, EngineError> {
    match s {
        "full" | "Full" => Ok(CropRegion::Full),
        "right_half" | "RightHalf" => Ok(CropRegion::RightHalf),
        "left_half" | "LeftHalf" => Ok(CropRegion::LeftHalf),
        other => Err(EngineError::new(
            PipelineStage::Config,
            ErrorCode::InvalidConfig,
            format!("未知 CropRegion: {other}"),
        )),
    }
}

fn error_code_key(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::MissingModel => "missing_model",
        ErrorCode::InvalidShape => "invalid_shape",
        ErrorCode::InputChanged => "input_changed",
        ErrorCode::AlignmentFailed => "alignment_failed",
        ErrorCode::OutputConflict => "output_conflict",
        ErrorCode::Cancelled => "cancelled",
        ErrorCode::ExternalToolFailed => "external_tool_failed",
        ErrorCode::InvalidConfig => "invalid_config",
        ErrorCode::Io => "io",
        ErrorCode::Other => "other",
    }
}

fn parse_error_code(s: &str) -> ErrorCode {
    match s {
        "missing_model" | "MissingModel" => ErrorCode::MissingModel,
        "invalid_shape" | "InvalidShape" => ErrorCode::InvalidShape,
        "input_changed" | "InputChanged" => ErrorCode::InputChanged,
        "alignment_failed" | "AlignmentFailed" => ErrorCode::AlignmentFailed,
        "output_conflict" | "OutputConflict" => ErrorCode::OutputConflict,
        "cancelled" | "Cancelled" => ErrorCode::Cancelled,
        "external_tool_failed" | "ExternalToolFailed" => ErrorCode::ExternalToolFailed,
        "invalid_config" | "InvalidConfig" => ErrorCode::InvalidConfig,
        "io" | "Io" => ErrorCode::Io,
        _ => ErrorCode::Other,
    }
}

fn outcome_status_key(status: PageOutcomeStatus) -> &'static str {
    match status {
        PageOutcomeStatus::Succeeded => "succeeded",
        PageOutcomeStatus::NeedsReview => "needs_review",
        PageOutcomeStatus::Failed => "failed",
        PageOutcomeStatus::Skipped => "skipped",
        PageOutcomeStatus::Cancelled => "cancelled",
    }
}

fn parse_outcome_status(s: &str) -> Result<PageOutcomeStatus, EngineError> {
    match s {
        "succeeded" | "Succeeded" => Ok(PageOutcomeStatus::Succeeded),
        "needs_review" | "NeedsReview" => Ok(PageOutcomeStatus::NeedsReview),
        "failed" | "Failed" => Ok(PageOutcomeStatus::Failed),
        "skipped" | "Skipped" => Ok(PageOutcomeStatus::Skipped),
        "cancelled" | "Cancelled" => Ok(PageOutcomeStatus::Cancelled),
        other => Err(EngineError::new(
            PipelineStage::Config,
            ErrorCode::InvalidConfig,
            format!("未知 PageOutcomeStatus: {other}"),
        )),
    }
}

pub fn page_plan_fingerprint_key(page_id: &PageId) -> String {
    format!(
        "{}:{}:{}",
        page_id.source_root_id,
        page_id.relative_path.to_string_lossy(),
        region_key(page_id.region)
    )
}

pub fn resolve_page_input_fingerprint(plan: &JobPlan, page_plan: &PagePlan) -> Option<String> {
    if let Some(ref fp) = page_plan.raw.content_fingerprint {
        return Some(fp.clone());
    }
    let key = page_plan_fingerprint_key(&page_plan.raw.page_id());
    if let Some(fp) = plan.input_fingerprints.get(&key) {
        return Some(fp.clone());
    }
    let rel_key = page_plan.raw.relative_path.to_string_lossy().to_string();
    plan.input_fingerprints.get(&rel_key).cloned()
}

pub fn compute_algorithm_signature(
    config: &ConfigV2,
    resolved_models: &BTreeMap<String, String>,
) -> String {
    let models_part = resolved_models
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "align={};mask={};blend={};out={};fmt={:?};models=[{}]",
        config.align.algorithm_id,
        config.mask.model_id,
        config.output.blend_id,
        config.output.exporter_id,
        config.output.output_format,
        models_part
    )
}

pub fn compute_config_fingerprint(config: &ConfigV2) -> String {
    let raw = format!(
        "v={}|align={}|mask={}|blend={}|out={}|fmt={:?}|q={}|gray={}|color={}|blur={}x{}|lvl={}/{}/{:.3}|usm={:.3}/{:.3}/{}|contract={}|feather={:.3}|nonwhite={}",
        config.version,
        config.align.algorithm_id,
        config.mask.model_id,
        config.output.blend_id,
        config.output.exporter_id,
        config.output.output_format,
        config.output.jpeg_quality,
        config.enhance.auto_gray,
        config.enhance.auto_color,
        config.enhance.blur_filter.radius,
        config.enhance.blur_filter.threshold,
        config.enhance.color_level.black,
        config.enhance.color_level.white,
        config.enhance.color_level.gray,
        config.enhance.usm_filter.quantity,
        config.enhance.usm_filter.radius,
        config.enhance.usm_filter.threshold,
        config.mask.selection_contract,
        config.mask.selection_feather,
        config.mask.extract_non_white_text_alpha,
    );
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in raw.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

/// Filters a `JobPlan` for resume, skipping ONLY pages whose:
/// 1. `algorithm_signature` matches the current plan,
/// 2. `input_fingerprint` matches the current page fingerprint,
/// 3. `outcome.status == Succeeded`,
/// 4. `output_paths` is non-empty and every output file actually exists on disk.
pub fn filter_pages_for_resume(
    plan: &JobPlan,
    persisted: Option<&PersistedJobRecord>,
) -> ResumeSplit {
    let Some(record) = persisted else {
        return ResumeSplit {
            skipped_verified: Vec::new(),
            to_run: plan.pages.clone(),
        };
    };

    let expected_sig = compute_algorithm_signature(&plan.config_snapshot, &plan.resolved_models);
    if record.algorithm_signature != expected_sig {
        return ResumeSplit {
            skipped_verified: Vec::new(),
            to_run: plan.pages.clone(),
        };
    }

    let mut skipped_verified = Vec::new();
    let mut to_run = Vec::new();

    for page_plan in &plan.pages {
        let pid = page_plan.raw.page_id();
        let expected_fp = resolve_page_input_fingerprint(plan, page_plan);
        let matched_entry = record.pages.iter().find(|e| e.page_id == pid);
        let can_skip = match matched_entry {
            Some(entry) => {
                matches!(entry.outcome.status,PageOutcomeStatus::Succeeded | PageOutcomeStatus::NeedsReview)
                    && entry.input_fingerprint == expected_fp
                    && !entry.output_paths.is_empty()
                    && entry.output_paths.iter().all(|p| p.exists())
            }
            None => false,
        };
        if can_skip {
            if let Some(entry) = matched_entry {
                skipped_verified.push(entry.outcome.clone());
            }
        } else {
            to_run.push(page_plan.clone());
        }
    }

    ResumeSplit {
        skipped_verified,
        to_run,
    }
}

/// Selects only failed, retryable pages from `plan` based on `outcomes`.
pub fn select_failed_pages_for_retry(plan: &JobPlan, outcomes: &[PageOutcome]) -> Vec<PagePlan> {
    plan.pages
        .iter()
        .filter(|page_plan| {
            let pid = page_plan.raw.page_id();
            outcomes.iter().any(|o| {
                o.page_id == pid && o.status == PageOutcomeStatus::Failed && o.retryable
            })
        })
        .cloned()
        .collect()
}

/// Executes a resumable batch using an injected page runner closure, persisting each page
/// immediately after completion/failure. Fatal errors stop the batch immediately and enter `Failed`;
/// single-page errors are recorded as `Failed` (`retryable = true`) and continue to `PartialFailed`.
pub fn execute_resumable_batch<F>(
    plan: &JobPlan,
    persisted_path: Option<&Path>,
    ctx: &RunContext,
    mut run_page: F,
) -> BatchExecutionReport
where
    F: FnMut(&PagePlan, &RunContext) -> Result<(Vec<PathBuf>, Vec<StageReport>), EngineError>,
{
    let existing = persisted_path.and_then(|p| load_persisted_job_record(p).ok().flatten());
    let split = filter_pages_for_resume(plan, existing.as_ref());
    let skipped_count = split.skipped_verified.len();

    let mut record = match existing {
        Some(mut r)
            if r.algorithm_signature
                == compute_algorithm_signature(&plan.config_snapshot, &plan.resolved_models) =>
        {
            r.job_id = plan.job_id.clone();
            r
        }
        _ => PersistedJobRecord::from_plan(plan),
    };

    let mut outcomes = split.skipped_verified;
    let mut reports_by_page = Vec::new();
    let mut fatal_error: Option<EngineError> = None;
    let mut executed_count = 0usize;
    let mut has_failed = false;
    let mut cancelled = false;

    for page_plan in &split.to_run {
        let pid = page_plan.raw.page_id();
        if ctx.is_cancelled() {
            cancelled = true;
            outcomes.push(PageOutcome {
                page_id: pid,
                status: PageOutcomeStatus::Cancelled,
                output_paths: Vec::new(),
                error_code: Some(ErrorCode::Cancelled),
                message: Some("任务在页间安全边界已取消".to_string()),
                retryable: true,
                elapsed_ms: 0,
            });
            continue;
        }

        let start = Instant::now();
        executed_count += 1;
        match run_page(page_plan, ctx) {
            Ok((output_paths, stage_reports)) => {
                let elapsed_ms = start.elapsed().as_millis();
                let outcome = PageOutcome {
                    page_id: pid.clone(),
                    status: PageOutcomeStatus::Succeeded,
                    output_paths: output_paths.clone(),
                    error_code: None,
                    message: None,
                    retryable: false,
                    elapsed_ms,
                };
                record.upsert_page(PersistedPageEntry {
                    reports_json: None,
                    page_id: pid.clone(),
                    input_fingerprint: resolve_page_input_fingerprint(plan, page_plan),
                    outcome: outcome.clone(),
                    output_paths,
                });
                if let Some(p) = persisted_path {
                    let _ = save_persisted_job_record(p, &record);
                }
                reports_by_page.push((pid, stage_reports));
                outcomes.push(outcome);
            }
            Err(err) => {
                let elapsed_ms = start.elapsed().as_millis();
                if err.code == ErrorCode::Cancelled {
                    cancelled = true;
                    outcomes.push(PageOutcome {
                        page_id: pid,
                        status: PageOutcomeStatus::Cancelled,
                        output_paths: Vec::new(),
                        error_code: Some(ErrorCode::Cancelled),
                        message: Some(err.message),
                        retryable: true,
                        elapsed_ms,
                    });
                    continue;
                }
                let fatal = is_fatal_batch_error(&err);
                let outcome = PageOutcome {
                    page_id: pid.clone(),
                    status: PageOutcomeStatus::Failed,
                    output_paths: Vec::new(),
                    error_code: Some(err.code),
                    message: Some(err.message.clone()),
                    retryable: !fatal,
                    elapsed_ms,
                };
                record.upsert_page(PersistedPageEntry {
                    reports_json: None,
                    page_id: pid,
                    input_fingerprint: resolve_page_input_fingerprint(plan, page_plan),
                    outcome: outcome.clone(),
                    output_paths: Vec::new(),
                });
                if let Some(p) = persisted_path {
                    let _ = save_persisted_job_record(p, &record);
                }
                outcomes.push(outcome);
                has_failed = true;
                if fatal {
                    fatal_error = Some(err);
                    break;
                }
            }
        }
    }

    let final_state = if fatal_error.is_some() {
        BatchLifecycleState::Failed
    } else if cancelled {
        BatchLifecycleState::Cancelled
    } else if has_failed {
        BatchLifecycleState::PartialFailed
    } else {
        BatchLifecycleState::Completed
    };

    BatchExecutionReport {
        final_state,
        outcomes,
        reports_by_page,
        fatal_error,
        skipped_count,
        executed_count,
    }
}

/// Pure-std JSON serialization for `PersistedJobRecord`.
pub fn serialize_persisted_job_record(record: &PersistedJobRecord) -> String {
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"job_id\": \"{}\",\n",
        json_escape(&record.job_id)
    ));
    out.push_str(&format!(
        "  \"config_fingerprint\": \"{}\",\n",
        json_escape(&record.config_fingerprint)
    ));
    out.push_str(&format!(
        "  \"algorithm_signature\": \"{}\",\n",
        json_escape(&record.algorithm_signature)
    ));
    out.push_str("  \"pages\": [");
    if !record.pages.is_empty() {
        out.push('\n');
    }
    for (idx, p) in record.pages.iter().enumerate() {
        let fp = match &p.input_fingerprint {
            Some(s) => format!("\"{}\"", json_escape(s)),
            None => "null".to_string(),
        };
        let err_code = match p.outcome.error_code {
            Some(c) => format!("\"{}\"", error_code_key(c)),
            None => "null".to_string(),
        };
        let msg = match &p.outcome.message {
            Some(m) => format!("\"{}\"", json_escape(m)),
            None => "null".to_string(),
        };
        let out_paths = p
            .output_paths
            .iter()
            .map(|path| format!("\"{}\"", json_escape(&path.to_string_lossy())))
            .collect::<Vec<_>>()
            .join(", ");
        let outcome_paths = p
            .outcome
            .output_paths
            .iter()
            .map(|path| format!("\"{}\"", json_escape(&path.to_string_lossy())))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str("    {\n");
        out.push_str(&format!(
            "      \"page_id\": {{\"source_root_id\": \"{}\", \"relative_path\": \"{}\", \"region\": \"{}\"}},\n",
            json_escape(&p.page_id.source_root_id),
            json_escape(&p.page_id.relative_path.to_string_lossy()),
            region_key(p.page_id.region)
        ));
        if let Some(reports) = &p.reports_json {
            out.push_str(&format!("      \"reports_json\": \"{}\",\n",json_escape(reports)));
        }
        out.push_str(&format!("      \"input_fingerprint\": {fp},\n"));
        out.push_str(&format!("      \"output_paths\": [{out_paths}],\n"));
        out.push_str("      \"outcome\": {\n");
        out.push_str(&format!(
            "        \"status\": \"{}\",\n",
            outcome_status_key(p.outcome.status)
        ));
        out.push_str(&format!("        \"output_paths\": [{outcome_paths}],\n"));
        out.push_str(&format!("        \"error_code\": {err_code},\n"));
        out.push_str(&format!("        \"message\": {msg},\n"));
        out.push_str(&format!(
            "        \"retryable\": {},\n",
            p.outcome.retryable
        ));
        out.push_str(&format!("        \"elapsed_ms\": {}\n", p.outcome.elapsed_ms));
        out.push_str("      }\n");
        out.push_str("    }");
        if idx + 1 < record.pages.len() {
            out.push(',');
        }
        out.push('\n');
    }
    if !record.pages.is_empty() {
        out.push_str("  ");
    }
    out.push_str("]\n}\n");
    out
}

/// Atomically writes `record` to a same-volume temporary file and renames it into `path`.
pub fn save_persisted_job_record(
    path: &Path,
    record: &PersistedJobRecord,
) -> Result<(), EngineError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                EngineError::new(
                    PipelineStage::Export,
                    ErrorCode::Io,
                    format!("创建断点目录失败: {e}"),
                )
            })?;
        }
    }
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "batch_state.json".to_string());
    let tmp_path = path.with_file_name(format!(".tmp_{file_name}_{ts}_{nonce}"));
    let payload = serialize_persisted_job_record(record);
    if let Err(e) = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(payload.as_bytes())?;
        f.sync_all()
    })() {
        let _ = fs::remove_file(&tmp_path);
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("写入断点临时文件失败: {e}"),
        ));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(EngineError::new(PipelineStage::Export, ErrorCode::Io,
            format!("无法提交断点，原记录已保留: {e}")));
    }
    Ok(())
}

/// Loads a persisted job record if `path` exists.
pub fn load_persisted_job_record(path: &Path) -> Result<Option<PersistedJobRecord>, EngineError> {
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| {
        EngineError::new(
            PipelineStage::Config,
            ErrorCode::Io,
            format!("读取断点记录失败: {e}"),
        )
    })?;
    deserialize_persisted_job_record(&text).map(Some)
}

/// Minimal pure-std JSON parser supporting the exact schema emitted by `serialize_persisted_job_record`.
pub fn deserialize_persisted_job_record(input: &str) -> Result<PersistedJobRecord, EngineError> {
    let mut parser = MiniJsonParser::new(input);
    let val = parser.parse_value()?;
    let obj = val.as_object().ok_or_else(|| {
        EngineError::new(
            PipelineStage::Config,
            ErrorCode::InvalidConfig,
            "断点记录根节点必须是对象",
        )
    })?;

    let job_id = req_str(obj, "job_id")?;
    let config_fingerprint = req_str(obj, "config_fingerprint")?;
    let algorithm_signature = req_str(obj, "algorithm_signature")?;
    let pages_val = obj
        .get("pages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            EngineError::new(
                PipelineStage::Config,
                ErrorCode::InvalidConfig,
                "断点记录缺少 pages 数组",
            )
        })?;

    let mut pages = Vec::with_capacity(pages_val.len());
    for item in pages_val {
        let p_obj = item.as_object().ok_or_else(|| {
            EngineError::new(
                PipelineStage::Config,
                ErrorCode::InvalidConfig,
                "pages 元素必须是对象",
            )
        })?;
        let pid_obj = p_obj
            .get("page_id")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                EngineError::new(
                    PipelineStage::Config,
                    ErrorCode::InvalidConfig,
                    "page 缺少 page_id 对象",
                )
            })?;
        let page_id = PageId {
            source_root_id: req_str(pid_obj, "source_root_id")?,
            relative_path: PathBuf::from(req_str(pid_obj, "relative_path")?),
            region: parse_region(&req_str(pid_obj, "region")?)?,
        };
        let input_fingerprint = opt_str(p_obj, "input_fingerprint");
        let output_paths = opt_path_array(p_obj, "output_paths");
        let o_obj = p_obj
            .get("outcome")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                EngineError::new(
                    PipelineStage::Config,
                    ErrorCode::InvalidConfig,
                    "page 缺少 outcome 对象",
                )
            })?;
        let status = parse_outcome_status(&req_str(o_obj, "status")?)?;
        let outcome_paths = opt_path_array(o_obj, "output_paths");
        let error_code = opt_str(o_obj, "error_code").map(|s| parse_error_code(&s));
        let message = opt_str(o_obj, "message");
        let retryable = o_obj
            .get("retryable")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let elapsed_ms = o_obj
            .get("elapsed_ms")
            .and_then(|v| v.as_u128())
            .unwrap_or(0);

        pages.push(PersistedPageEntry {
            reports_json: opt_str(p_obj, "reports_json"),
            page_id: page_id.clone(),
            input_fingerprint,
            outcome: PageOutcome {
                page_id,
                status,
                output_paths: outcome_paths,
                error_code,
                message,
                retryable,
                elapsed_ms,
            },
            output_paths,
        });
    }

    Ok(PersistedJobRecord {
        job_id,
        config_fingerprint,
        algorithm_signature,
        pages,
    })
}

fn req_str(obj: &BTreeMap<String, MiniJson>, key: &str) -> Result<String, EngineError> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| {
            EngineError::new(
                PipelineStage::Config,
                ErrorCode::InvalidConfig,
                format!("断点记录缺少字符串字段 `{key}`"),
            )
        })
}

fn opt_str(obj: &BTreeMap<String, MiniJson>, key: &str) -> Option<String> {
    obj.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

fn opt_path_array(obj: &BTreeMap<String, MiniJson>, key: &str) -> Vec<PathBuf> {
    obj.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(PathBuf::from))
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Debug, Clone)]
enum MiniJson {
    Null,
    Bool(bool),
    Number(u128),
    Str(String),
    Array(Vec<MiniJson>),
    Object(BTreeMap<String, MiniJson>),
}

impl MiniJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_u128(&self) -> Option<u128> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[MiniJson]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    fn as_object(&self) -> Option<&BTreeMap<String, MiniJson>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }
}

struct MiniJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn err(msg: impl Into<String>) -> EngineError {
        EngineError::new(PipelineStage::Config, ErrorCode::InvalidConfig, msg)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), EngineError> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(Self::err(format!(
                "JSON 解析错误：预期 '{}' 实际 {:?} (pos={})",
                expected as char, other, self.pos
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<MiniJson, EngineError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(MiniJson::Str),
            Some(b't') => self.parse_literal(b"true", MiniJson::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", MiniJson::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", MiniJson::Null),
            Some(b) if b.is_ascii_digit() => self.parse_number().map(MiniJson::Number),
            other => Err(Self::err(format!(
                "JSON 解析错误：未知起始字节 {:?} (pos={})",
                other, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: MiniJson) -> Result<MiniJson, EngineError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(Self::err(format!(
                "JSON 解析错误：无效字面量 (pos={})",
                self.pos
            )))
        }
    }

    fn parse_number(&mut self) -> Result<u128, EngineError> {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| Self::err(e.to_string()))?;
        s.parse::<u128>().map_err(|e| Self::err(e.to_string()))
    }

    fn parse_string(&mut self) -> Result<String, EngineError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(Self::err("JSON 字符串转义截断"));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(Self::err("JSON \\u 转义截断"));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| Self::err(e.to_string()))?;
                        let code = u16::from_str_radix(hex, 16)
                            .map_err(|e| Self::err(e.to_string()))?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(u32::from(code)) {
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(Self::err(format!("JSON 未知转义: \\{}", other as char)));
                    }
                }
            } else {
                // Handle multi-byte UTF-8 sequence directly from slice.
                self.pos -= 1;
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|e| Self::err(e.to_string()))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| Self::err("JSON UTF-8 解析失败"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(Self::err("JSON 字符串未闭合"))
    }

    fn parse_array(&mut self) -> Result<MiniJson, EngineError> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(MiniJson::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(MiniJson::Array(items));
                }
                _ => return Err(Self::err("JSON 数组缺少 ',' 或 ']'")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<MiniJson, EngineError> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(MiniJson::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(MiniJson::Object(map));
                }
                _ => return Err(Self::err("JSON 对象缺少 ',' 或 '}'")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{ConflictPolicy, PageRecord};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    struct TempTestDir(PathBuf);
    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let n = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("{prefix}_{ts}_{n}"));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }
    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_plan(dir: &Path, count: usize) -> JobPlan {
        let mut pages = Vec::new();
        let mut fps = BTreeMap::new();
        for i in 0..count {
            let name = format!("page_{:02}.png", i + 1);
            let fp = format!("fp_{i}");
            let raw = PageRecord {
                path: dir.join(&name),
                region: CropRegion::Full,
                display_name: name.clone(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from(&name),
                content_fingerprint: Some(fp.clone()),
            };
            let key = page_plan_fingerprint_key(&raw.page_id());
            fps.insert(key, fp);
            pages.push(PagePlan {
                raw,
                matched: None,
                decision: None,
                no_mask: false,
            });
        }
        JobPlan::new(
            "job_test",
            dir.join("out"),
            ConfigV2::default(),
            BTreeMap::new(),
            pages,
            fps,
            ConflictPolicy::FailOnConflict,
        )
    }

    #[test]
    fn test_t10_batch_lifecycle_transitions() {
        let s = BatchLifecycleState::Idle;
        let s = s.transition(BatchLifecycleState::Queued).expect("idle->queued");
        let s = s.transition(BatchLifecycleState::Running).expect("queued->running");
        // Cannot skip Cancelling directly.
        assert!(s.transition(BatchLifecycleState::Cancelled).is_err());
        let s = s.transition(BatchLifecycleState::Pausing).expect("running->pausing");
        let s = s.transition(BatchLifecycleState::Paused).expect("pausing->paused");
        let s = s.transition(BatchLifecycleState::Running).expect("paused->running");
        let s = s.transition(BatchLifecycleState::Cancelling).expect("running->cancelling");
        let s = s.transition(BatchLifecycleState::Cancelled).expect("cancelling->cancelled");
        // Illegal terminal rollback.
        assert!(s.transition(BatchLifecycleState::Running).is_err());
        assert!(s.transition(BatchLifecycleState::Completed).is_err());
        assert!(BatchLifecycleState::Completed
            .transition(BatchLifecycleState::Running)
            .is_err());
        assert!(BatchLifecycleState::Failed
            .transition(BatchLifecycleState::Completed)
            .is_err());
        // Allowed reset to Idle.
        assert_eq!(
            s.transition(BatchLifecycleState::Idle).expect("cancelled->idle"),
            BatchLifecycleState::Idle
        );
    }

    #[test]
    fn test_t10_third_page_failure_and_retry_only_failed() {
        let tmp = TempTestDir::new("t10_retry");
        let state_file = tmp.0.join("batch_state.json");
        let plan = make_plan(&tmp.0, 4);
        let ctx = RunContext::with_cancel(Arc::new(AtomicBool::new(false)));

        let mut executed = Vec::new();
        let report = execute_resumable_batch(&plan, Some(&state_file), &ctx, |pp, _| {
            let name = pp.raw.display_name.clone();
            executed.push(name.clone());
            if name == "page_03.png" {
                return Err(EngineError::new(
                    PipelineStage::Align,
                    ErrorCode::AlignmentFailed,
                    "第 3 页配准内点不足",
                ));
            }
            let out = tmp.0.join("out").join(&name);
            fs::create_dir_all(out.parent().expect("parent")).expect("mkdir");
            fs::write(&out, format!("content_{name}")).expect("write");
            Ok((vec![out], Vec::new()))
        });

        assert_eq!(report.final_state, BatchLifecycleState::PartialFailed);
        assert_eq!(executed.len(), 4);
        assert_eq!(
            report.outcomes[2].status,
            PageOutcomeStatus::Failed
        );
        assert!(report.outcomes[2].retryable);
        assert!(report.outcomes[2]
            .message
            .as_deref()
            .unwrap_or("")
            .contains("第 3 页配准内点不足"));

        // Retry only failed pages.
        let retry_pages = select_failed_pages_for_retry(&plan, &report.outcomes);
        assert_eq!(retry_pages.len(), 1);
        assert_eq!(retry_pages[0].raw.display_name, "page_03.png");

        let p1_path = tmp.0.join("out/page_01.png");
        let p1_before = fs::read(&p1_path).expect("read p1");
        let p1_mtime_before = fs::metadata(&p1_path).expect("meta p1").modified().expect("mtime");

        let mut retried = Vec::new();
        let retry_report = execute_resumable_batch(&plan, Some(&state_file), &ctx, |pp, _| {
            let name = pp.raw.display_name.clone();
            retried.push(name.clone());
            let out = tmp.0.join("out").join(&name);
            fs::write(&out, format!("retried_{name}")).expect("write retry");
            Ok((vec![out], Vec::new()))
        });

        assert_eq!(retry_report.final_state, BatchLifecycleState::Completed);
        assert_eq!(retried, vec!["page_03.png".to_string()]);
        assert_eq!(fs::read(&p1_path).expect("read p1 after"), p1_before);
        assert_eq!(
            fs::metadata(&p1_path).expect("meta p1 after").modified().expect("mtime after"),
            p1_mtime_before
        );
    }

    #[test]
    fn test_t10_resume_after_interrupt_skips_verified_and_reruns_changed() {
        let tmp = TempTestDir::new("t10_resume");
        let state_file = tmp.0.join("batch_state.json");
        let mut plan = make_plan(&tmp.0, 4);
        let out_dir = tmp.0.join("out");
        fs::create_dir_all(&out_dir).expect("mkdir");

        // Simulate first 2 pages completed & persisted before process interruption.
        let mut record = PersistedJobRecord::from_plan(&plan);
        for i in 0..2 {
            let pp = &plan.pages[i];
            let out = out_dir.join(&pp.raw.display_name);
            fs::write(&out, format!("verified_{i}")).expect("write");
            let pid = pp.raw.page_id();
            record.upsert_page(PersistedPageEntry {
                reports_json: None,
                page_id: pid.clone(),
                input_fingerprint: resolve_page_input_fingerprint(&plan, pp),
                outcome: PageOutcome {
                    page_id: pid,
                    status: PageOutcomeStatus::Succeeded,
                    output_paths: vec![out.clone()],
                    error_code: None,
                    message: None,
                    retryable: false,
                    elapsed_ms: 10,
                },
                output_paths: vec![out],
            });
        }
        save_persisted_job_record(&state_file, &record).expect("save record");

        let p1_path = out_dir.join("page_01.png");
        let p2_path = out_dir.join("page_02.png");
        let p1_bytes = fs::read(&p1_path).expect("read p1");
        let p2_bytes = fs::read(&p2_path).expect("read p2");
        let p1_mtime = fs::metadata(&p1_path).expect("meta p1").modified().expect("mtime p1");
        let p2_mtime = fs::metadata(&p2_path).expect("meta p2").modified().expect("mtime p2");

        // Resume: only pages 3 and 4 should run.
        let loaded = load_persisted_job_record(&state_file)
            .expect("load ok")
            .expect("some record");
        let split = filter_pages_for_resume(&plan, Some(&loaded));
        assert_eq!(split.skipped_verified.len(), 2);
        assert_eq!(split.to_run.len(), 2);
        assert_eq!(split.to_run[0].raw.display_name, "page_03.png");
        assert_eq!(split.to_run[1].raw.display_name, "page_04.png");
        assert_eq!(fs::read(&p1_path).expect("p1 bytes"), p1_bytes);
        assert_eq!(fs::read(&p2_path).expect("p2 bytes"), p2_bytes);
        assert_eq!(fs::metadata(&p1_path).expect("p1 m").modified().expect("mt"), p1_mtime);
        assert_eq!(fs::metadata(&p2_path).expect("p2 m").modified().expect("mt"), p2_mtime);

        // Mutate page 1 input fingerprint -> page 1 must be re-included in to_run.
        plan.pages[0].raw.content_fingerprint = Some("fp_0_changed".to_string());
        let split_changed = filter_pages_for_resume(&plan, Some(&loaded));
        assert_eq!(split_changed.skipped_verified.len(), 1);
        assert_eq!(split_changed.to_run.len(), 3);
        assert_eq!(split_changed.to_run[0].raw.display_name, "page_01.png");
    }

    #[test]
    fn test_t10_fatal_missing_model_stops_batch_immediately() {
        let tmp = TempTestDir::new("t10_fatal");
        let state_file = tmp.0.join("batch_state.json");
        let plan = make_plan(&tmp.0, 4);
        let ctx = RunContext::with_cancel(Arc::new(AtomicBool::new(false)));

        let mut called = 0usize;
        let report = execute_resumable_batch(&plan, Some(&state_file), &ctx, |_, _| {
            called += 1;
            Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::MissingModel,
                "bubble_unet.onnx 缺失",
            ))
        });

        assert_eq!(report.final_state, BatchLifecycleState::Failed);
        assert_eq!(called, 1, "fatal MissingModel must stop batch immediately");
        assert!(report.fatal_error.is_some());
        assert_eq!(report.outcomes.len(), 1);
        assert!(!report.outcomes[0].retryable);
    }
}
