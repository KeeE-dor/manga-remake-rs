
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
#[derive(Serialize, Deserialize)]
struct PageIdWire {
    source_root_id: String,
    relative_path: PathBuf,
    region: String,
}

#[derive(Serialize, Deserialize)]
struct PageOutcomeWire {
    status: String,
    #[serde(default)]
    output_paths: Vec<PathBuf>,
    error_code: Option<String>,
    message: Option<String>,
    #[serde(default)]
    retryable: bool,
    #[serde(default)]
    elapsed_ms: u128,
}

#[derive(Serialize, Deserialize)]
struct PersistedPageEntryWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reports_json: Option<String>,
    page_id: PageIdWire,
    input_fingerprint: Option<String>,
    #[serde(default)]
    output_paths: Vec<PathBuf>,
    outcome: PageOutcomeWire,
}

#[derive(Serialize, Deserialize)]
struct PersistedJobRecordWire {
    job_id: String,
    config_fingerprint: String,
    algorithm_signature: String,
    pages: Vec<PersistedPageEntryWire>,
}

/// JSON serialization for `PersistedJobRecord` keeping `snake_case` enums and omitting `outcome.page_id`.
pub fn serialize_persisted_job_record(record: &PersistedJobRecord) -> String {
    let wire = PersistedJobRecordWire {
        job_id: record.job_id.clone(),
        config_fingerprint: record.config_fingerprint.clone(),
        algorithm_signature: record.algorithm_signature.clone(),
        pages: record
            .pages
            .iter()
            .map(|p| PersistedPageEntryWire {
                reports_json: p.reports_json.clone(),
                page_id: PageIdWire {
                    source_root_id: p.page_id.source_root_id.clone(),
                    relative_path: p.page_id.relative_path.clone(),
                    region: region_key(p.page_id.region).to_string(),
                },
                input_fingerprint: p.input_fingerprint.clone(),
                output_paths: p.output_paths.clone(),
                outcome: PageOutcomeWire {
                    status: outcome_status_key(p.outcome.status).to_string(),
                    output_paths: p.outcome.output_paths.clone(),
                    error_code: p
                        .outcome
                        .error_code
                        .map(|c| error_code_key(c).to_string()),
                    message: p.outcome.message.clone(),
                    retryable: p.outcome.retryable,
                    elapsed_ms: p.outcome.elapsed_ms,
                },
            })
            .collect(),
    };
    let mut json =
        serde_json::to_string_pretty(&wire).expect("serialize PersistedJobRecordWire");
    json.push('\n');
    json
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
/// Deserializes a `PersistedJobRecord` using `serde_json` Wire DTOs.
/// Backfills outer `page_id` into `outcome.page_id` and accepts both `snake_case` and `PascalCase` enums.
pub fn deserialize_persisted_job_record(input: &str) -> Result<PersistedJobRecord, EngineError> {
    let wire: PersistedJobRecordWire = serde_json::from_str(input).map_err(|e| {
        EngineError::new(
            PipelineStage::Config,
            ErrorCode::InvalidConfig,
            format!("JSON 解析错误：{e}"),
        )
    })?;

    let mut pages = Vec::with_capacity(wire.pages.len());
    for entry in wire.pages {
        let page_id = PageId {
            source_root_id: entry.page_id.source_root_id,
            relative_path: entry.page_id.relative_path,
            region: parse_region(&entry.page_id.region)?,
        };
        let status = parse_outcome_status(&entry.outcome.status)?;
        let error_code = entry
            .outcome
            .error_code
            .as_deref()
            .map(parse_error_code);

        pages.push(PersistedPageEntry {
            reports_json: entry.reports_json,
            page_id: page_id.clone(),
            input_fingerprint: entry.input_fingerprint,
            outcome: PageOutcome {
                page_id,
                status,
                output_paths: entry.outcome.output_paths,
                error_code,
                message: entry.outcome.message,
                retryable: entry.outcome.retryable,
                elapsed_ms: entry.outcome.elapsed_ms,
            },
            output_paths: entry.output_paths,
        });
    }

    Ok(PersistedJobRecord {
        job_id: wire.job_id,
        config_fingerprint: wire.config_fingerprint,
        algorithm_signature: wire.algorithm_signature,
        pages,
    })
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
    fn test_deserialize_legacy_json_without_outcome_page_id_and_mixed_enum_casing() {
        let legacy_json = r#"{
  "job_id": "job_legacy",
  "config_fingerprint": "0123456789abcdef",
  "algorithm_signature": "align=direct;mask=unet",
  "pages": [
    {
      "page_id": {"source_root_id": "raw", "relative_path": "ch1/p01.png", "region": "RightHalf"},
      "input_fingerprint": "fp_01",
      "output_paths": ["out/p01.png"],
      "outcome": {
        "status": "Succeeded",
        "output_paths": ["out/p01.png"],
        "error_code": null,
        "message": null,
        "retryable": false,
        "elapsed_ms": 42
      }
    },
    {
      "page_id": {"source_root_id": "raw", "relative_path": "ch1/p02.png", "region": "left_half"},
      "input_fingerprint": null,
      "output_paths": [],
      "outcome": {
        "status": "failed",
        "output_paths": [],
        "error_code": "SomeFutureUnknownError",
        "message": "unexpected failure",
        "retryable": true,
        "elapsed_ms": 7
      }
    }
  ]
}"#;

        let record = deserialize_persisted_job_record(legacy_json)
            .expect("legacy json must deserialize cleanly");
        assert_eq!(record.job_id, "job_legacy");
        assert_eq!(record.pages.len(), 2);

        let p0 = &record.pages[0];
        assert_eq!(p0.page_id.region, CropRegion::RightHalf);
        assert_eq!(p0.outcome.page_id, p0.page_id);
        assert_eq!(p0.outcome.status, PageOutcomeStatus::Succeeded);
        assert_eq!(p0.outcome.error_code, None);
        assert_eq!(p0.outcome.elapsed_ms, 42);

        let p1 = &record.pages[1];
        assert_eq!(p1.page_id.region, CropRegion::LeftHalf);
        assert_eq!(p1.outcome.page_id, p1.page_id);
        assert_eq!(p1.outcome.status, PageOutcomeStatus::Failed);
        assert_eq!(p1.outcome.error_code, Some(ErrorCode::Other));
        assert!(p1.outcome.retryable);
        assert_eq!(p1.outcome.message.as_deref(), Some("unexpected failure"));

        // Re-serialization keeps snake_case and omits outcome.page_id.
        let reserialized = serialize_persisted_job_record(&record);
        assert!(reserialized.contains("\"right_half\""));
        assert!(reserialized.contains("\"succeeded\""));
        let reparsed: serde_json::Value =
            serde_json::from_str(&reserialized).expect("valid json");
        assert!(reparsed["pages"][0]["outcome"].get("page_id").is_none());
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
