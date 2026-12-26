use crate::domain::config_v2::ConfigV2;
use crate::domain::error::{EngineError, ErrorCode, PipelineStage};
use crate::split::{CropRegion, PageRef};
use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageId {
    pub source_root_id: String,
    pub relative_path: PathBuf,
    pub region: CropRegion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRecord {
    pub path: PathBuf,
    pub region: CropRegion,
    pub display_name: String,
    pub source_root_id: String,
    pub relative_path: PathBuf,
    pub content_fingerprint: Option<String>,
}

impl PageRecord {
    pub fn from_page_ref(
        page: &PageRef,
        source_root_id: impl Into<String>,
        relative_path: PathBuf,
        content_fingerprint: Option<String>,
    ) -> Self {
        Self {
            path: page.path.clone(),
            region: page.region,
            display_name: page.display_name.clone(),
            source_root_id: source_root_id.into(),
            relative_path,
            content_fingerprint,
        }
    }

    pub fn page_id(&self) -> PageId {
        PageId {
            source_root_id: self.source_root_id.clone(),
            relative_path: self.relative_path.clone(),
            region: self.region,
        }
    }

    pub fn to_page_ref(&self) -> PageRef {
        PageRef {
            path: self.path.clone(),
            region: self.region,
            display_name: self.display_name.clone(),
            source_root_id: self.source_root_id.clone(),
            relative_path: self.relative_path.clone(),
            content_fingerprint: self.content_fingerprint.clone(),
        }
    }
}

impl From<&PageRecord> for PageRef {
    fn from(record: &PageRecord) -> Self {
        record.to_page_ref()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchCandidate {
    pub page_id: PageId,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatchSource {
    Auto,
    Manual,
    ByOrder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatchStatus {
    Confirmed,
    NeedsReview,
    Unmatched,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchDecision {
    pub raw_page: PageId,
    pub matched_page: Option<PageId>,
    pub source: MatchSource,
    pub score: Option<f32>,
    #[serde(default)]
    pub second_best_gap: Option<f32>,
    pub candidates: Vec<MatchCandidate>,
    pub status: MatchStatus,
    pub reason: Option<String>,
    pub locked: bool,
}

impl MatchDecision {
    pub fn auto(
        raw_page: PageId,
        matched_page: Option<PageId>,
        score: Option<f32>,
        candidates: Vec<MatchCandidate>,
        status: MatchStatus,
        reason: Option<String>,
    ) -> Self {
        Self {
            raw_page,
            matched_page,
            source: MatchSource::Auto,
            score,
            second_best_gap: None,
            candidates,
            status,
            reason,
            locked: false,
        }
    }

    /// Manual decisions never carry fabricated model similarity scores.
    pub fn manual(
        raw_page: PageId,
        matched_page: Option<PageId>,
        status: MatchStatus,
        reason: Option<String>,
    ) -> Self {
        Self {
            raw_page,
            matched_page,
            source: MatchSource::Manual,
            score: None,
            second_best_gap: None,
            candidates: Vec::new(),
            status,
            reason,
            locked: true,
        }
    }

    /// By-order decisions never carry fabricated model similarity scores.
    pub fn by_order(
        raw_page: PageId,
        matched_page: Option<PageId>,
        reason: Option<String>,
    ) -> Self {
        let status = if matched_page.is_some() {
            MatchStatus::NeedsReview
        } else {
            MatchStatus::Unmatched
        };
        Self {
            raw_page,
            matched_page,
            source: MatchSource::ByOrder,
            score: None,
            second_best_gap: None,
            candidates: Vec::new(),
            status,
            reason,
            locked: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[derive(Default)]
pub enum ConflictPolicy {
    #[default]
    FailOnConflict,
    SaveNewVersion,
    Overwrite,
}


#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PagePlan {
    pub raw: PageRecord,
    pub matched: Option<PageRecord>,
    pub decision: Option<MatchDecision>,
    pub no_mask: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobPlan {
    pub job_id: String,
    pub output_root: PathBuf,
    pub config_version: u32,
    pub config_snapshot: ConfigV2,
    pub resolved_models: BTreeMap<String, String>,
    pub pages: Vec<PagePlan>,
    pub input_fingerprints: BTreeMap<String, String>,
    pub conflict_policy: ConflictPolicy,
}

impl JobPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        job_id: impl Into<String>,
        output_root: PathBuf,
        config_snapshot: ConfigV2,
        resolved_models: BTreeMap<String, String>,
        pages: Vec<PagePlan>,
        input_fingerprints: BTreeMap<String, String>,
        conflict_policy: ConflictPolicy,
    ) -> Self {
        let config_version = config_snapshot.version;
        Self {
            job_id: job_id.into(),
            output_root,
            config_version,
            config_snapshot,
            resolved_models,
            pages,
            input_fingerprints,
            conflict_policy,
        }
    }
}

pub const WARN_ALIGN_NEEDS_REVIEW: &str = "align.needs_review";
pub const WARN_ALIGN_FALLBACK: &str = "align.fallback";
pub const WARN_MASK_EMPTY: &str = "mask.empty";
pub const WARN_MASK_EXCESSIVE_DIFF: &str = "mask.excessive_diff";

pub fn warning_requires_review(code: &str) -> bool {
    matches!(
        code,
        WARN_ALIGN_NEEDS_REVIEW
            | WARN_ALIGN_FALLBACK
            | WARN_MASK_EMPTY
            | WARN_MASK_EXCESSIVE_DIFF
    ) || code.starts_with("overlay.") || code.starts_with("对齐需复核")
        || code.starts_with("自动蒙版为空")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignmentQualityGrade {
    Good,
    Warning,
    Poor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentMetrics {
    pub mode_used: String,
    pub mae_before: Option<f32>,
    pub mae_after: f32,
    pub inliers: Option<usize>,
    pub total_matches: Option<usize>,
    pub inlier_ratio: Option<f32>,
    pub median_reproj_error_px: Option<f32>,
    pub p95_reproj_error_px: Option<f32>,
    pub max_displacement_px: Option<f32>,
    pub quality_grade: AlignmentQualityGrade,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignMetrics {
    pub keypoints_base: usize,
    pub keypoints_top: usize,
    pub matches: usize,
    pub inliers: usize,
    pub inlier_ratio: f32,
    pub median_reproj_error_px: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageReport {
    pub page_id: PageId,
    pub stage: PipelineStage,
    pub requested_algorithm: String,
    pub actual_algorithm: String,
    pub device: String,
    pub elapsed_ms: u128,
    pub warning_codes: Vec<String>,
    pub fallback_reason: Option<String>,
    pub align_metrics: Option<AlignMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_metrics: Option<AlignmentMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PageLayers {
    pub base: RgbImage,
    pub top: RgbImage,
    pub mask: Option<GrayImage>,
    pub review_text: Option<GrayImage>,
    pub flattened: RgbImage,
    pub reports: Vec<StageReport>,
}

impl PageLayers {
    pub fn validate_geometry(&self) -> Result<(), EngineError> {
        let base_dim = self.base.dimensions();
        if self.top.dimensions() != base_dim {
            return Err(EngineError::new(
                PipelineStage::Blend,
                ErrorCode::InvalidShape,
                format!(
                    "top layer dimensions {:?} != base dimensions {:?}",
                    self.top.dimensions(),
                    base_dim
                ),
            ));
        }
        if self.flattened.dimensions() != base_dim {
            return Err(EngineError::new(
                PipelineStage::Blend,
                ErrorCode::InvalidShape,
                format!(
                    "flattened dimensions {:?} != base dimensions {:?}",
                    self.flattened.dimensions(),
                    base_dim
                ),
            ));
        }
        if let Some(ref mask) = self.mask {
            if mask.dimensions() != base_dim {
                return Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::InvalidShape,
                    format!(
                        "mask dimensions {:?} != base dimensions {:?}",
                        mask.dimensions(),
                        base_dim
                    ),
                ));
            }
        }
        if let Some(ref review_text) = self.review_text {
            if review_text.dimensions() != base_dim {
                return Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::InvalidShape,
                    format!(
                        "review_text dimensions {:?} != base dimensions {:?}",
                        review_text.dimensions(),
                        base_dim
                    ),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageOutcomeStatus {
    Succeeded,
    NeedsReview,
    Failed,
    Skipped,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageOutcome {
    pub page_id: PageId,
    pub status: PageOutcomeStatus,
    pub output_paths: Vec<PathBuf>,
    pub error_code: Option<ErrorCode>,
    pub message: Option<String>,
    pub retryable: bool,
    pub elapsed_ms: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchSummary {
    pub total: usize,
    pub succeeded: usize,
    pub needs_review: usize,
    pub failed: usize,
    pub skipped: usize,
    pub cancelled: usize,
}

impl BatchSummary {
    pub fn from_outcomes(outcomes: &[PageOutcome]) -> Self {
        let mut s = Self {
            total: outcomes.len(),
            ..Self::default()
        };
        for o in outcomes {
            match o.status {
                PageOutcomeStatus::Succeeded => s.succeeded += 1,
                PageOutcomeStatus::NeedsReview => s.needs_review += 1,
                PageOutcomeStatus::Failed => s.failed += 1,
                PageOutcomeStatus::Skipped => s.skipped += 1,
                PageOutcomeStatus::Cancelled => s.cancelled += 1,
            }
        }
        s
    }

    pub fn is_balanced(&self) -> bool {
        self.succeeded + self.needs_review + self.failed + self.skipped + self.cancelled
            == self.total
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        let sum = self.succeeded + self.needs_review + self.failed + self.skipped + self.cancelled;
        if sum != self.total {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                format!("batch summary count mismatch: sum={sum} != total={}", self.total),
            ));
        }
        Ok(())
    }
}
