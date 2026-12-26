use crate::domain::{ConfigV2, ConflictPolicy, EngineError, ErrorCode, PageId, PageLayers, PipelineStage, StageReport};
use crate::split::PageRef;
use image::{GrayImage, RgbImage};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub type ProgressCallback = Arc<dyn Fn(&str, usize, usize) + Send + Sync>;

/// Execution context passed across ports without leaking UI or global state.
#[derive(Clone, Default)]
pub struct RunContext {
    cancel_flag: Arc<AtomicBool>,
    progress_cb: Option<ProgressCallback>,
    diagnostics: Arc<Mutex<Vec<String>>>,
}

impl std::fmt::Debug for RunContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext")
            .field("cancelled", &self.is_cancelled())
            .field("has_progress_cb", &self.progress_cb.is_some())
            .field("diagnostic_count", &self.diagnostics().len())
            .finish()
    }
}

impl RunContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cancel(cancel_flag: Arc<AtomicBool>) -> Self {
        Self {
            cancel_flag,
            ..Self::default()
        }
    }

    pub fn with_progress(mut self, cb: ProgressCallback) -> Self {
        self.progress_cb = Some(cb);
        self
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed)
    }

    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancel_flag
    }

    pub fn check_cancelled(&self, stage: PipelineStage) -> Result<(), EngineError> {
        if self.is_cancelled() {
            Err(EngineError::new(
                stage,
                ErrorCode::Cancelled,
                "任务已取消",
            ))
        } else {
            Ok(())
        }
    }

    pub fn report_progress(&self, stage: &str, done: usize, total: usize) {
        if let Some(ref cb) = self.progress_cb {
            cb(stage, done, total);
        }
    }

    pub fn record_diagnostic(&self, message: impl Into<String>) {
        if let Ok(mut guard) = self.diagnostics.lock() {
            guard.push(message.into());
        }
    }

    pub fn diagnostics(&self) -> Vec<String> {
        self.diagnostics
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

/// Feature vector produced for a single page by a `FeatureExtractor`.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    pub page_id: PageId,
    pub vector: Vec<f32>,
}

/// Result of aligning a candidate page into the base page coordinate space.
#[derive(Debug, Clone)]
pub struct AlignedPage {
    pub image: RgbImage,
    pub report: StageReport,
}

/// Target specification for exporting a page's layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputPlan {
    pub page_id: PageId,
    pub output_root: PathBuf,
    pub relative_path: PathBuf,
    pub format_ext: String,
    pub jpeg_quality: u8,
    pub conflict_policy: ConflictPolicy,
}

/// Record of artifacts produced by an `Exporter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputManifest {
    pub page_id: PageId,
    pub exporter_id: String,
    pub written_files: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

pub trait FeatureExtractor {
    fn id(&self) -> &str;
    fn extract(
        &mut self,
        pages: &[PageRef],
        ctx: &RunContext,
    ) -> Result<Vec<Embedding>, EngineError>;
}

pub trait Aligner {
    fn id(&self) -> &str;
    fn align(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<AlignedPage, EngineError>;
}

pub trait Exporter {
    fn id(&self) -> &str;
    fn export(
        &self,
        layers: &PageLayers,
        target: &OutputPlan,
        ctx: &RunContext,
    ) -> Result<OutputManifest, EngineError>;
}

pub trait BubbleMaskModel {
    fn id(&self) -> &str;
    fn predict(
        &mut self,
        base: &RgbImage,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<(GrayImage, StageReport), EngineError>;
}
