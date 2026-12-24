pub mod cache;
pub mod export;
pub mod onnx;

pub use cache::{
    CacheLookup, CacheMetrics, CachedFeatureExtractor, FeatureCacheConfig, FeatureCacheKey,
    FeatureCacheStore,
};

pub use export::{
    json_escape, resolve_layered_dir_base_image, ImageExporter, LayeredDirExporter,
    NativePsdExporter, PhotoshopExporter, PsBridgeFn, TempPathGuard,
};
pub use onnx::{
    bubble_unet_descriptor, descriptor_for_id, matcher_resnet50_descriptor, resolve_model_path,
    ActualDevice, ManagedSession, ModelDescriptor, SessionDiagnostic, SessionKey, SessionManager,
    TensorContract,
};

use crate::adapters::onnx::ActualDevice as DeviceKind;
use crate::domain::{ConfigV2, EngineError, PageId, PipelineStage, StageReport};
use crate::ports::{BubbleMaskModel, RunContext};
use crate::segment::MaskPredictor;
use crate::split::CropRegion;
use image::{GrayImage, RgbImage};
use std::path::PathBuf;
use std::time::Instant;

/// Adapter bridging existing `MaskPredictor` implementations to the `BubbleMaskModel` port.
pub struct MaskPredictorAdapter<P: MaskPredictor> {
    id: String,
    device: DeviceKind,
    device_warning: Option<String>,
    inner: P,
}

impl<P: MaskPredictor> MaskPredictorAdapter<P> {
    pub fn new(
        id: impl Into<String>,
        device: DeviceKind,
        device_warning: Option<String>,
        inner: P,
    ) -> Self {
        Self {
            id: id.into(),
            device,
            device_warning,
            inner,
        }
    }

    pub fn actual_device(&self) -> DeviceKind {
        self.device
    }
}

impl<P: MaskPredictor> BubbleMaskModel for MaskPredictorAdapter<P> {
    fn id(&self) -> &str {
        &self.id
    }

    fn predict(
        &mut self,
        base: &RgbImage,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<(GrayImage, StageReport), EngineError> {
        ctx.check_cancelled(PipelineStage::Segment)?;
        let start = Instant::now();
        let legacy = config.to_legacy();
        let mask = self
            .inner
            .predict_mask(base, &legacy)
            .map_err(EngineError::from)?;
        let elapsed_ms = start.elapsed().as_millis();

        let mut warning_codes = Vec::new();
        if let Some(ref w) = self.device_warning {
            warning_codes.push("device_fallback".to_string());
            ctx.record_diagnostic(w.clone());
        }

        let report = StageReport {
            page_id: PageId {
                source_root_id: "unknown".to_string(),
                relative_path: PathBuf::new(),
                region: CropRegion::Full,
            },
            stage: PipelineStage::Segment,
            requested_algorithm: config.mask.model_id.clone(),
            actual_algorithm: self.id.clone(),
            device: self.device.as_str().to_string(),
            elapsed_ms,
            warning_codes,
            fallback_reason: self.device_warning.clone(),
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        };

        Ok((mask, report))
    }
}
