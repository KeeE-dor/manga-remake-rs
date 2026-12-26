use crate::domain::{ids, ConfigV2, EngineError, ErrorCode, PageId, PipelineStage, StageReport};
use crate::layout_worker::Detection;
use crate::ports::RunContext;
use image::{GrayImage, RgbImage};
use std::time::Instant;

use super::RenderEngine;

pub(super) struct SegmentStageOutput {
    pub raw_mask_opt: Option<GrayImage>,
    pub processed_top: RgbImage,
    pub review_text: Option<GrayImage>,
    pub report: StageReport,
}

impl<'a> RenderEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_segment_stage(
        &mut self,
        base: &RgbImage,
        processed_top: RgbImage,
        effective_mask_mode: &str,
        poor_alignment: bool,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<SegmentStageOutput, EngineError> {
        ctx.check_cancelled(PipelineStage::Segment)?;
        let base_dim = base.dimensions();

        match effective_mask_mode {
            ids::MASK_BLANK_PROJECT => Ok(SegmentStageOutput {
                raw_mask_opt: Some(GrayImage::new(base_dim.0, base_dim.1)),
                processed_top,
                review_text: None,
                report: StageReport {
                    page_id: page_id.clone(),
                    stage: PipelineStage::Segment,
                    requested_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
                    actual_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 0,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: None,
                    details: None,
                },
            }),
            ids::MASK_FULL_TOP => Ok(SegmentStageOutput {
                raw_mask_opt: None,
                processed_top,
                review_text: None,
                report: StageReport {
                    page_id: page_id.clone(),
                    stage: PipelineStage::Segment,
                    requested_algorithm: ids::MASK_FULL_TOP.to_string(),
                    actual_algorithm: ids::MASK_FULL_TOP.to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 0,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: None,
                    details: None,
                },
            }),
            _ => self.run_hybrid_segment_stage(
                base,
                processed_top,
                poor_alignment,
                page_id,
                config,
                ctx,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_segment_stage(
        &mut self,
        base: &RgbImage,
        processed_top: RgbImage,
        poor_alignment: bool,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<SegmentStageOutput, EngineError> {
        let base_dim = base.dimensions();
        let seg_start = Instant::now();

        if poor_alignment {
            return Ok(SegmentStageOutput {
                raw_mask_opt: Some(GrayImage::new(base_dim.0, base_dim.1)),
                processed_top,
                review_text: None,
                report: StageReport {
                    page_id: page_id.clone(),
                    stage: PipelineStage::Segment,
                    requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
                    actual_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: seg_start.elapsed().as_millis(),
                    warning_codes: vec!["overlay.poor_alignment".into()],
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: None,
                    details: Some("poor_alignment".into()),
                },
            });
        }

        let Some(ctd) = self.ctd_model.as_mut() else {
            return Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::MissingModel,
                "自动蒙版模式缺少 ctd.onnx，禁止整页覆盖；如需空白蒙版工程请显式选择 mask.blank_project",
            )
            .with_page_id(page_id.clone()));
        };

        let legacy_cfg = config.to_legacy();
        let dual = ctd
            .predict_dual(base, &processed_top, &legacy_cfg)
            .map_err(|e| EngineError::from(e).with_page_id(page_id.clone()))?;
        let ctd_prior = crate::segment::union_gray_masks(&dual.base_text, &dual.top_text);

        let layout = self.run_koharu_sidecar(
            base,
            &processed_top,
            &ctd_prior,
            page_id,
            config,
            ctx,
        )?;

        let device = if layout.cuda { "CUDA" } else { "cpu" };
        let mut warning_codes = Vec::new();
        if layout.counts.contains(&0) {
            warning_codes.push("overlay.no_layout".into());
        }
        let mut signals = vec!["ctd_dual", "koharu_highres"];
        if config.mask.roma_refine {
            signals.push("roma_v2");
        }

        let report = StageReport {
            page_id: page_id.clone(),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            actual_algorithm: "koharu_highres+hybrid".into(),
            device: device.to_string(),
            elapsed_ms: seg_start.elapsed().as_millis(),
            warning_codes,
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: Some(format!("hybrid: {}", signals.join("+"))),
        };

        Ok(SegmentStageOutput {
            raw_mask_opt: Some(layout.mask),
            processed_top: layout.top,
            review_text: Some(layout.text),
            report,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_koharu_sidecar(
        &mut self,
        base: &RgbImage,
        processed_top: &RgbImage,
        prior_for_layout: &GrayImage,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<Detection, EngineError> {
        ctx.check_cancelled(PipelineStage::Segment)?;
        let failure = |e: std::io::Error| {
            EngineError::new(
                PipelineStage::Segment,
                ErrorCode::Other,
                format!("Koharu 推理失败，请检查模型和 Python 环境：{e}"),
            )
            .with_page_id(page_id.clone())
        };
        let want_gpu = config.resource.use_gpu_directml;
        if self.layout.as_ref().is_some_and(|w| w.uses_gpu() != want_gpu) {
            self.layout = None;
        }
        if self.layout.is_none() {
            let worker = crate::layout_worker::Worker::start_with_models_dir(
                want_gpu,
                self.user_models_dir.as_deref(),
            )
            .map_err(failure)?;
            self.layout = Some(worker);
        }
        let result = self.layout.as_mut().unwrap().run_with_cancel(
            base,
            processed_top,
            prior_for_layout,
            config.mask.roma_refine,
            Some(ctx.cancel_flag()),
        );
        if result.is_err() {
            self.layout = None;
        }
        match result {
            Ok(layout) => Ok(layout),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted || ctx.is_cancelled() => {
                Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::Cancelled,
                    "任务已取消",
                )
                .with_page_id(page_id.clone()))
            }
            Err(e) => Err(failure(e)),
        }
    }
}
