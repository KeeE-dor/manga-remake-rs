use crate::domain::{ids, ConfigV2, EngineError, ErrorCode, PageId, PipelineStage, StageReport};
use crate::layout_worker::Detection;
use crate::ports::RunContext;
use image::{GrayImage, Luma, RgbImage};
use std::time::Instant;

use super::RenderEngine;

const CTD_FALLBACK_DILATE_RADIUS: u32 = 5;

fn dilate_gray_mask(src: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = src.dimensions();
    if w == 0 || h == 0 || radius == 0 {
        return GrayImage::from_fn(w, h, |x, y| {
            Luma([if src.get_pixel(x, y)[0] >= 128 { 255 } else { 0 }])
        });
    }
    let r = radius as usize;
    let wu = w as usize;
    let hu = h as usize;
    let raw = src.as_raw();
    let mut horiz = vec![0u8; wu * hu];
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(wu - 1);
            let mut m = 0u8;
            for &v in &raw[row + x0..=row + x1] {
                if v > m {
                    m = v;
                    if m >= 128 {
                        break;
                    }
                }
            }
            horiz[row + x] = if m >= 128 { 255 } else { 0 };
        }
    }
    let mut out = GrayImage::new(w, h);
    let out_raw = out.as_mut();
    for y in 0..hu {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(hu - 1);
        let row = y * wu;
        for x in 0..wu {
            let mut hit = 0u8;
            for yy in y0..=y1 {
                if horiz[yy * wu + x] >= 128 {
                    hit = 255;
                    break;
                }
            }
            out_raw[row + x] = hit;
        }
    }
    out
}

fn ctd_direct_output(
    ctd_prior: GrayImage,
    processed_top: RgbImage,
    page_id: &PageId,
    elapsed_ms: u128,
) -> SegmentStageOutput {
    let mask = dilate_gray_mask(&ctd_prior, CTD_FALLBACK_DILATE_RADIUS);
    let report = StageReport {
        page_id: page_id.clone(),
        stage: PipelineStage::Segment,
        requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
        actual_algorithm: "ctd_dual".into(),
        device: "ctd".into(),
        elapsed_ms,
        warning_codes: Vec::new(),
        fallback_reason: None,
        align_metrics: None,
        alignment_metrics: None,
        details: Some("ctd_dual".into()),
    };
    SegmentStageOutput {
        raw_mask_opt: Some(mask),
        processed_top,
        review_text: Some(ctd_prior),
        report,
    }
}

pub(super) fn is_permanent_layout_error(err: &EngineError) -> bool {
    if err.code == ErrorCode::MissingModel {
        return true;
    }
    let msg = &err.message;
    let lower = msg.to_ascii_lowercase();
    msg.contains("缺少 models/")
        || msg.contains("缺少 scripts/")
        || msg.contains("环境预检")
        || msg.contains("环境体检")
        || msg.contains("依赖预检")
        || msg.contains("文件大小不符")
        || msg.contains("SHA-256 校验失败")
        || msg.contains("缺失或不存在")
        || msg.contains("启动 Python 推理进程失败")
        || msg.contains("未找到可用的 Python 解释器")
        || msg.contains("未找到通过依赖预检的 Python 解释器")
        || (msg.contains("MANGA_LAYOUT_PYTHON") && msg.contains("不存在"))
        || lower.contains("missing koharu")
        || lower.contains("missing script")
        || lower.contains("missing python")
        || lower.contains("missing_deps")
        || lower.contains("no module named")
        || lower.contains("modulenotfounderror")
        || (lower.contains("missing")
            && (lower.contains(".safetensors")
                || lower.contains(".pt")
                || lower.contains(".py")
                || lower.contains("model")))
}

fn ctd_fallback_output(
    ctd_prior: GrayImage,
    processed_top: RgbImage,
    page_id: &PageId,
    elapsed_ms: u128,
    reason: String,
) -> SegmentStageOutput {
    let fallback_mask = dilate_gray_mask(&ctd_prior, CTD_FALLBACK_DILATE_RADIUS);
    let report = StageReport {
        page_id: page_id.clone(),
        stage: PipelineStage::Segment,
        requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
        actual_algorithm: "ctd_fallback".into(),
        device: "ctd".into(),
        elapsed_ms,
        warning_codes: vec!["segment.koharu_fallback_ctd".into()],
        fallback_reason: Some(reason),
        align_metrics: None,
        alignment_metrics: None,
        details: Some("fallback: ctd_dual".into()),
    };
    SegmentStageOutput {
        raw_mask_opt: Some(fallback_mask),
        processed_top,
        review_text: Some(ctd_prior),
        report,
    }
}

fn koharu_device_label(cuda: bool) -> &'static str {
    if cuda {
        if cfg!(target_os = "macos") {
            "MPS"
        } else {
            "CUDA"
        }
    } else {
        "cpu"
    }
}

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

        self.run_layout_with_prior(
            base,
            processed_top,
            ctd_prior,
            page_id,
            config,
            ctx,
            seg_start.elapsed().as_millis(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layout_with_prior(
        &mut self,
        base: &RgbImage,
        processed_top: RgbImage,
        ctd_prior: GrayImage,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
        elapsed_ms: u128,
    ) -> Result<SegmentStageOutput, EngineError> {
        if !config.mask.koharu_layout {
            return Ok(ctd_direct_output(
                ctd_prior,
                processed_top,
                page_id,
                elapsed_ms,
            ));
        }

        if let Some(reason) = self.layout_fallback_reason.clone() {
            return Ok(ctd_fallback_output(
                ctd_prior,
                processed_top,
                page_id,
                elapsed_ms,
                reason,
            ));
        }

        let sidecar_res = self.run_koharu_sidecar(
            base,
            &processed_top,
            &ctd_prior,
            page_id,
            config,
            ctx,
        );
        self.finalize_koharu_result(
            sidecar_res,
            ctd_prior,
            processed_top,
            page_id,
            config,
            elapsed_ms,
        )
    }

    pub(super) fn finalize_koharu_result(
        &mut self,
        sidecar_res: Result<Detection, EngineError>,
        ctd_prior: GrayImage,
        processed_top: RgbImage,
        page_id: &PageId,
        config: &ConfigV2,
        elapsed_ms: u128,
    ) -> Result<SegmentStageOutput, EngineError> {
        let layout = match sidecar_res {
            Ok(layout) => layout,
            Err(err) if err.code == ErrorCode::Cancelled => return Err(err),
            Err(err) => {
                let permanent = is_permanent_layout_error(&err);
                let reason = err.message;
                if permanent {
                    eprintln!(
                        "[segment] Koharu sidecar permanently unavailable, falling back to local CTD mask: {reason}"
                    );
                    self.layout_fallback_reason = Some(reason.clone());
                } else {
                    eprintln!(
                        "[segment] Koharu per-page inference failed, falling back to local CTD mask for this page only: {reason}"
                    );
                }
                return Ok(ctd_fallback_output(
                    ctd_prior,
                    processed_top,
                    page_id,
                    elapsed_ms,
                    reason,
                ));
            }
        };

        let device = koharu_device_label(layout.cuda);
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
            elapsed_ms,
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
        let want_gpu = config.resource.use_gpu_directml;
        if self.layout.as_ref().is_some_and(|w| w.uses_gpu() != want_gpu) {
            self.layout = None;
        }
        if self.layout.is_none() {
            let worker = crate::layout_worker::Worker::start_with_models_dir(
                want_gpu,
                self.user_models_dir.as_deref(),
            )
            .map_err(|e| {
                let msg = e.to_string();
                let code = if msg.contains("缺少 models/") || msg.contains("缺少 scripts/") {
                    ErrorCode::MissingModel
                } else {
                    ErrorCode::ExternalToolFailed
                };
                EngineError::new(
                    PipelineStage::Segment,
                    code,
                    format!("Koharu 环境预检/启动失败：{msg}"),
                )
                .with_page_id(page_id.clone())
            })?;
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
            Err(e) => Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::ExternalToolFailed,
                format!("Koharu 单页推理失败：{e}"),
            )
            .with_page_id(page_id.clone())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::CropRegion;
    use std::path::PathBuf;

    fn sample_page_id() -> PageId {
        PageId {
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("001.png"),
            region: CropRegion::Full,
        }
    }

    #[test]
    fn koharu_unavailable_falls_back_to_ctd_and_caches_reason() {
        let mut engine = RenderEngine::with_direct_resize();
        let cfg = ConfigV2::default();
        let page_id = sample_page_id();

        let mut prior = GrayImage::new(24, 24);
        prior.put_pixel(12, 12, Luma([200]));
        let top = RgbImage::from_pixel(24, 24, image::Rgb([10, 20, 30]));

        let err = EngineError::new(
            PipelineStage::Segment,
            ErrorCode::Other,
            "missing koharu.safetensors",
        );
        let out = engine
            .finalize_koharu_result(Err(err), prior, top, &page_id, &cfg, 42)
            .expect("should gracefully fall back to CTD");

        assert_eq!(out.report.actual_algorithm, "ctd_fallback");
        assert_eq!(out.report.device, "ctd");
        assert_eq!(out.report.warning_codes, vec!["segment.koharu_fallback_ctd"]);
        assert_eq!(
            out.report.fallback_reason.as_deref(),
            Some("missing koharu.safetensors")
        );
        assert_eq!(
            engine.layout_fallback_reason.as_deref(),
            Some("missing koharu.safetensors")
        );
        let mask = out.raw_mask_opt.expect("fallback mask must be present");
        assert_eq!(mask.get_pixel(12, 12)[0], 255);
        assert_eq!(mask.get_pixel(12 + CTD_FALLBACK_DILATE_RADIUS, 12)[0], 255);
        assert_eq!(mask.get_pixel(0, 0)[0], 0);
        assert!(out.review_text.is_some());
    }

    #[test]
    fn koharu_cancelled_error_is_propagated_without_caching() {
        let mut engine = RenderEngine::with_direct_resize();
        let cfg = ConfigV2::default();
        let page_id = sample_page_id();
        let prior = GrayImage::new(8, 8);
        let top = RgbImage::new(8, 8);

        let err = EngineError::new(PipelineStage::Segment, ErrorCode::Cancelled, "cancelled");
        let res = engine.finalize_koharu_result(Err(err), prior, top, &page_id, &cfg, 1);
        assert!(matches!(res, Err(e) if e.code == ErrorCode::Cancelled));
        assert!(engine.layout_fallback_reason.is_none());
    }
}
