use crate::domain::{ids, ConfigV2, EngineError, ErrorCode, PageId, PipelineStage, StageReport};
use crate::layout_worker::Detection;
use crate::ports::RunContext;
use image::{GrayImage, RgbImage};
use std::time::Instant;

use super::RenderEngine;

pub(super) struct SegmentStageOutput {
    pub raw_mask_opt: Option<GrayImage>,
    pub effective_highres: bool,
    pub processed_top: RgbImage,
    pub review_text: Option<GrayImage>,
    pub cached_change_support: Option<GrayImage>,
    pub report: StageReport,
}

enum KoharuSidecarOutcome {
    Ok(Detection),
    Fallback(String),
}

impl<'a> RenderEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_segment_stage(
        &mut self,
        base: &RgbImage,
        processed_top: RgbImage,
        extra_ink: Option<&GrayImage>,
        effective_mask_mode: &str,
        highres: bool,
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
                effective_highres: highres,
                processed_top,
                review_text: None,
                cached_change_support: None,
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
                effective_highres: highres,
                processed_top,
                review_text: None,
                cached_change_support: None,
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
            ids::MASK_HYBRID_TEXT_BUBBLE => self.run_hybrid_segment_stage(
                base,
                processed_top,
                extra_ink,
                highres,
                poor_alignment,
                page_id,
                config,
                ctx,
            ),
            mode_id => {
                let (mask, report) =
                    self.run_single_mask_model(base, &processed_top, mode_id, page_id, config, ctx)?;
                Ok(SegmentStageOutput {
                    raw_mask_opt: Some(mask),
                    effective_highres: highres,
                    processed_top,
                    review_text: None,
                    cached_change_support: None,
                    report,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_segment_stage(
        &mut self,
        base: &RgbImage,
        mut processed_top: RgbImage,
        extra_ink: Option<&GrayImage>,
        highres: bool,
        poor_alignment: bool,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<SegmentStageOutput, EngineError> {
        let base_dim = base.dimensions();
        let seg_start = Instant::now();
        let legacy_cfg = config.to_legacy();
        let mut signals = Vec::new();
        let mut warning_codes = self.hybrid_warnings.clone();
        let mut effective_highres = highres;
        let mut review_text: Option<GrayImage> = None;

        let (base_text, top_text) = if let Some(ctd) = self.ctd_model.as_mut() {
            let dual = ctd
                .predict_dual(base, &processed_top, &legacy_cfg)
                .map_err(|e| EngineError::from(e).with_page_id(page_id.clone()))?;
            signals.push("ctd_dual");
            (Some(dual.base_text), Some(dual.top_text))
        } else {
            (None, None)
        };

        let ctd_prior = match (base_text.as_ref(), top_text.as_ref()) {
            (Some(bt), Some(tt)) => Some(crate::segment::union_gray_masks(bt, tt)),
            (Some(bt), None) => Some(bt.clone()),
            (None, Some(tt)) => Some(tt.clone()),
            (None, None) => None,
        };
        let skip_legacy_hybrid = highres
            && !poor_alignment
            && ctd_prior.is_some()
            && self.layout_fallback_reason.is_none();

        let (mut fused, mut change_support) = if skip_legacy_hybrid {
            (GrayImage::new(0, 0), None)
        } else {
            let bubble_mask = if let Some(model) = self.mask_model.as_mut() {
                let (bm, _bm_report) = model.predict(base, config, ctx).map_err(|mut e| {
                    if e.page_id.is_none() {
                        e.page_id = Some(page_id.clone());
                    }
                    e
                })?;
                if bm.dimensions() != base_dim {
                    return Err(EngineError::new(
                        PipelineStage::Segment,
                        ErrorCode::InvalidShape,
                        format!(
                            "蒙版输出尺寸 {:?} 与底图尺寸 {:?} 不一致",
                            bm.dimensions(),
                            base_dim
                        ),
                    )
                    .with_page_id(page_id.clone()));
                }
                signals.push("unet");
                Some(bm)
            } else {
                None
            };

            if base_text.is_none() && bubble_mask.is_none() {
                return Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::MissingModel,
                    "HybridTextBubble 模式缺少 ctd.onnx 与 bubble_unet.onnx，禁止整页覆盖",
                )
                .with_page_id(page_id.clone()));
            }

            let change_support = crate::registration::text_change_support(base, &processed_top);
            signals.push("diff");
            // Reuse the optional change mask computed during alignment.
            if extra_ink.is_some() {
                signals.push("extra_ink");
            }

            if (base_text.is_none() || bubble_mask.is_none())
                && !warning_codes.iter().any(|w| w == "mask.hybrid_degraded")
            {
                warning_codes.push("mask.hybrid_degraded".to_string());
            }

            let fused = crate::segment::fuse_hybrid_text_bubble_mask(
                base,
                &processed_top,
                base_text.as_ref(),
                top_text.as_ref(),
                bubble_mask.as_ref(),
                &change_support,
                extra_ink,
            );
            (fused, Some(change_support))
        };

        let mut device = "cpu";
        let mut seg_fallback_reason: Option<String> = None;
        let has_base_mask = base_text.is_some() || !skip_legacy_hybrid;

        if highres && !poor_alignment {
            if let Some(reason) = self.layout_fallback_reason.clone() {
                if has_base_mask {
                    effective_highres = false;
                    warning_codes.push("koharu.fallback_hybrid".into());
                    seg_fallback_reason = Some(format!(
                        "Koharu 侧车不可用，已降级为普通综合模式：{reason}"
                    ));
                }
            }
        }

        if effective_highres && !poor_alignment {
            let prior_for_layout = if skip_legacy_hybrid {
                ctd_prior.as_ref().unwrap()
            } else {
                ctd_prior.as_ref().unwrap_or(&fused)
            };
            match self.run_koharu_sidecar(
                base,
                &processed_top,
                prior_for_layout,
                has_base_mask,
                page_id,
                config,
                ctx,
            )? {
                KoharuSidecarOutcome::Ok(layout) => {
                    if layout.cuda {
                        device = "CUDA";
                    }
                    if layout.counts.contains(&0) {
                        warning_codes.push("overlay.no_layout".into());
                    }
                    signals.push("koharu_highres");
                    if config.mask.roma_refine {
                        signals.push("roma_v2");
                    }
                    processed_top = layout.top;
                    fused = layout.mask;
                    review_text = Some(layout.text);
                }
                KoharuSidecarOutcome::Fallback(reason) => {
                    effective_highres = false;
                    warning_codes.push("koharu.fallback_hybrid".into());
                    seg_fallback_reason = Some(reason);
                }
            }

            if !effective_highres && skip_legacy_hybrid {
                let cs = crate::registration::text_change_support(base, &processed_top);
                signals.push("diff");
                if extra_ink.is_some() {
                    signals.push("extra_ink");
                }
                if !warning_codes.iter().any(|w| w == "mask.hybrid_degraded") {
                    warning_codes.push("mask.hybrid_degraded".to_string());
                }
                fused = crate::segment::fuse_hybrid_text_bubble_mask(
                    base,
                    &processed_top,
                    base_text.as_ref(),
                    top_text.as_ref(),
                    None,
                    &cs,
                    extra_ink,
                );
                change_support = Some(cs);
            }
        } else if highres && poor_alignment {
            warning_codes.push("overlay.poor_alignment".into());
            fused.fill(0);
        }

        let report = StageReport {
            page_id: page_id.clone(),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            actual_algorithm: if review_text.is_some() {
                "koharu_highres+hybrid".into()
            } else {
                ids::MASK_HYBRID_TEXT_BUBBLE.to_string()
            },
            device: device.to_string(),
            elapsed_ms: seg_start.elapsed().as_millis(),
            warning_codes,
            fallback_reason: seg_fallback_reason,
            align_metrics: None,
            alignment_metrics: None,
            details: Some(format!("hybrid: {}", signals.join("+"))),
        };

        let cached_change_support = if (skip_legacy_hybrid && effective_highres)
            || (effective_highres && config.mask.roma_refine)
        {
            None
        } else {
            change_support
        };

        Ok(SegmentStageOutput {
            raw_mask_opt: Some(fused),
            effective_highres,
            processed_top,
            review_text,
            cached_change_support,
            report,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_koharu_sidecar(
        &mut self,
        base: &RgbImage,
        processed_top: &RgbImage,
        prior_for_layout: &GrayImage,
        has_base_mask: bool,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<KoharuSidecarOutcome, EngineError> {
        ctx.check_cancelled(PipelineStage::Segment)?;
        let failure = |e: std::io::Error| {
            EngineError::new(
                PipelineStage::Segment,
                ErrorCode::Other,
                format!("Koharu 推理失败，请检查模型和 Python 环境，或选择普通综合模式：{e}"),
            )
            .with_page_id(page_id.clone())
        };
        let want_gpu = config.resource.use_gpu_directml;
        if self.layout.as_ref().is_some_and(|w| w.uses_gpu() != want_gpu) {
            self.layout = None;
        }
        if self.layout.is_none() {
            let worker = match crate::layout_worker::Worker::start_with_models_dir(
                want_gpu,
                self.user_models_dir.as_deref(),
            ) {
                Ok(w) => w,
                Err(e) if has_base_mask => {
                    let reason = e.to_string();
                    eprintln!(
                        "[render] Koharu Python 侧车启动失败，已自动降级为普通综合模式: {reason}"
                    );
                    self.layout_fallback_reason = Some(reason.clone());
                    return Ok(KoharuSidecarOutcome::Fallback(format!(
                        "Koharu 侧车不可用，已降级为普通综合模式：{reason}"
                    )));
                }
                Err(e) => return Err(failure(e)),
            };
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
            Ok(layout) => Ok(KoharuSidecarOutcome::Ok(layout)),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted || ctx.is_cancelled() => {
                Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::Cancelled,
                    "任务已取消",
                )
                .with_page_id(page_id.clone()))
            }
            Err(e) if has_base_mask => {
                let reason = e.to_string();
                eprintln!(
                    "[render] Koharu 推理运行时失败，已自动降级为普通综合模式: {reason}"
                );
                Ok(KoharuSidecarOutcome::Fallback(format!(
                    "Koharu 运行时失败，已降级为普通综合模式：{reason}"
                )))
            }
            Err(e) => Err(failure(e)),
        }
    }

    fn run_single_mask_model(
        &mut self,
        base: &RgbImage,
        processed_top: &RgbImage,
        mode_id: &str,
        page_id: &PageId,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<(GrayImage, StageReport), EngineError> {
        let base_dim = base.dimensions();
        let model = self.mask_model.as_mut().ok_or_else(|| {
            EngineError::new(
                PipelineStage::Segment,
                ErrorCode::MissingModel,
                format!(
                    "自动蒙版模式 `{mode_id}` 缺少可用的 BubbleMaskModel，禁止整页覆盖；如需空白蒙版工程请显式选择 mask.blank_project"
                ),
            )
            .with_page_id(page_id.clone())
        })?;
        let (mask, mut seg_report) = model.predict(base, config, ctx).map_err(|mut e| {
            if e.page_id.is_none() {
                e.page_id = Some(page_id.clone());
            }
            e
        })?;
        if mask.dimensions() != base_dim {
            return Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::InvalidShape,
                format!(
                    "蒙版输出尺寸 {:?} 与底图尺寸 {:?} 不一致",
                    mask.dimensions(),
                    base_dim
                ),
            )
            .with_page_id(page_id.clone()));
        }
        let mask = if mode_id == ids::MASK_COMIC_TEXT_DETECTOR {
            let (translated, second) = model.predict(processed_top, config, ctx)?;
            if translated.dimensions() != base_dim {
                return Err(EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::InvalidShape,
                    "汉化文字蒙版尺寸错误",
                ));
            }
            seg_report.elapsed_ms += second.elapsed_ms;
            seg_report.actual_algorithm.push_str("+dual");
            crate::segment::union_gray_masks(&mask, &translated)
        } else {
            mask
        };
        seg_report.page_id = page_id.clone();
        Ok((mask, seg_report))
    }
}
