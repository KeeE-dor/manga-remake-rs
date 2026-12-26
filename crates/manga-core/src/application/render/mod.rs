use crate::align::align_image;
use crate::config::AlignMode;
use crate::domain::{
    ids, warning_requires_review, BatchSummary, ConfigV2, EngineError, ErrorCode, JobPlan, PageId,
    PageLayers, PageOutcome, PageOutcomeStatus, PagePlan, PipelineStage, StageReport,
    WARN_MASK_EMPTY,
};
use crate::poisson::poisson_blend;
use crate::ports::{AlignedPage, Aligner, BubbleMaskModel, Exporter, OutputPlan, RunContext};
use crate::split::load_page_rgb;
use image::{GrayImage, Luma, RgbImage};
use std::time::Instant;

mod align_stage;
mod enhance_stage;
mod mask_post;
mod segment_stage;

pub fn decode_pair(plan: &PagePlan, ctx: &RunContext) -> Result<(RgbImage, RgbImage), EngineError> {
    ctx.check_cancelled(PipelineStage::Scan)?;
    let raw_ref = plan.raw.to_page_ref();
    let page_id = plan.raw.page_id();
    let base = load_page_rgb(&raw_ref).map_err(|e| {
        EngineError::new(
            PipelineStage::Scan,
            ErrorCode::Io,
            format!("读取底图失败: {e}"),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    let matched_record = plan.matched.as_ref().ok_or_else(|| {
        EngineError::new(
            PipelineStage::Match,
            ErrorCode::InvalidConfig,
            "页面缺少已匹配的上层图",
        )
        .with_page_id(page_id.clone())
    })?;
    let matched_ref = matched_record.to_page_ref();
    let top = load_page_rgb(&matched_ref).map_err(|e| {
        EngineError::new(
            PipelineStage::Scan,
            ErrorCode::Io,
            format!("读取上层图失败: {e}"),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    Ok((base, top))
}

/// Default deterministic aligner that centers and resizes the candidate page to base dimensions.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectResizeAligner;

impl Aligner for DirectResizeAligner {
    fn id(&self) -> &str {
        ids::ALIGN_DIRECT_RESIZE
    }

    fn align(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<AlignedPage, EngineError> {
        ctx.check_cancelled(PipelineStage::Align)?;
        let start = Instant::now();
        let report = align_image(base, top, None, AlignMode::DirectResize).map_err(|e| {
            EngineError::new(
                PipelineStage::Align,
                ErrorCode::AlignmentFailed,
                format!("直接缩放对齐失败: {e}"),
            )
            .with_source(e.to_string())
        })?;
        let mut warning_codes = Vec::new();
        if let Some(w) = report.warning {
            warning_codes.push(w);
        }
        Ok(AlignedPage {
            image: report.aligned_image,
            report: StageReport {
                page_id: PageId {
                    source_root_id: String::new(),
                    relative_path: Default::default(),
                    region: crate::split::CropRegion::Full,
                },
                stage: PipelineStage::Align,
                requested_algorithm: ids::ALIGN_DIRECT_RESIZE.to_string(),
                actual_algorithm: ids::ALIGN_DIRECT_RESIZE.to_string(),
                device: "cpu".to_string(),
                elapsed_ms: start.elapsed().as_millis(),
                warning_codes,
                fallback_reason: None,
                align_metrics: None,
                alignment_metrics: None,
                details: None,
            },
        })
    }
}

/// Exact integer SoftAlpha compositing per Section 3.2:
/// `round((base * (255 - mask) + top * mask) / 255)` computed independently per channel.
/// For base=0, top=255, mask=128, output is exactly 128.
pub fn blend_soft_alpha_exact(base: &RgbImage, top: &RgbImage, mask: &GrayImage) -> RgbImage {
    crate::blend::blend_soft_alpha_opt(base, top, Some(mask))
}

pub(super) fn alpha_vec_to_gray(alpha: &[f32], w: u32, h: u32) -> GrayImage {
    let mut mask_img = GrayImage::new(w, h);
    for (i, &a) in alpha.iter().enumerate() {
        let x = (i as u32) % w;
        let y = (i as u32) / w;
        if y < h {
            mask_img.put_pixel(x, y, Luma([(a * 255.0).round().clamp(0.0, 255.0) as u8]));
        }
    }
    mask_img
}

pub(super) fn append_detail(target: &mut Option<String>, item: &str) {
    match target.as_mut() {
        Some(d) if !d.is_empty() => {
            d.push_str("; ");
            d.push_str(item);
        }
        _ => *target = Some(item.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_stage(
    base: &RgbImage,
    processed_top: &RgbImage,
    final_mask: Option<&GrayImage>,
    effective_mask_mode: &str,
    effective_highres: bool,
    page_id: &PageId,
    config: &ConfigV2,
    ctx: &RunContext,
) -> Result<(RgbImage, StageReport), EngineError> {
    ctx.check_cancelled(PipelineStage::Blend)?;
    let blend_start = Instant::now();
    let mut blend_warnings = Vec::new();
    let (flattened, blend_alg) = match effective_mask_mode {
        ids::MASK_BLANK_PROJECT => (base.clone(), ids::MASK_BLANK_PROJECT.to_string()),
        ids::MASK_FULL_TOP => (processed_top.clone(), ids::MASK_FULL_TOP.to_string()),
        _ => match final_mask {
            Some(mask_img) => {
                if mask_img.as_raw().iter().all(|v| *v == 0) {
                    blend_warnings.push(WARN_MASK_EMPTY.to_string());
                    blend_warnings.push("自动蒙版为空，保留底图，请人工复核".to_string());
                }
                if !effective_highres && config.output.blend_id == ids::BLEND_POISSON {
                    blend_warnings.push("poisson_non_reconstructible_by_alpha".to_string());
                    (
                        poisson_blend(base, processed_top, mask_img, 120),
                        ids::BLEND_POISSON.to_string(),
                    )
                } else {
                    (
                        blend_soft_alpha_exact(base, processed_top, mask_img),
                        ids::BLEND_SOFT_ALPHA.to_string(),
                    )
                }
            }
            None => (processed_top.clone(), ids::MASK_FULL_TOP.to_string()),
        },
    };
    let report = StageReport {
        page_id: page_id.clone(),
        stage: PipelineStage::Blend,
        requested_algorithm: config.output.blend_id.clone(),
        actual_algorithm: blend_alg,
        device: "cpu".to_string(),
        elapsed_ms: blend_start.elapsed().as_millis(),
        warning_codes: blend_warnings,
        fallback_reason: None,
        align_metrics: None,
        alignment_metrics: None,
        details: None,
    };
    Ok((flattened, report))
}

/// Single authoritative rendering engine shared by preview, single-page, and batch pipelines.
/// Depends only on `ports`, `domain`, and deterministic algorithms; never constructs ORT sessions
/// or hardcodes output formats.
pub struct RenderEngine<'a> {
    pub(crate) upscale: Option<ort::session::Session>,
    layout: Option<crate::layout_worker::Worker>,
    layout_fallback_reason: Option<String>,
    user_models_dir: Option<std::path::PathBuf>,
    ctd_model: Option<crate::segment::ComicTextDetectorOnnx>,
    hybrid_warnings: Vec<String>,
    aligner: Box<dyn Aligner + 'a>,
    mask_model: Option<Box<dyn BubbleMaskModel + 'a>>,
}

impl<'a> RenderEngine<'a> {
    pub fn new(
        aligner: Box<dyn Aligner + 'a>,
        mask_model: Option<Box<dyn BubbleMaskModel + 'a>>,
    ) -> Self {
        Self {
            aligner,
            mask_model,
            upscale: None,
            layout: None,
            layout_fallback_reason: None,
            user_models_dir: None,
            ctd_model: None,
            hybrid_warnings: Vec::new(),
        }
    }

    pub fn with_user_models_dir(mut self, dir: Option<std::path::PathBuf>) -> Self {
        self.user_models_dir = dir;
        self
    }

    pub fn with_ctd_model(mut self, ctd_model: Option<crate::segment::ComicTextDetectorOnnx>) -> Self {
        self.ctd_model = ctd_model;
        self
    }

    pub fn with_hybrid_warnings(mut self, warnings: Vec<String>) -> Self {
        self.hybrid_warnings = warnings;
        self
    }

    pub fn with_direct_resize(mask_model: Option<Box<dyn BubbleMaskModel + 'a>>) -> Self {
        Self::new(Box::new(DirectResizeAligner), mask_model)
    }

    /// Loads base and candidate images referenced by `plan` and delegates to `render_page`.
    pub fn render_page_from_plan(
        &mut self,
        plan: &PagePlan,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<PageLayers, EngineError> {
        let (base, top) = decode_pair(plan, ctx)?;
        self.render_page(&base, &top, plan, config, ctx)
    }

    /// Renders a single page into validated `PageLayers` (unblended `top`, optional `mask`, `flattened`).
    pub fn render_page(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        plan: &PagePlan,
        config: &ConfigV2,
        ctx: &RunContext,
    ) -> Result<PageLayers, EngineError> {
        let page_id = plan.raw.page_id();
        let mut reports: Vec<StageReport> = Vec::new();
        let highres = !plan.no_mask
            && config.mask.koharu_layout
            && config.mask.model_id == ids::MASK_HYBRID_TEXT_BUBBLE;
        let effective_mask_mode = if plan.no_mask {
            ids::MASK_BLANK_PROJECT
        } else {
            config.mask.model_id.as_str()
        };

        // a) Alignment and local refinement stage
        let aligned = align_stage::align_and_refine_stage(
            self.aligner.as_mut(),
            base,
            top,
            &page_id,
            plan.no_mask,
            config,
            ctx,
        )?;
        reports.push(aligned.report);

        // b) Mask inference stage
        let segmented = self.run_segment_stage(
            base,
            aligned.processed_top,
            aligned.extra_ink.as_ref(),
            effective_mask_mode,
            highres,
            aligned.poor_alignment,
            &page_id,
            config,
            ctx,
        )?;
        reports.push(segmented.report);

        // c) Top-layer enhancement stage (base remains strictly read-only)
        let enhanced = enhance_stage::enhance_top_stage(
            &mut self.upscale,
            base,
            segmented.processed_top,
            segmented.raw_mask_opt.as_ref(),
            segmented.effective_highres,
            &page_id,
            config,
            ctx,
        )?;
        reports.push(enhanced.report);

        // d) Mask post-processing and quality audit stage
        let final_mask = mask_post::postprocess_mask_stage(
            base,
            &enhanced.processed_top,
            segmented.raw_mask_opt,
            aligned.extra_ink,
            segmented.cached_change_support,
            segmented.review_text.as_ref(),
            effective_mask_mode,
            segmented.effective_highres,
            aligned.poor_alignment,
            config,
            &mut reports,
        );

        // e) Blending stage -> flattened (processed_top remains untouched in PageLayers.top)
        let (flattened, blend_report) = blend_stage(
            base,
            &enhanced.processed_top,
            final_mask.as_ref(),
            effective_mask_mode,
            segmented.effective_highres,
            &page_id,
            config,
            ctx,
        )?;
        reports.push(blend_report);

        // f) Assemble and validate PageLayers
        let layers = PageLayers {
            review_text: segmented.review_text,
            base: base.clone(),
            top: enhanced.processed_top,
            mask: final_mask,
            flattened,
            reports,
        };
        layers.validate_geometry().map_err(|mut e| {
            e.page_id = Some(page_id);
            e
        })?;
        Ok(layers)
    }

    /// Runs a batch `JobPlan` using an injected `Exporter`, checking cancellation between pages
    /// and returning balanced `PageOutcome` entries and `BatchSummary`.
    pub fn run_batch_with_exporter<F>(
        &mut self,
        job: &JobPlan,
        exporter: &dyn Exporter,
        ctx: &RunContext,
        mut on_progress: F,
    ) -> Result<(Vec<PageOutcome>, BatchSummary), EngineError>
    where
        F: FnMut(usize, usize, &PageId, u128),
    {
        let total = job.pages.len();
        let mut outcomes = Vec::with_capacity(total);
        let format_ext = match job.config_snapshot.output.output_format {
            crate::config::OutputFormat::Png => "png",
            crate::config::OutputFormat::Jpg => "jpg",
            crate::config::OutputFormat::Webp => "webp",
        }
        .to_string();

        for (idx, page_plan) in job.pages.iter().enumerate() {
            let page_id = page_plan.raw.page_id();
            if ctx.is_cancelled() {
                outcomes.push(PageOutcome {
                    page_id: page_id.clone(),
                    status: PageOutcomeStatus::Cancelled,
                    output_paths: Vec::new(),
                    error_code: Some(ErrorCode::Cancelled),
                    message: Some("任务已取消".to_string()),
                    retryable: true,
                    elapsed_ms: 0,
                });
                on_progress(idx + 1, total, &page_id, 0);
                continue;
            }

            let page_start = Instant::now();
            match self.render_page_from_plan(page_plan, &job.config_snapshot, ctx) {
                Ok(layers) => {
                    let target = OutputPlan {
                        page_id: page_id.clone(),
                        output_root: job.output_root.clone(),
                        relative_path: page_plan.raw.relative_path.clone(),
                        format_ext: format_ext.clone(),
                        jpeg_quality: job.config_snapshot.output.jpeg_quality,
                        conflict_policy: job.conflict_policy,
                    };
                    match exporter.export(&layers, &target, ctx) {
                        Ok(manifest) => {
                            let elapsed_ms = page_start.elapsed().as_millis();
                            let has_warnings = !manifest.warnings.is_empty()
                                || layers.reports.iter().any(|r| {
                                    r.fallback_reason.is_some()
                                        || r.warning_codes
                                            .iter()
                                            .any(|code| warning_requires_review(code))
                                });

                            outcomes.push(PageOutcome {
                                page_id: page_id.clone(),
                                status: if has_warnings {
                                    PageOutcomeStatus::NeedsReview
                                } else {
                                    PageOutcomeStatus::Succeeded
                                },
                                output_paths: manifest.written_files,
                                error_code: None,
                                message: if manifest.warnings.is_empty() {
                                    None
                                } else {
                                    Some(manifest.warnings.join("; "))
                                },
                                retryable: false,
                                elapsed_ms,
                            });
                            on_progress(idx + 1, total, &page_id, elapsed_ms);
                        }
                        Err(e) => {
                            let elapsed_ms = page_start.elapsed().as_millis();
                            outcomes.push(PageOutcome {
                                page_id: page_id.clone(),
                                status: PageOutcomeStatus::Failed,
                                output_paths: Vec::new(),
                                error_code: Some(e.code),
                                message: Some(e.message),
                                retryable: true,
                                elapsed_ms,
                            });
                            on_progress(idx + 1, total, &page_id, elapsed_ms);
                        }
                    }
                }
                Err(e) => {
                    let elapsed_ms = page_start.elapsed().as_millis();
                    let status = if e.code == ErrorCode::Cancelled {
                        PageOutcomeStatus::Cancelled
                    } else {
                        PageOutcomeStatus::Failed
                    };
                    outcomes.push(PageOutcome {
                        page_id: page_id.clone(),
                        status,
                        output_paths: Vec::new(),
                        error_code: Some(e.code),
                        message: Some(e.message),
                        retryable: true,
                        elapsed_ms,
                    });
                    on_progress(idx + 1, total, &page_id, elapsed_ms);
                }
            }
        }

        let summary = BatchSummary::from_outcomes(&outcomes);
        summary.validate()?;
        Ok((outcomes, summary))
    }
}


#[cfg(test)]
mod tests;
