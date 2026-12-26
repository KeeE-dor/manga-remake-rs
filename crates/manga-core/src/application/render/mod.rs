use crate::align::align_image;
use crate::color::{align_image_color, is_gray_map};
use crate::config::AlignMode;
use crate::domain::{
    ids, warning_requires_review, AlignmentMetrics, AlignmentQualityGrade, BatchSummary,
    ConfigV2, EngineError, ErrorCode, JobPlan, PageId, PageLayers, PageOutcome, PageOutcomeStatus,
    PagePlan, PipelineStage, StageReport, WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW,
    WARN_MASK_EMPTY,

};
use crate::filters::{apply_levels, contract_and_feather_mask, surface_blur, usm_sharpen};
use crate::poisson::poisson_blend;
use crate::ports::{AlignedPage, Aligner, BubbleMaskModel, Exporter, OutputPlan, RunContext};
use crate::segment::extract_non_white_text_alpha;
use crate::split::load_page_rgb;
use image::{GrayImage, Luma, Rgb, RgbImage};
use std::time::Instant;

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
    let (w, h) = base.dimensions();
    let mut out = base.clone();
    for y in 0..h {
        for x in 0..w {
            if x >= top.width() || y >= top.height() || x >= mask.width() || y >= mask.height() {
                continue;
            }
            let m = u16::from(mask.get_pixel(x, y)[0]);
            if m == 0 {
                continue;
            }
            let b = base.get_pixel(x, y);
            let t = top.get_pixel(x, y);
            if m == 255 {
                out.put_pixel(x, y, *t);
                continue;
            }
            let inv = 255 - m;
            let mix = |bv: u8, tv: u8| -> u8 {
                ((u16::from(bv) * inv + u16::from(tv) * m + 127) / 255) as u8
            };
            out.put_pixel(
                x,
                y,
                Rgb([mix(b[0], t[0]), mix(b[1], t[1]), mix(b[2], t[2])]),
            );
        }
    }
    out
}

fn alpha_vec_to_gray(alpha: &[f32], w: u32, h: u32) -> GrayImage {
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

fn to_uniform_gray_rgb(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels() {
        let g = ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3) as u8;
        out.put_pixel(x, y, Rgb([g, g, g]));
    }
    out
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
        {
        self.hybrid_warnings = warnings;
        self
        }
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
        let base_dim = base.dimensions();
        let mut reports: Vec<StageReport> = Vec::new();

        // a) Alignment stage
        ctx.check_cancelled(PipelineStage::Align)?;
        let mut aligned = self.aligner.align(base, top, ctx).map_err(|mut e| {
            if e.page_id.is_none() {
                e.page_id = Some(page_id.clone());
            }
            e
        })?;
        if aligned.image.dimensions() != base_dim {
            return Err(EngineError::new(
                PipelineStage::Align,
                ErrorCode::InvalidShape,
                format!(
                    "对齐输出尺寸 {:?} 与底图尺寸 {:?} 不一致",
                    aligned.image.dimensions(),
                    base_dim
                ),
            )
            .with_page_id(page_id.clone()));
        }
        aligned.report.page_id = page_id.clone();
        let mut processed_top = aligned.image;
        let mut extra_ink = None;
        let mut cached_change_support: Option<GrayImage> = None;
        let mut review_text=None;
        let highres=!plan.no_mask && config.mask.koharu_layout && config.mask.model_id==ids::MASK_HYBRID_TEXT_BUBBLE;
        let mut effective_highres = highres;
        let mut poor_alignment = false;
        let prev_metrics = aligned.report.alignment_metrics.clone();
        if !plan.no_mask && matches!(config.mask.model_id.as_str(),ids::MASK_BUBBLE_UNET|ids::MASK_COMIC_TEXT_DETECTOR|ids::MASK_HYBRID_TEXT_BUBBLE) {
            let mae=|im:&RgbImage| base.pixels().zip(im.pixels()).step_by(13).map(|(a,b)|a[1].abs_diff(b[1]) as u64).sum::<u64>() as f64/(base.len()/3).div_ceil(13).max(1) as f64;
            let mae_initial = mae(&processed_top) as f32;
            let mut patch_res: Option<crate::registration::PatchRegistrationResult> = None;
            if config.align.algorithm_id == ids::ALIGN_DIRECT_RESIZE || aligned.report.fallback_reason.is_some() {
                if let Some(res) = crate::registration::register_with_metrics(base, &processed_top) {
                    processed_top = res.image.clone();
                    aligned.report.actual_algorithm.push_str("+patch_homography");
                    patch_res = Some(res);


                }
            }

            if config.align.algorithm_id != ids::ALIGN_DIRECT_RESIZE && mae(&processed_top)>20. {
                let candidate=DirectResizeAligner.align(base,top,ctx)?.image;
                let alt_res = crate::registration::register_with_metrics(base, &candidate);
                let alternative = alt_res.as_ref().map(|r| r.image.clone()).unwrap_or(candidate);
                if mae(&alternative)+2. < mae(&processed_top) {
                    processed_top=alternative;
                    aligned.report.actual_algorithm="resize+patch_check".into();
                    aligned.report.fallback_reason=Some("XFeat 校正误差偏高，已改用局部配准".into());
                    if alt_res.is_some() { patch_res = alt_res; }
                }
            }
            let mut nonrigid_res: Option<crate::nonrigid::NonRigidRefineResult> = None;
            if config.align.enable_nonrigid_refine && mae(&processed_top) as f32 <= 32.0 {
                if let Some(nr) = crate::nonrigid::refine_local_mesh(base, &processed_top) {
                    processed_top = nr.image.clone();
                    match aligned.report.details {
                        Some(ref mut d) if !d.is_empty() => d.push_str("; +nonrigid_mesh"),
                        _ => aligned.report.details = Some("+nonrigid_mesh".to_string()),
                    }
                    nonrigid_res = Some(nr);
                }
            }
            let mae_after = nonrigid_res
                .as_ref()
                .map(|nr| nr.mae_after)
                .unwrap_or_else(|| mae(&processed_top) as f32);
            let review_threshold = config.align.align_review_mae_threshold;
            let hard_poor = mae_after > 32.0;
            let over_threshold = mae_after > review_threshold;
            poor_alignment = hard_poor;
            let mut reasons = Vec::new();
            let quality_grade = if hard_poor {
                reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过硬上限 32.0"));
                AlignmentQualityGrade::Poor
            } else if over_threshold || aligned.report.fallback_reason.is_some() {
                if over_threshold {
                    reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过复核阈值 {review_threshold:.2}"));
                }
                if let Some(ref fb) = aligned.report.fallback_reason {
                    reasons.push(fb.clone());
                }
                AlignmentQualityGrade::Warning
            } else {
                AlignmentQualityGrade::Good
            };
            if let Some(ref nr) = nonrigid_res {
                reasons.push(format!(
                    "局部网格配准改善 MAE {:.2} -> {:.2} (valid_nodes={}/{}, max_disp={:.2}px)",
                    nr.mae_before, nr.mae_after, nr.valid_nodes, nr.total_nodes, nr.max_local_disp_px
                ));
            }
            let existing_am = aligned.report.align_metrics.as_ref();
            let inliers = patch_res.as_ref().map(|r| r.inliers).or_else(|| prev_metrics.as_ref().and_then(|m| m.inliers)).or_else(|| existing_am.map(|m| m.inliers));
            let total_matches = patch_res.as_ref().map(|r| r.total_patches).or_else(|| prev_metrics.as_ref().and_then(|m| m.total_matches)).or_else(|| existing_am.map(|m| m.matches));
            let inlier_ratio = patch_res.as_ref().map(|r| if r.total_patches == 0 { 0.0 } else { r.inliers as f32 / r.total_patches as f32 }).or_else(|| prev_metrics.as_ref().and_then(|m| m.inlier_ratio)).or_else(|| existing_am.map(|m| m.inlier_ratio));
            aligned.report.alignment_metrics = Some(AlignmentMetrics {
                mode_used: aligned.report.actual_algorithm.clone(),
                mae_before: patch_res.as_ref().map(|r| r.mae_before).or_else(|| prev_metrics.as_ref().and_then(|m| m.mae_before)).or_else(|| nonrigid_res.as_ref().map(|nr| nr.mae_before)).or(Some(mae_initial)),
                mae_after,
                inliers,
                total_matches,
                inlier_ratio,
                median_reproj_error_px: prev_metrics.as_ref().and_then(|m| m.median_reproj_error_px).or_else(|| existing_am.and_then(|m| m.median_reproj_error_px)),
                p95_reproj_error_px: prev_metrics.as_ref().and_then(|m| m.p95_reproj_error_px),
                max_displacement_px: match (patch_res.as_ref().map(|r| r.max_delta_px).or_else(|| prev_metrics.as_ref().and_then(|m| m.max_displacement_px)), nonrigid_res.as_ref()) { (Some(a), Some(nr)) => Some(a.max(nr.max_local_disp_px)), (None, Some(nr)) => Some(nr.max_local_disp_px), (other, None) => other },
                quality_grade,
                reasons,
            });
            if aligned.report.fallback_reason.is_some() && !aligned.report.warning_codes.iter().any(|w| w == WARN_ALIGN_FALLBACK) {
                aligned.report.warning_codes.push(WARN_ALIGN_FALLBACK.to_string());
            }
            if over_threshold || hard_poor || aligned.report.fallback_reason.is_some() {
                if !aligned.report.warning_codes.iter().any(|w| w == WARN_ALIGN_NEEDS_REVIEW) {
                    aligned.report.warning_codes.push(WARN_ALIGN_NEEDS_REVIEW.to_string());
                }
                aligned.report.warning_codes.push("对齐需复核".into());


            }
            if config.mask.extract_non_white_text_alpha && !poor_alignment {
                extra_ink = crate::registration::changed_ink(base, &processed_top);
            }
        }
        if !plan.no_mask
            && !matches!(config.mask.model_id.as_str(), ids::MASK_BUBBLE_UNET | ids::MASK_COMIC_TEXT_DETECTOR | ids::MASK_HYBRID_TEXT_BUBBLE)
            && !poor_alignment
            && config.align.enable_nonrigid_refine
        {
            let pre_poor = prev_metrics
                .as_ref()
                .map(|m| m.quality_grade == AlignmentQualityGrade::Poor)
                .unwrap_or(false);
            if !pre_poor {
                if let Some(nr) = crate::nonrigid::refine_local_mesh(base, &processed_top) {
                    processed_top = nr.image.clone();
                    match aligned.report.details {
                        Some(ref mut d) if !d.is_empty() => d.push_str("; +nonrigid_mesh"),
                        _ => aligned.report.details = Some("+nonrigid_mesh".to_string()),
                    }
                    let review_threshold = config.align.align_review_mae_threshold;
                    let quality_grade = if nr.mae_after > 32.0 {
                        AlignmentQualityGrade::Poor
                    } else if nr.mae_after > review_threshold || aligned.report.fallback_reason.is_some() {
                        AlignmentQualityGrade::Warning
                    } else {
                        AlignmentQualityGrade::Good
                    };
                    let mut am = aligned.report.alignment_metrics.take().unwrap_or(AlignmentMetrics {
                        mode_used: aligned.report.actual_algorithm.clone(),
                        mae_before: Some(nr.mae_before),
                        mae_after: nr.mae_after,
                        inliers: aligned.report.align_metrics.as_ref().map(|m| m.inliers),
                        total_matches: aligned.report.align_metrics.as_ref().map(|m| m.matches),
                        inlier_ratio: aligned.report.align_metrics.as_ref().map(|m| m.inlier_ratio),
                        median_reproj_error_px: aligned.report.align_metrics.as_ref().and_then(|m| m.median_reproj_error_px),
                        p95_reproj_error_px: None,
                        max_displacement_px: Some(nr.max_local_disp_px),
                        quality_grade,
                        reasons: Vec::new(),
                    });
                    am.mae_after = nr.mae_after;
                    am.max_displacement_px = Some(
                        am.max_displacement_px
                            .map(|d| d.max(nr.max_local_disp_px))
                            .unwrap_or(nr.max_local_disp_px),
                    );
                    am.quality_grade = quality_grade;
                    am.reasons.push(format!(
                        "局部网格配准改善 MAE {:.2} -> {:.2} (valid_nodes={}/{}, max_disp={:.2}px)",
                        nr.mae_before, nr.mae_after, nr.valid_nodes, nr.total_nodes, nr.max_local_disp_px
                    ));
                    aligned.report.alignment_metrics = Some(am);
                }
            }
        }
        reports.push(aligned.report);

        // b) Mask inference stage (explicitly separates blank_project / full_top / auto modes)
        ctx.check_cancelled(PipelineStage::Segment)?;
        let effective_mask_mode = if plan.no_mask {
            ids::MASK_BLANK_PROJECT
        } else {
            config.mask.model_id.as_str()
        };

        let raw_mask_opt: Option<GrayImage> = match effective_mask_mode {
            ids::MASK_BLANK_PROJECT => {
                reports.push(StageReport {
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
                });
                Some(GrayImage::new(base_dim.0, base_dim.1))
            }
            ids::MASK_FULL_TOP => {
                reports.push(StageReport {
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
                });
                None
            }
            ids::MASK_HYBRID_TEXT_BUBBLE => {
                let seg_start = Instant::now();
                let legacy_cfg = config.to_legacy();
                let mut signals = Vec::new();
                let mut warning_codes = self.hybrid_warnings.clone();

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
                let skip_legacy_hybrid = highres && !poor_alignment && ctd_prior.is_some() && self.layout_fallback_reason.is_none();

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

                    let change_support =
                        crate::registration::text_change_support(base, &processed_top);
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
                        extra_ink.as_ref(),
                    );
                    (fused, Some(change_support))
                };

                let mut device="cpu";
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
                    'koharu: {
                    ctx.check_cancelled(PipelineStage::Segment)?;
                    let failure=|e:std::io::Error| EngineError::new(PipelineStage::Segment,ErrorCode::Other,
                        format!("Koharu 推理失败，请检查模型和 Python 环境，或选择普通综合模式：{e}")).with_page_id(page_id.clone());
                    let want_gpu = config.resource.use_gpu_directml;
                    if self.layout.as_ref().is_some_and(|w| w.uses_gpu() != want_gpu) {
                        self.layout = None;
                    }
                    if self.layout.is_none() {
                        self.layout = Some(
                            match crate::layout_worker::Worker::start_with_models_dir(
                                want_gpu,
                                self.user_models_dir.as_deref(),
                            ) {
                                Ok(w) => w,
                                Err(e) if has_base_mask => {
                                    let reason = e.to_string();
                                    eprintln!("[render] Koharu Python 侧车启动失败，已自动降级为普通综合模式: {reason}");
                                    self.layout_fallback_reason = Some(reason.clone());
                                    effective_highres = false;
                                    warning_codes.push("koharu.fallback_hybrid".into());
                                    seg_fallback_reason = Some(format!(
                                        "Koharu 侧车不可用，已降级为普通综合模式：{reason}"
                                    ));
                                    break 'koharu;
                                }
                                Err(e) => return Err(failure(e)),
                            },
                        );
                    }
                    let prior_for_layout = if skip_legacy_hybrid {
                        ctd_prior.as_ref().unwrap()
                    } else {
                        ctd_prior.as_ref().unwrap_or(&fused)
                    };
                    let result = self.layout.as_mut().unwrap().run_with_cancel(
                        base,
                        &processed_top,
                        prior_for_layout,
                        config.mask.roma_refine,
                        Some(ctx.cancel_flag()),
                    );
                    if result.is_err(){self.layout=None;}
                    let layout = match result {
                        Ok(l) => l,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted || ctx.is_cancelled() => {
                            return Err(EngineError::new(
                                PipelineStage::Segment,
                                ErrorCode::Cancelled,
                                "任务已取消",
                            )
                            .with_page_id(page_id.clone()));
                        }
                        Err(e) if has_base_mask => {
                            let reason = e.to_string();
                            eprintln!("[render] Koharu 推理运行时失败，已自动降级为普通综合模式: {reason}");
                            effective_highres = false;
                            warning_codes.push("koharu.fallback_hybrid".into());
                            seg_fallback_reason = Some(format!(
                                "Koharu 运行时失败，已降级为普通综合模式：{reason}"
                            ));
                            break 'koharu;
                        }
                        Err(e) => return Err(failure(e)),
                    };
                    if layout.cuda {device="CUDA";}
                    if layout.counts.contains(&0){warning_codes.push("overlay.no_layout".into());}
                    signals.push("koharu_highres");
                    if config.mask.roma_refine {signals.push("roma_v2");}
                    processed_top=layout.top;
                    fused=layout.mask;
                    review_text=Some(layout.text);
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
                            extra_ink.as_ref(),
                        );
                        change_support = Some(cs);
                    }
                } else if highres && poor_alignment {
                    warning_codes.push("overlay.poor_alignment".into());
                    fused.fill(0);
                }
                reports.push(StageReport {
                    page_id: page_id.clone(),
                    stage: PipelineStage::Segment,
                    requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
                    actual_algorithm: if review_text.is_some(){"koharu_highres+hybrid".into()}else{ids::MASK_HYBRID_TEXT_BUBBLE.to_string()},
                    device: device.to_string(),
                    elapsed_ms: seg_start.elapsed().as_millis(),
                    warning_codes,
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: None,
                    details: Some(format!("hybrid: {}", signals.join("+"))),
                });
                if let Some(ref fb) = seg_fallback_reason {
                    if let Some(r) = reports.last_mut() {
                        r.fallback_reason = Some(fb.clone());
                    }
                }
                cached_change_support = if (skip_legacy_hybrid && effective_highres) || (effective_highres && config.mask.roma_refine) {
                    None
                } else {
                    change_support
                };
                Some(fused)
            }
            mode_id => {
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
                let (mask, mut seg_report) =
                    model.predict(base, config, ctx).map_err(|mut e| {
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
                let mask = if mode_id==ids::MASK_COMIC_TEXT_DETECTOR {
                    let (translated, second)=model.predict(&processed_top,config,ctx)?;
                    if translated.dimensions()!=base_dim {
                        return Err(EngineError::new(PipelineStage::Segment,ErrorCode::InvalidShape,"汉化文字蒙版尺寸错误"));
                    }
                    seg_report.elapsed_ms+=second.elapsed_ms;
                    seg_report.actual_algorithm.push_str("+dual");
                    crate::segment::union_gray_masks(&mask,&translated)
                } else {mask};
                seg_report.page_id = page_id.clone();
                reports.push(seg_report);
                Some(mask)
            }
        };

        // c) Top-layer enhancement stage (base remains strictly read-only)
        ctx.check_cancelled(PipelineStage::Enhance)?;
        let enhance_start = Instant::now();
        let mut enhance_warnings = Vec::new();
        let mut enhance_ops = Vec::new();

        if !effective_highres {
        if config.enhance.auto_gray && is_gray_map(base, 10.0) {
            processed_top = to_uniform_gray_rgb(&processed_top);
            enhance_ops.push("auto_gray");
            enhance_warnings.push("auto_gray_applied".to_string());
        }
        if config.enhance.auto_color {
            processed_top = align_image_color(&processed_top, base);
            enhance_ops.push("auto_color");
        }
        if config.enhance.blur_filter.radius > 0 {
            processed_top = surface_blur(
                &processed_top,
                config.enhance.blur_filter.radius,
                config.enhance.blur_filter.threshold,
            );
            enhance_ops.push("surface_blur");
        }
        if config.enhance.color_level.black > 0
            || config.enhance.color_level.white < 255
            || (config.enhance.color_level.gray - 1.0).abs() > 1e-4
        {
            processed_top = apply_levels(
                &processed_top,
                config.enhance.color_level.black,
                config.enhance.color_level.white,
                config.enhance.color_level.gray,
            );
            enhance_ops.push("levels");
        }
        if config.enhance.usm_filter.quantity > 0.0 {
            processed_top = usm_sharpen(
                &processed_top,
                config.enhance.usm_filter.quantity,
                config.enhance.usm_filter.radius,
                config.enhance.usm_filter.threshold,
            );
            enhance_ops.push("usm_sharpen");
        }
        if let (Some(session), Some(mask)) = (&mut self.upscale, &raw_mask_opt) {
            ctx.check_cancelled(PipelineStage::Enhance)?;
            processed_top = crate::upscale::upscale_bubble_rois(&processed_top, mask, session, 8)
                .map_err(|e| EngineError::new(PipelineStage::Enhance, ErrorCode::Other, e.to_string()))?;
            enhance_ops.push("mangajanai_2x");
        }
        }
        let enhance_alg = if enhance_ops.is_empty() {
            "none".to_string()
        } else {
            enhance_ops.join("+")
        };
        reports.push(StageReport {
            page_id: page_id.clone(),
            stage: PipelineStage::Enhance,
            requested_algorithm: enhance_alg.clone(),
            actual_algorithm: enhance_alg,
            device: "cpu".to_string(),
            elapsed_ms: enhance_start.elapsed().as_millis(),
            warning_codes: enhance_warnings,
            fallback_reason: None,
            align_metrics: None,
                alignment_metrics: None,
                details: None,
        });

        // d) Mask post-processing stage
        let mut final_mask: Option<GrayImage> = match effective_mask_mode {
            ids::MASK_BLANK_PROJECT => raw_mask_opt,
            ids::MASK_FULL_TOP => None,
            _ => match raw_mask_opt {
                Some(raw_mask) => {
                    if effective_mask_mode==ids::MASK_COMIC_TEXT_DETECTOR || effective_mask_mode==ids::MASK_HYBRID_TEXT_BUBBLE {Some(raw_mask)} else if config.mask.extract_non_white_text_alpha {
                        let alpha = extract_non_white_text_alpha(base, &processed_top, &raw_mask);
                        // Keep detected bubbles if contrast filtering erased every stroke.
                        if alpha.iter().all(|&a| a == 0.0) {
                            Some(raw_mask)
                        } else {
                            Some(alpha_vec_to_gray(
                                &alpha,
                                raw_mask.width(),
                                raw_mask.height(),
                            ))
                        }
                    } else {
                        Some(raw_mask)
                    }
                }
                None => None,
            },
        };

        if effective_mask_mode != ids::MASK_HYBRID_TEXT_BUBBLE {
            if let (Some(mask), Some(extra)) = (&mut final_mask, extra_ink) {
                for (dst, src) in mask.iter_mut().zip(extra.iter()) {
                    *dst = (*dst).max(*src);
                }
            }
        }
        if matches!(
            effective_mask_mode,
            ids::MASK_BUBBLE_UNET
                | ids::MASK_COMIC_TEXT_DETECTOR
                | ids::MASK_HYBRID_TEXT_BUBBLE
        ) && config.mask.preserve_bubble_border
            && !poor_alignment
            && review_text.is_none()
        {
            if let Some(mask) = final_mask.as_mut() {
                let had_foreground = mask.as_raw().iter().any(|&v| v > 0);
                if had_foreground {
                    let computed_cs;
                    let cs_ref = match cached_change_support.as_ref() {
                        Some(cs) => cs,
                        None => {
                            computed_cs =
                                crate::registration::text_change_support(base, &processed_top);
                            &computed_cs
                        }
                    };
                    let refined = crate::mask_refine::preserve_shared_lineart_and_borders(
                        base,
                        &processed_top,
                        mask,
                        Some(cs_ref),
                    );
                    let refined_non_empty = refined.as_raw().iter().any(|&v| v > 0);
                    let seg_report = reports
                        .iter_mut()
                        .rev()
                        .find(|r| r.stage == PipelineStage::Segment);
                    if refined_non_empty {
                        *mask = refined;
                        if let Some(report) = seg_report {
                            match report.details.as_mut() {
                                Some(d) if !d.is_empty() => {
                                    d.push_str("; border_lineart_protected");
                                }
                                _ => {
                                    report.details = Some("border_lineart_protected".to_string());
                                }
                            }
                        }
                    } else if let Some(report) = seg_report {
                        report
                            .warning_codes
                            .push("mask.border_protect_empty_fallback".to_string());
                        match report.details.as_mut() {
                            Some(d) if !d.is_empty() => {
                                d.push_str("; border_lineart_fallback");
                            }
                            _ => {
                                report.details = Some("border_lineart_fallback".to_string());
                            }
                        }
                    }
                }
            }
        }
        if let Some(mask) = final_mask {
            if effective_mask_mode != ids::MASK_BLANK_PROJECT
                && !effective_highres && (config.mask.selection_contract > 0 || config.mask.selection_feather > 0.0)
            {
                let alpha = contract_and_feather_mask(
                    &mask,
                    config.mask.selection_contract,
                    config.mask.selection_feather,
                );
                final_mask = Some(alpha_vec_to_gray(&alpha, mask.width(), mask.height()));
            } else {
                final_mask = Some(mask);
            }
        }
        if let Some(mask) = final_mask.as_mut() {
            if effective_highres || review_text.is_some() {
                for a in mask.iter_mut() {
                    *a = if *a >= 128 { 255 } else { 0 };
                }
            }
            if let Some(text) = &review_text {
                if config.mask.fill_anomaly_mask {
                    let filled = crate::overlay_quality::apply_anomaly_fill(
                        base,
                        &processed_top,
                        mask,
                        text,
                    );
                    if filled > 0 {
                        if let Some(report) = reports
                            .iter_mut()
                            .find(|r| r.stage == PipelineStage::Segment)
                        {
                            match report.details.as_mut() {
                                Some(d) if !d.is_empty() => {
                                    d.push_str("; anomaly_fill");
                                }
                                _ => {
                                    report.details = Some("anomaly_fill".to_string());
                                }
                            }
                        }
                    }
                }
                if let Some(report) = reports
                    .iter_mut()
                    .find(|r| r.stage == PipelineStage::Segment)
                {
                    report.warning_codes.extend(crate::overlay_quality::audit(
                        base,
                        &processed_top,
                        mask,
                        text,
                    ));
                }
            }
        }
        // e) Blending stage -> flattened (processed_top remains untouched in PageLayers.top)
        ctx.check_cancelled(PipelineStage::Blend)?;
        let blend_start = Instant::now();
        let mut blend_warnings = Vec::new();
        let (flattened, blend_alg) = match effective_mask_mode {
            ids::MASK_BLANK_PROJECT => (base.clone(), ids::MASK_BLANK_PROJECT.to_string()),
            ids::MASK_FULL_TOP => (processed_top.clone(), ids::MASK_FULL_TOP.to_string()),
            _ => match &final_mask {
                Some(mask_img) => {
                    if mask_img.as_raw().iter().all(|v| *v == 0) {
                        blend_warnings.push(WARN_MASK_EMPTY.to_string());
                        blend_warnings.push("自动蒙版为空，保留底图，请人工复核".to_string());
                    }
                    if !effective_highres && config.output.blend_id == ids::BLEND_POISSON {
                        blend_warnings.push("poisson_non_reconstructible_by_alpha".to_string());
                        (
                            poisson_blend(base, &processed_top, mask_img, 120),
                            ids::BLEND_POISSON.to_string(),
                        )
                    } else {
                        (
                            blend_soft_alpha_exact(base, &processed_top, mask_img),
                            ids::BLEND_SOFT_ALPHA.to_string(),
                        )
                    }
                }
                None => (processed_top.clone(), ids::MASK_FULL_TOP.to_string()),
            },
        };
        reports.push(StageReport {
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
        });

        // f) Assemble and validate PageLayers
        let layers = PageLayers {
            review_text,
            base: base.clone(),
            top: processed_top,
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
