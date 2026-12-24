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
            upscale: None, layout: None,
            ctd_model: None,
            hybrid_warnings: Vec::new(),
        }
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

                let mut fused = crate::segment::fuse_hybrid_text_bubble_mask(
                    base,
                    &processed_top,
                    base_text.as_ref(),
                    top_text.as_ref(),
                    bubble_mask.as_ref(),
                    &change_support,
                    extra_ink.as_ref(),
                );

                let mut device="cpu";
                if highres && !poor_alignment {
                    ctx.check_cancelled(PipelineStage::Segment)?;
                    let failure=|e:std::io::Error| EngineError::new(PipelineStage::Segment,ErrorCode::Other,
                        format!("Koharu 推理失败，请检查模型和 Python 环境，或选择普通综合模式：{e}")).with_page_id(page_id.clone());
                    if self.layout.is_none(){self.layout=Some(crate::layout_worker::Worker::start().map_err(failure)?);}
                    let result=self.layout.as_mut().unwrap().run(base,&processed_top,&fused,config.mask.roma_refine);
                    if result.is_err(){self.layout=None;}
                    let layout=result.map_err(failure)?;
                    if layout.cuda {device="CUDA";}
                    if layout.counts.contains(&0){warning_codes.push("overlay.no_layout".into());}
                    signals.push("koharu_highres");
                    if config.mask.roma_refine {signals.push("roma_v2");}
                    processed_top=layout.top;
                    fused=layout.mask;
                    review_text=Some(layout.text);
                } else if highres {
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
                cached_change_support = if highres && config.mask.roma_refine {None} else {Some(change_support)};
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

        if !highres {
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
        if let (Some(session),Some(mask))=(&mut self.upscale,&raw_mask_opt) {
            ctx.check_cancelled(PipelineStage::Enhance)?;
            processed_top=crate::upscale::upscale_bubble_rois(&processed_top,mask,session,8).map_err(crate::text_repair::enhance_error)?;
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
                && !highres && (config.mask.selection_contract > 0 || config.mask.selection_feather > 0.0)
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
            if highres || review_text.is_some() {
                for a in mask.iter_mut() {
                    *a = if *a >= 128 { 255 } else { 0 };
                }
            }
            if let Some(text) = &review_text {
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
                    if !highres && config.output.blend_id == ids::BLEND_POISSON {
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
mod tests {
    use super::*;
    use crate::domain::{ConflictPolicy, PageRecord};
    use crate::ports::OutputManifest;
    use crate::split::CropRegion;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct FixedShiftAligner {
        dx: i32,
        dy: i32,
    }

    impl Aligner for FixedShiftAligner {
        fn id(&self) -> &str {
            "align.test_fixed_shift"
        }

        fn align(
            &mut self,
            base: &RgbImage,
            top: &RgbImage,
            _ctx: &RunContext,
        ) -> Result<AlignedPage, EngineError> {
            let (w, h) = base.dimensions();
            let mut out = RgbImage::from_pixel(w, h, Rgb([0, 0, 0]));
            for y in 0..h {
                for x in 0..w {
                    let sx = x as i32 - self.dx;
                    let sy = y as i32 - self.dy;
                    if sx >= 0 && sy >= 0 && (sx as u32) < top.width() && (sy as u32) < top.height()
                    {
                        out.put_pixel(x, y, *top.get_pixel(sx as u32, sy as u32));
                    }
                }
            }
            Ok(AlignedPage {
                image: out,
                report: StageReport {
                    page_id: PageId {
                        source_root_id: String::new(),
                        relative_path: PathBuf::new(),
                        region: CropRegion::Full,
                    },
                    stage: PipelineStage::Align,
                    requested_algorithm: self.id().to_string(),
                    actual_algorithm: self.id().to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 0,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: None,
                alignment_metrics: None,
                details: None,
                },
            })
        }
    }

    struct StubMaskModel {
        mask: GrayImage,
    }

    impl BubbleMaskModel for StubMaskModel {
        fn id(&self) -> &str {
            "mask.test_stub"
        }

        fn predict(
            &mut self,
            _base: &RgbImage,
            _config: &ConfigV2,
            _ctx: &RunContext,
        ) -> Result<(GrayImage, StageReport), EngineError> {
            Ok((
                self.mask.clone(),
                StageReport {
                    page_id: PageId {
                        source_root_id: String::new(),
                        relative_path: PathBuf::new(),
                        region: CropRegion::Full,
                    },
                    stage: PipelineStage::Segment,
                    requested_algorithm: self.id().to_string(),
                    actual_algorithm: self.id().to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 0,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: None,
                alignment_metrics: None,
                details: None,
                },
            ))
        }
    }

    #[derive(Clone, Default)]
    struct InMemoryExporter {
        captured: Arc<Mutex<Vec<(PageId, RgbImage, RgbImage, Option<GrayImage>)>>>,
    }

    impl Exporter for InMemoryExporter {
        fn id(&self) -> &str {
            "export.test_in_memory"
        }

        fn export(
            &self,
            layers: &PageLayers,
            target: &OutputPlan,
            _ctx: &RunContext,
        ) -> Result<OutputManifest, EngineError> {
            self.captured.lock().expect("lock").push((
                target.page_id.clone(),
                layers.top.clone(),
                layers.flattened.clone(),
                layers.mask.clone(),
            ));
            Ok(OutputManifest {
                page_id: target.page_id.clone(),
                exporter_id: self.id().to_string(),
                written_files: vec![target.output_root.join(&target.relative_path)],
                warnings: Vec::new(),
            })
        }
    }

    fn make_record(root: &str, path: PathBuf) -> PageRecord {
        PageRecord {
            display_name: "p01".to_string(),
            source_root_id: root.to_string(),
            relative_path: path.clone(),
            path,
            region: CropRegion::Full,
            content_fingerprint: None,
        }
    }

    fn make_base_config() -> ConfigV2 {
        let mut cfg = ConfigV2::default();
        cfg.align.algorithm_id = ids::ALIGN_DIRECT_RESIZE.to_string();
        cfg.mask.model_id = ids::MASK_BUBBLE_UNET.to_string();
        cfg.enhance.auto_color = false;
        cfg.enhance.auto_gray = false;
        cfg.enhance.blur_filter.radius = 0;
        cfg.enhance.usm_filter.quantity = 0.0;
        cfg.mask.selection_contract = 0;
        cfg.mask.selection_feather = 0.0;
        cfg.mask.extract_non_white_text_alpha = false;
        cfg.output.blend_id = ids::BLEND_SOFT_ALPHA.to_string();
        cfg
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_render_test_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_soft_alpha_exact_formula_and_unblended_top() {
        let base = RgbImage::from_pixel(3, 1, Rgb([0, 0, 0]));
        let top = RgbImage::from_pixel(3, 1, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(3, 1);
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([128]));
        mask.put_pixel(2, 0, Luma([255]));

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect("render ok");

        assert_eq!(layers.flattened.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(layers.flattened.get_pixel(1, 0), &Rgb([128, 128, 128]));
        assert_eq!(layers.flattened.get_pixel(2, 0), &Rgb([255, 255, 255]));
        // top layer must remain completely unblended
        for x in 0..3 {
            assert_eq!(layers.top.get_pixel(x, 0), &Rgb([255, 255, 255]));
        }
    }

    #[test]
    fn test_blank_project_keeps_full_top_black_mask_and_base_flattened() {
        let base = RgbImage::from_pixel(8, 8, Rgb([20, 40, 60]));
        let top = RgbImage::from_pixel(8, 8, Rgb([200, 210, 220]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_BLANK_PROJECT.to_string();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(None);

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect("blank project ok");

        assert_eq!(layers.top, top);
        assert_eq!(layers.flattened, base);
        let mask = layers.mask.expect("blank project produces mask");
        assert!(mask.pixels().all(|p| p[0] == 0));
    }

    #[test]
    fn test_missing_model_in_auto_mode_errors() {
        let base = RgbImage::from_pixel(8, 8, Rgb([20, 20, 20]));
        let top = RgbImage::from_pixel(8, 8, Rgb([220, 220, 220]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(None);

        let err = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect_err("missing model must fail");
        assert_eq!(err.code, ErrorCode::MissingModel);
    }

    #[test]
    fn test_modular_contract_fixed_shift_aligner_and_in_memory_exporter() {
        let dir = temp_dir("contract");
        let raw_path = dir.join("raw.png");
        let cand_path = dir.join("cand.png");
        let base = RgbImage::from_pixel(12, 12, Rgb([10, 10, 10]));
        let mut top = RgbImage::from_pixel(12, 12, Rgb([10, 10, 10]));
        top.put_pixel(2, 3, Rgb([250, 240, 230]));
        base.save(&raw_path).expect("save raw");
        top.save(&cand_path).expect("save cand");

        let mut mask = GrayImage::new(12, 12);
        mask.put_pixel(4, 4, Luma([255]));

        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let job = JobPlan::new(
            "job_contract",
            dir.join("out"),
            cfg.clone(),
            BTreeMap::new(),
            vec![plan.clone()],
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        );
        let ctx = RunContext::new();
        let exporter = InMemoryExporter::default();
        let mut engine = RenderEngine::new(
            Box::new(FixedShiftAligner { dx: 2, dy: 1 }),
            Some(Box::new(StubMaskModel { mask })),
        );

        let preview_layers = engine
            .render_page_from_plan(&plan, &cfg, &ctx)
            .expect("preview render ok");
        assert_eq!(preview_layers.top.get_pixel(4, 4), &Rgb([250, 240, 230]));
        assert_eq!(
            preview_layers.flattened.get_pixel(4, 4),
            &Rgb([250, 240, 230])
        );

        let (outcomes, summary) = engine
            .run_batch_with_exporter(&job, &exporter, &ctx, |_, _, _, _| {})
            .expect("batch ok");
        assert_eq!(summary.total, 1);
        assert_eq!(summary.succeeded, 1);
        assert!(summary.is_balanced());
        assert_eq!(outcomes[0].status, PageOutcomeStatus::Succeeded);

        let captured = exporter.captured.lock().expect("lock");
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].1, preview_layers.top);
        assert_eq!(captured[0].2, preview_layers.flattened);
        assert_eq!(captured[0].3, preview_layers.mask);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preview_and_batch_png_pixel_exact() {
        let dir = temp_dir("png_exact");
        let raw_path = dir.join("raw.png");
        let cand_path = dir.join("cand.png");
        let base = RgbImage::from_pixel(16, 16, Rgb([10, 20, 30]));
        let top = RgbImage::from_pixel(16, 16, Rgb([210, 220, 230]));
        base.save(&raw_path).expect("save raw");
        top.save(&cand_path).expect("save cand");

        let mut mask = GrayImage::new(16, 16);
        for y in 4..12 {
            for x in 4..12 {
                mask.put_pixel(x, y, Luma([128]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));

        let preview = engine
            .render_page_from_plan(&plan, &cfg, &ctx)
            .expect("preview ok");
        let png_path = dir.join("out.png");
        preview.flattened.save(&png_path).expect("save png");
        let decoded = image::open(&png_path).expect("open png").to_rgb8();
        assert_eq!(decoded, preview.flattened);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_mask_post_processing_and_auto_gray_conditions() {
        let base = RgbImage::from_pixel(16, 16, Rgb([120, 120, 120]));
        let top = RgbImage::from_pixel(16, 16, Rgb([240, 120, 60]));
        let mut mask = GrayImage::new(16, 16);
        for y in 2..14 {
            for x in 2..14 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let ctx = RunContext::new();

        // auto_gray enabled on gray base -> uniform gray top
        let mut cfg_gray = make_base_config();
        cfg_gray.enhance.auto_gray = true;
        let mut engine_gray =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_gray = engine_gray
            .render_page(&base, &top, &plan, &cfg_gray, &ctx)
            .expect("gray ok");
        let px = res_gray.top.get_pixel(8, 8);
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);

        // contract + feather enabled -> edges shrink/soften
        let mut cfg_cf = make_base_config();
        cfg_cf.mask.selection_contract = 2;
        cfg_cf.mask.selection_feather = 1.0;
        let mut engine_cf =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_cf = engine_cf
            .render_page(&base, &top, &plan, &cfg_cf, &ctx)
            .expect("contract+feather ok");
        let m_cf = res_cf.mask.expect("mask");
        assert!(m_cf.get_pixel(2, 2)[0] < 128);
        assert!(m_cf.get_pixel(8, 8)[0] > 200);

        // extract_non_white_text_alpha enabled -> runs without panic and produces same dimensions
        let mut cfg_ext = make_base_config();
        cfg_ext.mask.extract_non_white_text_alpha = true;
        let mut engine_ext =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_ext = engine_ext
            .render_page(&base, &top, &plan, &cfg_ext, &ctx)
            .expect("extract ok");
        assert_eq!(res_ext.mask.expect("mask").dimensions(), (16, 16));
    }
    #[test]
    fn hybrid_respects_extra_ink_switch() {
        let mut base=RgbImage::from_pixel(600,600,Rgb([255;3]));
        let mut top=base.clone();
        for y in 200..270 {for x in 200..205 {
            base[(x,y)]=Rgb([0;3]); top[(x+11,y)]=Rgb([0;3]);
        }}
        let plan=PagePlan{raw:make_record("raw","r.png".into()),matched:Some(make_record("top","t.png".into())),decision:None,no_mask:false};
        let mut cfg=make_base_config();
        cfg.mask.model_id=ids::MASK_HYBRID_TEXT_BUBBLE.into();
        let mut engine=RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel{mask:GrayImage::new(600,600)})));
        for enabled in [false,true] {
            cfg.mask.extract_non_white_text_alpha=enabled;
            let layers=engine.render_page(&base,&top,&plan,&cfg,&RunContext::new()).unwrap();
            let seg=layers.reports.iter().find(|r|r.stage==PipelineStage::Segment).unwrap();
            assert_eq!(seg.details.as_deref().unwrap().contains("extra_ink"),enabled);
        }
    }

    #[test]
    #[ignore = "requires RAW_PAGE and TOP_PAGE local fixture paths"]
    fn live_registration_coverage() {
        let raw = PathBuf::from(std::env::var_os("RAW_PAGE").unwrap());
        let top = PathBuf::from(std::env::var_os("TOP_PAGE").unwrap());
        let base = image::open(&raw).unwrap().to_rgb8();
        let input = image::open(&top).unwrap().to_rgb8();
        let plan = PagePlan {
            raw: make_record("raw", raw),
            matched: Some(make_record("cand", top)),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.extract_non_white_text_alpha = true;
        if std::env::var_os("CHECK_LAYOUT").is_some(){
            cfg.mask.model_id=ids::MASK_HYBRID_TEXT_BUBBLE.into();
            cfg.mask.koharu_layout=true;
            cfg.mask.roma_refine=std::env::var_os("CHECK_ROMA").is_some();
        }
        let models = std::path::Path::new("../../models");
        let registry = crate::bootstrap::probe_capabilities(Some(models), false, false);
        let sessions = crate::adapters::onnx::SessionManager::new();
        let mut engine = registry
            .build_render_engine(&sessions, &cfg, false, Some(models))
            .unwrap();
        let ctx = RunContext::new();
        let initial = DirectResizeAligner
            .align(&base, &input, &ctx)
            .unwrap()
            .image;
        let layers = engine
            .render_page(&base, &input, &plan, &cfg, &ctx)
            .unwrap();
        let mae = |img: &RgbImage| {
            base.iter()
                .zip(img.iter())
                .map(|(a, b)| a.abs_diff(*b) as u64)
                .sum::<u64>() as f64
                / base.len() as f64
        };
        if std::env::var_os("CHECK_LAYOUT").is_some(){
            let reference=layers.review_text.as_ref().unwrap();
            let mask=layers.mask.as_ref().unwrap();
            let mut changed=0;
            for (x,y,a) in mask.enumerate_pixels(){
                assert!(a[0]==0 || a[0]==255);
                assert_eq!(layers.flattened[(x,y)],if a[0]==0{base[(x,y)]}else{layers.top[(x,y)]});
                if a[0]>0{changed+=1;}
            }
            eprintln!("layout text={} overlay={} warnings={:?}",reference.iter().filter(|&&v|v>0).count(),changed,layers.reports.iter().flat_map(|r|&r.warning_codes).collect::<Vec<_>>());
            assert!(reference.iter().any(|&v|v>0) && changed>0);
        }
        if std::env::var_os("COMPARE_INK").is_some() {
            let mut off = cfg.clone();
            off.mask.extract_non_white_text_alpha = false;
            let old = engine.render_page(&base, &input, &plan, &off, &ctx).unwrap();
            let (mut removed, mut added) = ([0usize;3],[0usize;3]);
            for (x,y,p) in base.enumerate_pixels() {
                let q = layers.top[(x,y)][1];
                let counts = if p[1] < 90 && q > 205 { &mut removed }
                    else if p[1] > 205 && q < 90 { &mut added } else { continue };
                counts[0]+=1;
                counts[1]+=(old.flattened[(x,y)][1].abs_diff(q)<20) as usize;
                counts[2]+=(layers.flattened[(x,y)][1].abs_diff(q)<20) as usize;
            }
            eprintln!("coverage [total,off,on] dark_to_light {removed:?} light_to_dark {added:?}");
        }
        let mask = layers.mask.unwrap();
        let original = engine
            .mask_model
            .as_mut()
            .unwrap()
            .predict(&base, &cfg, &ctx)
            .unwrap()
            .0;
        let added = mask
            .iter()
            .zip(original.iter())
            .filter(|(m, o)| **m == 255 && **o == 0)
            .count();
        eprintln!(
            "mae {} -> {}, supplemental pixels {}",
            mae(&initial),
            mae(&layers.top),
            added
        );
        if base.dimensions() == (1762, 2500) {
            for (x0, y0, x1, y1) in [
                (995, 690, 1080, 1000),
                (1530, 685, 1725, 1040),
                (725, 1270, 920, 1660),
                (1460, 190, 1700, 600),
            ] {
                let (mut changed, mut kept, mut old, mut new) = (0, 0, 0u64, 0u64);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = base[(x, y)][1];
                        let q = layers.top[(x, y)][1];
                        old += p.abs_diff(initial[(x, y)][1]) as u64;
                        new += p.abs_diff(q) as u64;
                        if p.abs_diff(q) > 130 {
                            changed += 1;
                            if layers.flattened[(x, y)][1].abs_diff(q) < 20 {
                                kept += 1;
                            }
                        }
                    }
                }
                eprintln!(
                    "region {}: strong differences covered {}/{}; error {} -> {}",
                    x0, kept, changed, old, new
                );
            }
        }
        assert!(mae(&layers.top) < mae(&initial));
        assert!(added > 0 && added < mask.len() / 3);
    }

    #[test]
    fn high_mae_alignment_without_fallback_marks_needs_review() {
        let dir = std::env::temp_dir().join(format!(
            "manga_phase1_review_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("001.png");
        let cand_path = dir.join("001_cand.png");
        let base = RgbImage::from_pixel(64, 64, Rgb([20, 20, 20]));
        let top = RgbImage::from_pixel(64, 64, Rgb([220, 220, 220]));
        base.save(&raw_path).unwrap();
        top.save(&cand_path).unwrap();

        let page_plan = PagePlan {
            raw: PageRecord {
                path: raw_path.clone(),
                region: CropRegion::Full,
                display_name: "001.png".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("001.png"),
                content_fingerprint: None,
            },
            matched: Some(PageRecord {
                path: cand_path.clone(),
                region: CropRegion::Full,
                display_name: "001_cand.png".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("001_cand.png"),
                content_fingerprint: None,
            }),
            decision: None,
            no_mask: false,
        };
        let mut cfg = ConfigV2::default();
        cfg.align.algorithm_id = ids::ALIGN_DIRECT_RESIZE.to_string();
        cfg.align.align_review_mae_threshold = 28.0;
        cfg.mask.model_id = ids::MASK_BUBBLE_UNET.to_string();

        let job = JobPlan::new(
            "job_high_mae",
            dir.join("out"),
            cfg,
            BTreeMap::new(),
            vec![page_plan.clone()],
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        );
        let ctx = RunContext::new();
        let mut engine = RenderEngine::new(
            Box::new(FixedShiftAligner { dx: 0, dy: 0 }),
            Some(Box::new(StubMaskModel {
                mask: GrayImage::from_pixel(64, 64, Luma([255])),
            })),
        );

        let layers = engine
            .render_page(&base, &top, &page_plan, &job.config_snapshot, &ctx)
            .expect("render succeeds");
        let align_report = layers
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report exists");
        assert!(align_report.fallback_reason.is_none());
        let metrics = align_report
            .alignment_metrics
            .as_ref()
            .expect("alignment_metrics populated");
        assert!(metrics.mae_after > 32.0);
        assert_eq!(metrics.quality_grade, AlignmentQualityGrade::Poor);
        assert!(align_report
            .warning_codes
            .iter()
            .any(|w| w == WARN_ALIGN_NEEDS_REVIEW));

        let exporter = InMemoryExporter::default();
        let (outcomes, _summary) = engine
            .run_batch_with_exporter(&job, &exporter, &ctx, |_, _, _, _| {})
            .expect("batch succeeds");
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, PageOutcomeStatus::NeedsReview);
            let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_render_pipeline_respects_preserve_bubble_border_toggle() {
        let (w, h) = (96, 96);
        let mut base = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
        let mut top = base.clone();
        let mut mask = GrayImage::new(w, h);

        // 3px black bubble outline [16..80, 16..80]
        for y in 16..80 {
            for x in 16..80 {
                if x < 19 || x >= 77 || y < 19 || y >= 77 {
                    base.put_pixel(x, y, Rgb([10, 10, 10]));
                    top.put_pixel(x, y, Rgb([14, 14, 14]));
                }
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Replaced text inside bubble
        for y in 36..56 {
            for x in 30..46 {
                base.put_pixel(x, y, Rgb([15, 15, 15]));
                top.put_pixel(x, y, Rgb([250, 250, 250]));
            }
            for x in 50..66 {
                base.put_pixel(x, y, Rgb([250, 250, 250]));
                top.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let ctx = RunContext::new();
        let mean_rect = |img: &GrayImage, x0: u32, y0: u32, x1: u32, y1: u32| -> f32 {
            let mut sum = 0u64;
            let mut n = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += u64::from(img.get_pixel(x, y)[0]);
                    n += 1;
                }
            }
            sum as f32 / n.max(1) as f32
        };

        // 1) preserve_bubble_border = true with good alignment -> protects border & records details
        let mut cfg_on = make_base_config();
        cfg_on.mask.preserve_bubble_border = true;
        let mut engine_on =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_on = engine_on
            .render_page(&base, &top, &plan, &cfg_on, &ctx)
            .expect("render on ok");
        let mask_on = res_on.mask.expect("mask on");
        let border_on = mean_rect(&mask_on, 20, 16, 76, 19);
        let text_on = mean_rect(&mask_on, 30, 36, 46, 56);
        assert!(border_on < 40.0, "expected protected border < 40, got {border_on}");
        assert!(text_on >= 200.0, "expected replaced text >= 200, got {text_on}");
        let seg_on = res_on
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            seg_on
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "expected border_lineart_protected in details, got {:?}",
            seg_on.details
        );

        // 2) preserve_bubble_border = false -> skips border protection
        let mut cfg_off = make_base_config();
        cfg_off.mask.preserve_bubble_border = false;
        let mut engine_off =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_off = engine_off
            .render_page(&base, &top, &plan, &cfg_off, &ctx)
            .expect("render off ok");
        let mask_off = res_off.mask.expect("mask off");
        let border_off = mean_rect(&mask_off, 20, 16, 76, 19);
        assert!(
            border_off >= 240.0,
            "expected unprotected border >= 240, got {border_off}"
        );
        let seg_off = res_off
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            !seg_off
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "did not expect border_lineart_protected when toggle is false"
        );

        // 3) preserve_bubble_border = true under poor_alignment (MAE > 32) -> skips protection
        let mut poor_top = RgbImage::from_pixel(w, h, Rgb([40, 40, 40]));
        for y in 16..80 {
            for x in 16..80 {
                if x < 19 || x >= 77 || y < 19 || y >= 77 {
                    poor_top.put_pixel(x, y, Rgb([14, 14, 14]));
                }
            }
        }
        let mut engine_poor =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_poor = engine_poor
            .render_page(&base, &poor_top, &plan, &cfg_on, &ctx)
            .expect("render poor ok");
        let align_poor = res_poor
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .and_then(|r| r.alignment_metrics.as_ref())
            .expect("alignment metrics");
        assert_eq!(align_poor.quality_grade, AlignmentQualityGrade::Poor);
        let mask_poor = res_poor.mask.expect("mask poor");
        let border_poor = mean_rect(&mask_poor, 20, 16, 76, 19);
        assert!(
            border_poor >= 240.0,
            "expected poor alignment to skip border protection, got {border_poor}"
        );
        let seg_poor = res_poor
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            !seg_poor
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "did not expect border_lineart_protected under poor alignment"
        );
    }

    #[test]
    fn test_render_pipeline_applies_nonrigid_refinement_when_enabled() {
        let (w, h) = (480u32, 480u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([238, 238, 238]));
        for y in 0..h {
            for x in 0..w {
                let mut v = 238i32;
                if x % 32 == 0 || y % 32 == 0 {
                    v = 40;
                } else if (x + y) % 29 == 0 {
                    v = 75;
                } else if ((x as i32 - y as i32).abs() % 37) == 0 {
                    v = 110;
                }
                let cx = (x % 64) as i32 - 32;
                let cy = (y % 64) as i32 - 32;
                if cx * cx + cy * cy < 120 && ((x / 64 + y / 64) % 2 == 0) {
                    v = 30;
                }
                let u = v.clamp(0, 255) as u8;
                base.put_pixel(x, y, Rgb([u, u, u]));
            }
        }

        let mut top = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fy = y as f32 / h as f32;
                let fx = x as f32 / w as f32;
                let dx = 6.0 * (std::f32::consts::PI * fy).sin() * (std::f32::consts::PI * fx).sin();
                let dy = 4.0 * (std::f32::consts::PI * fx).sin();
                let sx = (x as f32 - dx).clamp(0.0, (w - 1) as f32);
                let sy = (y as f32 - dy).clamp(0.0, (h - 1) as f32);
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let ax = sx - x0 as f32;
                let ay = sy - y0 as f32;
                let p00 = base.get_pixel(x0, y0);
                let p10 = base.get_pixel(x1, y0);
                let p01 = base.get_pixel(x0, y1);
                let p11 = base.get_pixel(x1, y1);
                let mut rgb = [0u8; 3];
                for c in 0..3 {
                    let v0 = p00[c] as f32 * (1.0 - ax) + p10[c] as f32 * ax;
                    let v1 = p01[c] as f32 * (1.0 - ax) + p11[c] as f32 * ax;
                    rgb[c] = (v0 * (1.0 - ay) + v1 * ay).round().clamp(0.0, 255.0) as u8;
                }
                top.put_pixel(x, y, Rgb(rgb));
            }
        }

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mask = GrayImage::new(w, h);

        let mut cfg_enabled = make_base_config();
        cfg_enabled.align.enable_nonrigid_refine = true;
        let mut engine_enabled =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_enabled = engine_enabled
            .render_page(&base, &top, &plan, &cfg_enabled, &RunContext::new())
            .expect("render with nonrigid enabled");
        let align_enabled = res_enabled
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report enabled");
        assert!(
            align_enabled
                .details
                .as_deref()
                .unwrap_or("")
                .contains("+nonrigid_mesh"),
            "expected +nonrigid_mesh in align details, got {:?}",
            align_enabled.details
        );
        let am_enabled = align_enabled
            .alignment_metrics
            .as_ref()
            .expect("alignment_metrics enabled");
        assert!(
            am_enabled.mae_after < am_enabled.mae_before.unwrap_or(f32::MAX),
            "expected mae_after ({:.2}) < mae_before ({:?})",
            am_enabled.mae_after,
            am_enabled.mae_before
        );

        let mut cfg_disabled = make_base_config();
        cfg_disabled.align.enable_nonrigid_refine = false;
        let mut engine_disabled =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_disabled = engine_disabled
            .render_page(&base, &top, &plan, &cfg_disabled, &RunContext::new())
            .expect("render with nonrigid disabled");
        let align_disabled = res_disabled
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report disabled");
        assert!(
            !align_disabled
                .details
                .as_deref()
                .unwrap_or("")
                .contains("+nonrigid_mesh"),
            "did not expect +nonrigid_mesh when disabled, got {:?}",
            align_disabled.details
        );
    }

    #[test]
    fn test_postprocess_applies_contract_and_feather_after_non_white_extraction() {
        let base = RgbImage::from_pixel(32, 32, Rgb([250, 250, 250]));
        let top = base.clone();
        let mut mask = GrayImage::new(32, 32);
        for y in 6..26 {
            for x in 6..26 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.extract_non_white_text_alpha = true;
        cfg.mask.selection_contract = 3;
        cfg.mask.selection_feather = 1.5;

        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res = engine
            .render_page(&base, &top, &plan, &cfg, &RunContext::new())
            .expect("render ok");
        let out = res.mask.expect("mask present");
        assert_eq!(out.dimensions(), (32, 32));
        assert!(
            out.get_pixel(6, 16)[0] < 128,
            "expected contracted edge < 128, got {}",
            out.get_pixel(6, 16)[0]
        );
        assert!(
            out.get_pixel(16, 16)[0] > 200,
            "expected interior > 200, got {}",
            out.get_pixel(16, 16)[0]
        );
    }

    #[test]
    fn direct_overlay_preserves_pixel_provenance_and_marks_poor_alignment() {
        let (w, h) = (48u32, 48u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([235, 240, 245]));
        let mut top = base.clone();

        // Draw distinctive bubble border pixels in base (must remain untouched).
        for i in 8..40 {
            base.put_pixel(i, 8, Rgb([10, 12, 14]));
            base.put_pixel(i, 39, Rgb([10, 12, 14]));
            base.put_pixel(8, i, Rgb([10, 12, 14]));
            base.put_pixel(39, i, Rgb([10, 12, 14]));
        }
        // Distinctive original text pixels in base vs translated pixels in top (shifted union region).
        for y in 14..22 {
            for x in 14..28 {
                base.put_pixel(x, y, Rgb([20, 30, 200]));
            }
        }
        for y in 20..32 {
            for x in 18..34 {
                top.put_pixel(x, y, Rgb([210, 40, 30]));
            }
        }

        // 1) Binary direct overlay guarantees strict pixel provenance (base or top only, zero interpolation).
        let mut soft_mask = GrayImage::new(w, h);
        for y in 14..32 {
            for x in 14..34 {
                // Intentionally include non-binary transition values around edges.
                let v = if x == 14 || y == 14 {
                    120
                } else if x == 33 || y == 31 {
                    128
                } else {
                    200
                };
                soft_mask.put_pixel(x, y, Luma([v]));
            }
        }
        let mut binary_mask = soft_mask;
        for a in binary_mask.iter_mut() {
            *a = if *a >= 128 { 255 } else { 0 };
        }
        let overlaid = blend_soft_alpha_exact(&base, &top, &binary_mask);
        for y in 0..h {
            for x in 0..w {
                let p = *overlaid.get_pixel(x, y);
                let b = *base.get_pixel(x, y);
                let t = *top.get_pixel(x, y);
                assert!(
                    p == b || p == t,
                    "pixel ({x},{y})={p:?} is neither base {b:?} nor top {t:?}"
                );
                if binary_mask.get_pixel(x, y)[0] == 0 {
                    assert_eq!(p, b, "unmasked pixel ({x},{y}) must remain original base");
                } else {
                    assert_eq!(p, t, "masked pixel ({x},{y}) must equal aligned top");
                }
            }
        }
        // Bubble border outside mask stays 100% original HD image.
        for i in 8..40 {
            assert_eq!(overlaid.get_pixel(i, 8), base.get_pixel(i, 8));
            assert_eq!(overlaid.get_pixel(8, i), base.get_pixel(8, i));
        }

        // 2) Under highres direct overlay, poor alignment (MAE > 32) flags warnings,
        // zeros the mask, bypasses Poisson blending, and preserves the original page 100%.
        let mismatched_top = RgbImage::from_pixel(w, h, Rgb([15, 20, 25]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
        cfg.mask.koharu_layout = true;
        cfg.output.blend_id = ids::BLEND_POISSON.to_string();

        let stub_mask = GrayImage::from_pixel(w, h, Luma([255]));
        let mut engine =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: stub_mask })));
        let res = engine
            .render_page(&base, &mismatched_top, &plan, &cfg, &RunContext::new())
            .expect("poor alignment highres render should succeed with warnings");

        let align_report = res
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report present");
        assert!(
            align_report
                .warning_codes
                .iter()
                .any(|c| c == WARN_ALIGN_NEEDS_REVIEW),
            "expected {WARN_ALIGN_NEEDS_REVIEW}, got {:?}",
            align_report.warning_codes
        );
        let seg_report = res
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report present");
        assert!(
            seg_report
                .warning_codes
                .iter()
                .any(|c| c == "overlay.poor_alignment"),
            "expected overlay.poor_alignment, got {:?}",
            seg_report.warning_codes
        );
        let out_mask = res.mask.expect("mask present");
        assert!(
            out_mask.as_raw().iter().all(|&v| v == 0),
            "poor alignment must zero out the overlay mask"
        );
        assert_eq!(
            res.flattened, base,
            "poor alignment must preserve 100% of original base image"
        );
    }
}
