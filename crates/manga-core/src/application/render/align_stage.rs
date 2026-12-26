use crate::domain::{
    ids, AlignmentMetrics, AlignmentQualityGrade, ConfigV2, EngineError, ErrorCode, PageId,
    PipelineStage, StageReport, WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW,
};
use crate::nonrigid::NonRigidRefineResult;
use crate::ports::{Aligner, RunContext};
use image::{GrayImage, RgbImage};

use super::{append_detail, DirectResizeAligner};

pub(super) struct AlignStageOutput {
    pub processed_top: RgbImage,
    pub extra_ink: Option<GrayImage>,
    pub poor_alignment: bool,
    pub report: StageReport,
}

fn classify_alignment_grade(
    mae_after: f32,
    review_threshold: f32,
    has_fallback: bool,
) -> (AlignmentQualityGrade, bool, bool) {
    let hard_poor = mae_after > 32.0;
    let over_threshold = mae_after > review_threshold;
    let grade = if hard_poor {
        AlignmentQualityGrade::Poor
    } else if over_threshold || has_fallback {
        AlignmentQualityGrade::Warning
    } else {
        AlignmentQualityGrade::Good
    };
    (grade, hard_poor, over_threshold)
}

fn try_nonrigid_refine(
    base: &RgbImage,
    processed_top: &mut RgbImage,
    details: &mut Option<String>,
) -> Option<NonRigidRefineResult> {
    let nr = crate::nonrigid::refine_local_mesh(base, processed_top)?;
    *processed_top = nr.image.clone();
    append_detail(details, "+nonrigid_mesh");
    Some(nr)
}

fn nonrigid_reason(nr: &NonRigidRefineResult) -> String {
    format!(
        "局部网格配准改善 MAE {:.2} -> {:.2} (valid_nodes={}/{}, max_disp={:.2}px)",
        nr.mae_before, nr.mae_after, nr.valid_nodes, nr.total_nodes, nr.max_local_disp_px
    )
}

pub(super) fn align_and_refine_stage(
    aligner: &mut dyn Aligner,
    base: &RgbImage,
    top: &RgbImage,
    page_id: &PageId,
    no_mask: bool,
    config: &ConfigV2,
    ctx: &RunContext,
) -> Result<AlignStageOutput, EngineError> {
    ctx.check_cancelled(PipelineStage::Align)?;
    let base_dim = base.dimensions();
    let mut aligned = aligner.align(base, top, ctx).map_err(|mut e| {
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
    let mut poor_alignment = false;
    let prev_metrics = aligned.report.alignment_metrics.clone();

    let uses_patch_reg = !no_mask
        && matches!(
            config.mask.model_id.as_str(),
            ids::MASK_BUBBLE_UNET | ids::MASK_COMIC_TEXT_DETECTOR | ids::MASK_HYBRID_TEXT_BUBBLE
        );

    if uses_patch_reg {
        let mae = |im: &RgbImage| {
            base.pixels()
                .zip(im.pixels())
                .step_by(13)
                .map(|(a, b)| a[1].abs_diff(b[1]) as u64)
                .sum::<u64>() as f64
                / (base.len() / 3).div_ceil(13).max(1) as f64
        };
        let mae_initial = mae(&processed_top) as f32;
        let mut patch_res: Option<crate::registration::PatchRegistrationResult> = None;

        if config.align.algorithm_id == ids::ALIGN_DIRECT_RESIZE
            || aligned.report.fallback_reason.is_some()
        {
            if let Some(res) = crate::registration::register_with_metrics(base, &processed_top) {
                processed_top = res.image.clone();
                aligned.report.actual_algorithm.push_str("+patch_homography");
                patch_res = Some(res);
            }
        }

        if config.align.algorithm_id != ids::ALIGN_DIRECT_RESIZE && mae(&processed_top) > 20. {
            let candidate = DirectResizeAligner.align(base, top, ctx)?.image;
            let alt_res = crate::registration::register_with_metrics(base, &candidate);
            let alternative = alt_res.as_ref().map(|r| r.image.clone()).unwrap_or(candidate);
            if mae(&alternative) + 2. < mae(&processed_top) {
                processed_top = alternative;
                aligned.report.actual_algorithm = "resize+patch_check".into();
                aligned.report.fallback_reason =
                    Some("XFeat 校正误差偏高，已改用局部配准".into());
                if alt_res.is_some() {
                    patch_res = alt_res;
                }
            }
        }

        let nonrigid_res = if config.align.enable_nonrigid_refine
            && mae(&processed_top) as f32 <= 32.0
        {
            try_nonrigid_refine(base, &mut processed_top, &mut aligned.report.details)
        } else {
            None
        };

        let mae_after = nonrigid_res
            .as_ref()
            .map(|nr| nr.mae_after)
            .unwrap_or_else(|| mae(&processed_top) as f32);
        let review_threshold = config.align.align_review_mae_threshold;
        let (quality_grade, hard_poor, over_threshold) = classify_alignment_grade(
            mae_after,
            review_threshold,
            aligned.report.fallback_reason.is_some(),
        );
        poor_alignment = hard_poor;

        let mut reasons = Vec::new();
        if hard_poor {
            reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过硬上限 32.0"));
        } else if over_threshold || aligned.report.fallback_reason.is_some() {
            if over_threshold {
                reasons.push(format!(
                    "对齐后 MAE ({mae_after:.2}) 超过复核阈值 {review_threshold:.2}"
                ));
            }
            if let Some(ref fb) = aligned.report.fallback_reason {
                reasons.push(fb.clone());
            }
        }
        if let Some(ref nr) = nonrigid_res {
            reasons.push(nonrigid_reason(nr));
        }

        let existing_am = aligned.report.align_metrics.as_ref();
        let inliers = patch_res
            .as_ref()
            .map(|r| r.inliers)
            .or_else(|| prev_metrics.as_ref().and_then(|m| m.inliers))
            .or_else(|| existing_am.map(|m| m.inliers));
        let total_matches = patch_res
            .as_ref()
            .map(|r| r.total_patches)
            .or_else(|| prev_metrics.as_ref().and_then(|m| m.total_matches))
            .or_else(|| existing_am.map(|m| m.matches));
        let inlier_ratio = patch_res
            .as_ref()
            .map(|r| {
                if r.total_patches == 0 {
                    0.0
                } else {
                    r.inliers as f32 / r.total_patches as f32
                }
            })
            .or_else(|| prev_metrics.as_ref().and_then(|m| m.inlier_ratio))
            .or_else(|| existing_am.map(|m| m.inlier_ratio));

        aligned.report.alignment_metrics = Some(AlignmentMetrics {
            mode_used: aligned.report.actual_algorithm.clone(),
            mae_before: patch_res
                .as_ref()
                .map(|r| r.mae_before)
                .or_else(|| prev_metrics.as_ref().and_then(|m| m.mae_before))
                .or_else(|| nonrigid_res.as_ref().map(|nr| nr.mae_before))
                .or(Some(mae_initial)),
            mae_after,
            inliers,
            total_matches,
            inlier_ratio,
            median_reproj_error_px: prev_metrics
                .as_ref()
                .and_then(|m| m.median_reproj_error_px)
                .or_else(|| existing_am.and_then(|m| m.median_reproj_error_px)),
            p95_reproj_error_px: prev_metrics.as_ref().and_then(|m| m.p95_reproj_error_px),
            max_displacement_px: match (
                patch_res
                    .as_ref()
                    .map(|r| r.max_delta_px)
                    .or_else(|| prev_metrics.as_ref().and_then(|m| m.max_displacement_px)),
                nonrigid_res.as_ref(),
            ) {
                (Some(a), Some(nr)) => Some(a.max(nr.max_local_disp_px)),
                (None, Some(nr)) => Some(nr.max_local_disp_px),
                (other, None) => other,
            },
            quality_grade,
            reasons,
        });

        if aligned.report.fallback_reason.is_some()
            && !aligned
                .report
                .warning_codes
                .iter()
                .any(|w| w == WARN_ALIGN_FALLBACK)
        {
            aligned
                .report
                .warning_codes
                .push(WARN_ALIGN_FALLBACK.to_string());
        }
        if over_threshold || hard_poor || aligned.report.fallback_reason.is_some() {
            if !aligned
                .report
                .warning_codes
                .iter()
                .any(|w| w == WARN_ALIGN_NEEDS_REVIEW)
            {
                aligned
                    .report
                    .warning_codes
                    .push(WARN_ALIGN_NEEDS_REVIEW.to_string());
            }
            aligned.report.warning_codes.push("对齐需复核".into());
        }
        if config.mask.extract_non_white_text_alpha && !poor_alignment {
            extra_ink = crate::registration::changed_ink(base, &processed_top);
        }
    } else if !no_mask && !poor_alignment && config.align.enable_nonrigid_refine {
        let pre_poor = prev_metrics
            .as_ref()
            .map(|m| m.quality_grade == AlignmentQualityGrade::Poor)
            .unwrap_or(false);
        if !pre_poor {
            if let Some(nr) =
                try_nonrigid_refine(base, &mut processed_top, &mut aligned.report.details)
            {
                let (quality_grade, _, _) = classify_alignment_grade(
                    nr.mae_after,
                    config.align.align_review_mae_threshold,
                    aligned.report.fallback_reason.is_some(),
                );
                let mut am = aligned
                    .report
                    .alignment_metrics
                    .take()
                    .unwrap_or(AlignmentMetrics {
                        mode_used: aligned.report.actual_algorithm.clone(),
                        mae_before: Some(nr.mae_before),
                        mae_after: nr.mae_after,
                        inliers: aligned.report.align_metrics.as_ref().map(|m| m.inliers),
                        total_matches: aligned.report.align_metrics.as_ref().map(|m| m.matches),
                        inlier_ratio: aligned.report.align_metrics.as_ref().map(|m| m.inlier_ratio),
                        median_reproj_error_px: aligned
                            .report
                            .align_metrics
                            .as_ref()
                            .and_then(|m| m.median_reproj_error_px),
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
                am.reasons.push(nonrigid_reason(&nr));
                aligned.report.alignment_metrics = Some(am);
            }
        }
    }

    Ok(AlignStageOutput {
        processed_top,
        extra_ink,
        poor_alignment,
        report: aligned.report,
    })
}
