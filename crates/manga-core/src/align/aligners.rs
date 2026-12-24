use super::*;
use super::quality::*;
use crate::ports::Aligner;
use std::time::Instant;

pub struct HomographyAligner {
    provider: Box<dyn CorrespondenceProvider>,
    thresholds: AlignQualityThresholds,
    allow_resize_fallback: bool,
}

impl HomographyAligner {
    pub fn new(
        provider: Box<dyn CorrespondenceProvider>,
        thresholds: AlignQualityThresholds,
        allow_resize_fallback: bool,
    ) -> Self {
        Self {
            provider,
            thresholds,
            allow_resize_fallback,
        }
    }
}

impl Aligner for HomographyAligner {
    fn id(&self) -> &str {
        ids::ALIGN_XFEAT_HOMOGRAPHY
    }

    fn align(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<AlignedPage, EngineError> {
        ctx.check_cancelled(PipelineStage::Align)?;
        let start = Instant::now();
        let corr = self.provider.find_correspondences(base, top, ctx)?;
        let total_matches = corr.pts_top.len().min(corr.pts_base.len());
        let mut metrics = AlignMetrics {
            keypoints_base: corr.kp_base_count,
            keypoints_top: corr.kp_top_count,
            matches: total_matches,
            inliers: 0,
            inlier_ratio: 0.0,
            median_reproj_error_px: None,
        };

        if total_matches < self.thresholds.min_matches {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                format!(
                    "匹配点不足 ({total_matches} < {})",
                    self.thresholds.min_matches
                ),
                self.allow_resize_fallback,
                corr.warnings,
            );
        }

        let Some((h_top_to_base, inlier_idx)) = ransac_homography(
            &corr.pts_top,
            &corr.pts_base,
            self.thresholds.ransac_iterations,
            self.thresholds.ransac_reproj_thresh_px,
        ) else {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                "RANSAC 单应矩阵求解失败（退化或无足够内点）".to_string(),
                self.allow_resize_fallback,
                corr.warnings,
            );
        };

        let inliers = inlier_idx.len();
        metrics.inliers = inliers;
        metrics.inlier_ratio = inliers as f32 / total_matches as f32;

        let check = evaluate_homography_quality(
            &h_top_to_base,
            &corr.pts_top,
            &corr.pts_base,
            &inlier_idx,
            top.dimensions(),
            base.dimensions(),
            &self.thresholds,
        );
        metrics.median_reproj_error_px = check.median_reproj_error_px.map(|v| v as f32);
        if let Some(p95) = check.p95_reproj_error_px {
            ctx.record_diagnostic(format!(
                "align.homography p95_reproj_error_px={p95:.3}, median={:.3}",
                check.median_reproj_error_px.unwrap_or(0.0)
            ));
        }

        if !check.passed {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                check.reasons.join("; "),
                self.allow_resize_fallback,
                corr.warnings,
            );
        }

        let (base_w, base_h) = base.dimensions();
        let mae_before = compute_mae_before(base, top);
        let max_disp_px =
            homography_max_displacement_px(&h_top_to_base, top.dimensions(), base.dimensions());
        let Some((warped, computed_alignment_metrics)) =
            warp_perspective(top, &h_top_to_base, base_w, base_h).map(|w| {
                let mae_after = sampled_g_mae(base, &w);
                let am = build_alignment_metrics(
                    self.id(),
                    mae_before,
                    mae_after,
                    &metrics,
                    check.p95_reproj_error_px.map(|v| v as f32),
                    max_disp_px,
                    None,
                );
                (w, am)
            })
        else {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                "单应矩阵逆变换奇异，无法采样".to_string(),
                self.allow_resize_fallback,
                corr.warnings,
            );
        };

        Ok(AlignedPage {
            image: warped,
            report: StageReport {
                page_id: empty_page_id(),
                stage: PipelineStage::Align,
                requested_algorithm: self.id().to_string(),
                actual_algorithm: self.id().to_string(),
                device: corr.device,
                elapsed_ms: start.elapsed().as_millis(),
                warning_codes: corr.warnings,
                fallback_reason: None,
                align_metrics: Some(metrics),
            alignment_metrics: Some(computed_alignment_metrics),
            details: None,
            },
        })
    }
}

pub struct TpsAligner {
    provider: Box<dyn CorrespondenceProvider>,
    thresholds: AlignQualityThresholds,
    allow_resize_fallback: bool,
}

impl TpsAligner {
    pub fn new(
        provider: Box<dyn CorrespondenceProvider>,
        thresholds: AlignQualityThresholds,
        allow_resize_fallback: bool,
    ) -> Self {
        Self {
            provider,
            thresholds,
            allow_resize_fallback,
        }
    }
}

impl Aligner for TpsAligner {
    fn id(&self) -> &str {
        ids::ALIGN_XFEAT_TPS
    }

    fn align(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<AlignedPage, EngineError> {
        ctx.check_cancelled(PipelineStage::Align)?;
        let start = Instant::now();
        let corr = self.provider.find_correspondences(base, top, ctx)?;
        let total_matches = corr.pts_top.len().min(corr.pts_base.len());
        let mut metrics = AlignMetrics {
            keypoints_base: corr.kp_base_count,
            keypoints_top: corr.kp_top_count,
            matches: total_matches,
            inliers: 0,
            inlier_ratio: 0.0,
            median_reproj_error_px: None,
        };

        if total_matches < self.thresholds.min_matches {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                format!(
                    "匹配点不足 ({total_matches} < {})",
                    self.thresholds.min_matches
                ),
                self.allow_resize_fallback,
                corr.warnings,
            );
        }

        let Some((_h_init, inlier_idx)) = ransac_homography(
            &corr.pts_top,
            &corr.pts_base,
            self.thresholds.ransac_iterations,
            self.thresholds.ransac_reproj_thresh_px,
        ) else {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                "TPS 前置 RANSAC 内点筛选失败".to_string(),
                self.allow_resize_fallback,
                corr.warnings,
            );
        };

        let inliers = inlier_idx.len();
        metrics.inliers = inliers;
        metrics.inlier_ratio = inliers as f32 / total_matches as f32;

        let sampled = subsample_uniform(&inlier_idx, self.thresholds.max_tps_control_points);
        let ctrl_base: Vec<[f64; 2]> = sampled.iter().map(|&i| corr.pts_base[i]).collect();
        let ctrl_top: Vec<[f64; 2]> = sampled.iter().map(|&i| corr.pts_top[i]).collect();

        let Some(tps_base_to_top) =
            TpsModel::fit(&ctrl_base, &ctrl_top, self.thresholds.tps_lambda)
        else {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                "TPS 线性方程组求解失败".to_string(),
                self.allow_resize_fallback,
                corr.warnings,
            );
        };

        let check = evaluate_tps_quality(
            &tps_base_to_top,
            &corr.pts_top,
            &corr.pts_base,
            &inlier_idx,
            top.dimensions(),
            base.dimensions(),
            &self.thresholds,
        );
        metrics.median_reproj_error_px = check.median_reproj_error_px.map(|v| v as f32);
        if let Some(p95) = check.p95_reproj_error_px {
            ctx.record_diagnostic(format!(
                "align.tps p95_reproj_error_px={p95:.3}, median={:.3}",
                check.median_reproj_error_px.unwrap_or(0.0)
            ));
        }

        if !check.passed {
            return build_fallback_or_err(
                self.id(),
                base,
                top,
                &corr.device,
                start.elapsed().as_millis(),
                metrics,
                check.reasons.join("; "),
                self.allow_resize_fallback,
                corr.warnings,
            );
        }

        let (base_w, base_h) = base.dimensions();
        let warped = warp_tps(
            top,
            &tps_base_to_top,
            base_w,
            base_h,
            self.thresholds.tps_grid_step,
        );
        let mae_before = compute_mae_before(base, top);
        let mae_after = sampled_g_mae(base, &warped);
        let max_disp_px =
            tps_max_displacement_px(&tps_base_to_top, base.dimensions(), top.dimensions());
        let computed_alignment_metrics = build_alignment_metrics(
            self.id(),
            mae_before,
            mae_after,
            &metrics,
            check.p95_reproj_error_px.map(|v| v as f32),
            max_disp_px,
            None,
        );

        Ok(AlignedPage {
            image: warped,
            report: StageReport {
                page_id: empty_page_id(),
                stage: PipelineStage::Align,
                requested_algorithm: self.id().to_string(),
                actual_algorithm: self.id().to_string(),
                device: corr.device,
                elapsed_ms: start.elapsed().as_millis(),
                warning_codes: corr.warnings,
                fallback_reason: None,
                align_metrics: Some(metrics),
            alignment_metrics: Some(computed_alignment_metrics),
            details: None,
            },
        })
    }
}
