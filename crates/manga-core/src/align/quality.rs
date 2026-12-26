use super::*;

pub fn evaluate_homography_quality(
    h_top_to_base: &Matrix3<f64>,
    pts_top: &[[f64; 2]],
    pts_base: &[[f64; 2]],
    inlier_idx: &[usize],
    top_dim: (u32, u32),
    base_dim: (u32, u32),
    thresholds: &AlignQualityThresholds,
) -> AlignQualityCheck {
    let mut reasons = Vec::new();
    let total_matches = pts_top.len().min(pts_base.len());
    let inliers = inlier_idx.len();

    if total_matches < thresholds.min_matches {
        reasons.push(format!(
            "匹配点不足 ({total_matches} < {})",
            thresholds.min_matches
        ));
    }
    if inliers < thresholds.min_inliers {
        reasons.push(format!(
            "内点数不足 ({inliers} < {})",
            thresholds.min_inliers
        ));
    }
    let inlier_ratio = if total_matches > 0 {
        inliers as f32 / total_matches as f32
    } else {
        0.0
    };
    if total_matches > 0 && inlier_ratio < thresholds.min_inlier_ratio {
        reasons.push(format!(
            "内点率过低 ({inlier_ratio:.2} < {:.2})",
            thresholds.min_inlier_ratio
        ));
    }

    // Degeneracy / collinearity check on inlier point distributions.
    let in_top: Vec<[f64; 2]> = inlier_idx.iter().map(|&i| pts_top[i]).collect();
    let in_base: Vec<[f64; 2]> = inlier_idx.iter().map(|&i| pts_base[i]).collect();
    let eig_top = covariance_eigen_ratio(&in_top).unwrap_or(0.0);
    let eig_base = covariance_eigen_ratio(&in_base).unwrap_or(0.0);
    let eigen_ratio = eig_top.min(eig_base);
    if inliers >= 3 && eigen_ratio < thresholds.min_eigen_ratio {
        reasons.push(format!(
            "内点分布退化/共线 (特征值比 {eigen_ratio:.5} < {:.5})",
            thresholds.min_eigen_ratio
        ));
    }

    // Reprojection error check in base coordinate space (`top -> base`).
    let mut errors = Vec::with_capacity(inliers);
    for &i in inlier_idx {
        if let Some(proj) = apply_homography(h_top_to_base, pts_top[i]) {
            if proj[0].is_finite() && proj[1].is_finite() {
                let dx = proj[0] - pts_base[i][0];
                let dy = proj[1] - pts_base[i][1];
                errors.push((dx * dx + dy * dy).sqrt());
            }
        }
    }
    let (median_reproj_error_px, p95_reproj_error_px) = median_and_p95(&mut errors);
    match median_reproj_error_px {
        Some(med) if med > thresholds.max_median_reproj_error_px => {
            reasons.push(format!(
                "中位重投影误差过高 ({med:.2}px > {:.2}px)",
                thresholds.max_median_reproj_error_px
            ));
        }
        None if inliers > 0 => {
            reasons.push("重投影结果无效（非有限值或奇异投影）".to_string());
        }
        _ => {}
    }

    // Corner mapping: area ratio, orientation preservation (no flip), and overlap ratio.
    let (tw, th) = (top_dim.0 as f64, top_dim.1 as f64);
    let (bw, bh) = (base_dim.0 as f64, base_dim.1 as f64);
    let base_area = bw * bh;
    let corners_top = [[0.0, 0.0], [tw, 0.0], [tw, th], [0.0, th]];

    let mut mapped_corners = Vec::with_capacity(4);
    let mut all_valid = base_area > 0.0 && tw > 0.0 && th > 0.0;
    for &c in &corners_top {
        if let Some(mc) = apply_homography(h_top_to_base, c) {
            if mc[0].is_finite() && mc[1].is_finite() {
                mapped_corners.push(mc);
            } else {
                all_valid = false;
            }
        } else {
            all_valid = false;
        }
    }

    let mut orientation_preserved = false;
    let mut area_ratio = None;
    let mut overlap_ratio = None;

    if all_valid && mapped_corners.len() == 4 {
        let signed_area = polygon_signed_area(&mapped_corners);
        orientation_preserved = signed_area > 0.0;
        if !orientation_preserved {
            reasons.push("变换发生翻转或面积为零（负向朝向）".to_string());
        }
        let ratio = signed_area.abs() / base_area;
        area_ratio = Some(ratio);
        if ratio < thresholds.min_area_ratio || ratio > thresholds.max_area_ratio {
            reasons.push(format!(
                "极端缩放/拉伸 (面积比 {ratio:.3} 超出 [{:.2}, {:.2}])",
                thresholds.min_area_ratio, thresholds.max_area_ratio
            ));
        }

        let ccw = ensure_ccw(&mapped_corners);
        let clipped = clip_polygon_to_rect(&ccw, bw, bh);
        let overlap = polygon_signed_area(&clipped).abs() / base_area;
        overlap_ratio = Some(overlap);
        if overlap < thresholds.min_overlap_ratio {
            reasons.push(format!(
                "与底图重叠覆盖率过低 ({overlap:.3} < {:.2})",
                thresholds.min_overlap_ratio
            ));
        }
    } else {
        reasons.push("角点映射失败（矩阵奇异或图像尺寸无效）".to_string());
    }

    AlignQualityCheck {
        passed: reasons.is_empty(),
        reasons,
        median_reproj_error_px,
        p95_reproj_error_px,
        area_ratio,
        overlap_ratio,
        eigen_ratio: Some(eigen_ratio),
        orientation_preserved,
    }
}

/// Evaluates regularized inverse TPS alignment quality (`base -> top` inverse warp).
pub fn evaluate_tps_quality(
    tps_base_to_top: &TpsModel,
    pts_top: &[[f64; 2]],
    pts_base: &[[f64; 2]],
    inlier_idx: &[usize],
    top_dim: (u32, u32),
    base_dim: (u32, u32),
    thresholds: &AlignQualityThresholds,
) -> AlignQualityCheck {
    let mut reasons = Vec::new();
    let total_matches = pts_top.len().min(pts_base.len());
    let inliers = inlier_idx.len();

    if total_matches < thresholds.min_matches {
        reasons.push(format!(
            "匹配点不足 ({total_matches} < {})",
            thresholds.min_matches
        ));
    }
    if inliers < thresholds.min_inliers {
        reasons.push(format!(
            "内点数不足 ({inliers} < {})",
            thresholds.min_inliers
        ));
    }
    let inlier_ratio = if total_matches > 0 {
        inliers as f32 / total_matches as f32
    } else {
        0.0
    };
    if total_matches > 0 && inlier_ratio < thresholds.min_inlier_ratio {
        reasons.push(format!(
            "内点率过低 ({inlier_ratio:.2} < {:.2})",
            thresholds.min_inlier_ratio
        ));
    }

    let in_top: Vec<[f64; 2]> = inlier_idx.iter().map(|&i| pts_top[i]).collect();
    let in_base: Vec<[f64; 2]> = inlier_idx.iter().map(|&i| pts_base[i]).collect();
    let eigen_ratio = covariance_eigen_ratio(&in_top)
        .unwrap_or(0.0)
        .min(covariance_eigen_ratio(&in_base).unwrap_or(0.0));
    if inliers >= 3 && eigen_ratio < thresholds.min_eigen_ratio {
        reasons.push(format!(
            "内点分布退化/共线 (特征值比 {eigen_ratio:.5} < {:.5})",
            thresholds.min_eigen_ratio
        ));
    }

    let mut errors = Vec::with_capacity(inliers);
    for &i in inlier_idx {
        let proj = tps_base_to_top.eval(pts_base[i]);
        if proj[0].is_finite() && proj[1].is_finite() {
            let dx = proj[0] - pts_top[i][0];
            let dy = proj[1] - pts_top[i][1];
            errors.push((dx * dx + dy * dy).sqrt());
        }
    }
    let (median_reproj_error_px, p95_reproj_error_px) = median_and_p95(&mut errors);
    match median_reproj_error_px {
        Some(med) if med > thresholds.max_median_reproj_error_px => {
            reasons.push(format!(
                "TPS 中位重投影误差过高 ({med:.2}px > {:.2}px)",
                thresholds.max_median_reproj_error_px
            ));
        }
        None if inliers > 0 => {
            reasons.push("TPS 逆向映射结果无效（非有限值）".to_string());
        }
        _ => {}
    }

    // Check inverse-mapped `base` corners in `top` space.
    let (tw, th) = (top_dim.0 as f64, top_dim.1 as f64);
    let (bw, bh) = (base_dim.0 as f64, base_dim.1 as f64);
    let top_area = tw * th;
    let corners_base = [[0.0, 0.0], [bw, 0.0], [bw, bh], [0.0, bh]];
    let mapped_corners: Vec<[f64; 2]> = corners_base
        .iter()
        .map(|&c| tps_base_to_top.eval(c))
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();

    let mut orientation_preserved = false;
    let mut area_ratio = None;
    let mut overlap_ratio = None;

    if top_area > 0.0 && mapped_corners.len() == 4 {
        let signed_area = polygon_signed_area(&mapped_corners);
        orientation_preserved = signed_area > 0.0;
        if !orientation_preserved {
            reasons.push("TPS 变换发生翻转或面积为零（负向朝向）".to_string());
        }
        let ratio = signed_area.abs() / top_area;
        area_ratio = Some(ratio);
        if ratio < thresholds.min_area_ratio || ratio > thresholds.max_area_ratio {
            reasons.push(format!(
                "TPS 极端缩放/拉伸 (面积比 {ratio:.3} 超出 [{:.2}, {:.2}])",
                thresholds.min_area_ratio, thresholds.max_area_ratio
            ));
        }
        let ccw = ensure_ccw(&mapped_corners);
        let clipped = clip_polygon_to_rect(&ccw, tw, th);
        let overlap = polygon_signed_area(&clipped).abs() / top_area;
        overlap_ratio = Some(overlap);
        if overlap < thresholds.min_overlap_ratio {
            reasons.push(format!(
                "TPS 与候选图重叠覆盖率过低 ({overlap:.3} < {:.2})",
                thresholds.min_overlap_ratio
            ));
        }
    } else {
        reasons.push("TPS 角点映射失败".to_string());
    }

    AlignQualityCheck {
        passed: reasons.is_empty(),
        reasons,
        median_reproj_error_px,
        p95_reproj_error_px,
        area_ratio,
        overlap_ratio,
        eigen_ratio: Some(eigen_ratio),
        orientation_preserved,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_fallback_or_err(
    requested_algorithm: &str,
    base: &RgbImage,
    top: &RgbImage,
    device: &str,
    elapsed_ms: u128,
    metrics: AlignMetrics,
    reason: String,
    allow_resize_fallback: bool,
    extra_warnings: Vec<String>,
) -> Result<AlignedPage, EngineError> {
    if !allow_resize_fallback {
        return Err(EngineError::new(
            PipelineStage::Align,
            ErrorCode::AlignmentFailed,
            format!("对齐质量检查未通过 ({requested_algorithm}): {reason}"),
        ));
    }

    let resized = direct_resize_centered(base, top).map_err(|e| {
        EngineError::new(
            PipelineStage::Align,
            ErrorCode::AlignmentFailed,
            format!("回退 DirectResize 失败: {e}"),
        )
        .with_source(e.to_string())
    })?;

    let mut warning_codes = extra_warnings;
    warning_codes.push("align_fallback_to_resize".to_string());
    warning_codes.push("needs_review".to_string());

    let mae_before = compute_mae_before(base, top);
    let mae_after = sampled_g_mae(base, &resized);
    let computed_alignment_metrics = build_alignment_metrics(
        ids::ALIGN_DIRECT_RESIZE,
        mae_before,
        mae_after,
        &metrics,
        None,
        None,
        Some(&reason),
    );

    Ok(AlignedPage {
        image: resized,
        report: StageReport {
            page_id: empty_page_id(),
            stage: PipelineStage::Align,
            requested_algorithm: requested_algorithm.to_string(),
            actual_algorithm: ids::ALIGN_DIRECT_RESIZE.to_string(),
            device: device.to_string(),
            elapsed_ms,
            warning_codes,
            fallback_reason: Some(reason),
            align_metrics: Some(metrics),
            alignment_metrics: Some(computed_alignment_metrics),
            details: None,
        },
    })
}

// ---------------------------------------------------------------------------
pub(super) fn sampled_g_mae(base: &RgbImage, candidate: &RgbImage) -> f32 {
    if base.dimensions() != candidate.dimensions() {
        return 255.0;
    }
    let count = (base.len() / 3).div_ceil(13).max(1) as f64;
    let sum: u64 = base
        .pixels()
        .zip(candidate.pixels())
        .step_by(13)
        .map(|(a, b)| a[1].abs_diff(b[1]) as u64)
        .sum();
    (sum as f64 / count) as f32
}

pub(super) fn compute_mae_before(base: &RgbImage, top: &RgbImage) -> f32 {
    if base.dimensions() == top.dimensions() {
        sampled_g_mae(base, top)
    } else {
        direct_resize_centered(base, top)
            .map(|resized| sampled_g_mae(base, &resized))
            .unwrap_or(0.0)
    }
}

pub(super) fn homography_max_displacement_px(
    h_top_to_base: &Matrix3<f64>,
    top_dims: (u32, u32),
    base_dims: (u32, u32),
) -> Option<f32> {
    let (tw, th) = (top_dims.0 as f64, top_dims.1 as f64);
    let (bw, bh) = (base_dims.0 as f64, base_dims.1 as f64);
    if tw <= 1.0 || th <= 1.0 || bw <= 1.0 || bh <= 1.0 {
        return None;
    }
    let mut max_disp = 0.0f64;
    for gy in 0..=4 {
        for gx in 0..=4 {
            let u = gx as f64 / 4.0;
            let v = gy as f64 / 4.0;
            let tx = u * (tw - 1.0);
            let ty = v * (th - 1.0);
            let [bx, by] = apply_homography(h_top_to_base, [tx, ty])?;
            let ref_x = u * (bw - 1.0);
            let ref_y = v * (bh - 1.0);
            let disp = ((bx - ref_x).powi(2) + (by - ref_y).powi(2)).sqrt();
            if disp.is_finite() && disp > max_disp {
                max_disp = disp;
            }
        }
    }
    Some(max_disp as f32)
}

pub(super) fn tps_max_displacement_px(
    tps_base_to_top: &TpsModel,
    base_dims: (u32, u32),
    top_dims: (u32, u32),
) -> Option<f32> {
    let (bw, bh) = (base_dims.0 as f64, base_dims.1 as f64);
    let (tw, th) = (top_dims.0 as f64, top_dims.1 as f64);
    if tw <= 1.0 || th <= 1.0 || bw <= 1.0 || bh <= 1.0 {
        return None;
    }
    let sx = (bw - 1.0) / (tw - 1.0);
    let sy = (bh - 1.0) / (th - 1.0);
    let mut max_disp = 0.0f64;
    for gy in 0..=4 {
        for gx in 0..=4 {
            let bx = (gx as f64 / 4.0) * (bw - 1.0);
            let by = (gy as f64 / 4.0) * (bh - 1.0);
            let [tx, ty] = tps_base_to_top.eval([bx, by]);
            let disp = ((tx * sx - bx).powi(2) + (ty * sy - by).powi(2)).sqrt();
            if disp.is_finite() && disp > max_disp {
                max_disp = disp;
            }
        }
    }
    Some(max_disp as f32)
}

pub(super) fn build_alignment_metrics(
    mode_used: &str,
    mae_before: f32,
    mae_after: f32,
    metrics: &AlignMetrics,
    p95_reproj_error_px: Option<f32>,
    max_displacement_px: Option<f32>,
    fallback_reason: Option<&str>,
) -> AlignmentMetrics {
    build_alignment_metrics_with_threshold(
        mode_used,
        mae_before,
        mae_after,
        metrics,
        p95_reproj_error_px,
        max_displacement_px,
        fallback_reason,
        28.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_alignment_metrics_with_threshold(
    mode_used: &str,
    mae_before: f32,
    mae_after: f32,
    metrics: &AlignMetrics,
    p95_reproj_error_px: Option<f32>,
    max_displacement_px: Option<f32>,
    fallback_reason: Option<&str>,
    mae_review_threshold: f64,
) -> AlignmentMetrics {
    let mut reasons = Vec::new();
    let mae_after_f64 = f64::from(mae_after);
    let quality_grade = if mae_after_f64 > 32.0 {
        reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过硬上限 32.0"));
        if let Some(fb) = fallback_reason {
            reasons.push(fb.to_string());
        }
        AlignmentQualityGrade::Poor
    } else if mae_after_f64 > mae_review_threshold || fallback_reason.is_some() {
        if mae_after_f64 > mae_review_threshold {
            reasons.push(format!(
                "对齐后 MAE ({mae_after:.2}) 超过复核阈值 {mae_review_threshold:.2}"
            ));
        }
        if let Some(fb) = fallback_reason {
            reasons.push(fb.to_string());
        }
        AlignmentQualityGrade::Warning
    } else {
        AlignmentQualityGrade::Good
    };

    AlignmentMetrics {
        mode_used: mode_used.to_string(),
        mae_before: Some(mae_before),
        mae_after,
        inliers: Some(metrics.inliers),
        total_matches: Some(metrics.matches),
        inlier_ratio: Some(metrics.inlier_ratio),
        median_reproj_error_px: metrics.median_reproj_error_px,
        p95_reproj_error_px,
        max_displacement_px,
        quality_grade,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_alignment_metrics_with_threshold_respects_custom_threshold() {
        let metrics = AlignMetrics {
            keypoints_base: 100,
            keypoints_top: 100,
            matches: 50,
            inliers: 40,
            inlier_ratio: 0.8,
            median_reproj_error_px: Some(1.2),
        };
        let default_am =
            build_alignment_metrics("align.xfeat_homography", 30.0, 20.0, &metrics, None, None, None);
        assert_eq!(default_am.quality_grade, AlignmentQualityGrade::Good);
        assert!(default_am.reasons.is_empty());

        let strict_am = build_alignment_metrics_with_threshold(
            "align.xfeat_homography",
            30.0,
            20.0,
            &metrics,
            None,
            None,
            None,
            15.0,
        );
        assert_eq!(strict_am.quality_grade, AlignmentQualityGrade::Warning);
        assert_eq!(strict_am.reasons.len(), 1);
    }
}

// Real `ports::Aligner` implementations (T07)
// ---------------------------------------------------------------------------

