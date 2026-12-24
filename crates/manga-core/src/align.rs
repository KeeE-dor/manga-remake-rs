use crate::adapters::onnx::ManagedSession;
use crate::config::AlignMode;
use crate::domain::{
    ids, AlignMetrics, AlignmentMetrics, AlignmentQualityGrade, EngineError, ErrorCode, PageId,
    PipelineStage, StageReport,
};
use crate::ort_session::CoreError;
use crate::ports::{AlignedPage, Aligner, RunContext};
use crate::split::CropRegion;
use fast_image_resize::images::Image;
use fast_image_resize::{PixelType, Resizer};
use image::{Rgb, RgbImage};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const DEFAULT_RANSAC_ITERS: usize = 1000;
const DEFAULT_REPROJ_THRESH: f64 = 5.0;
const MIN_INLIERS: usize = 16;
const MIN_INLIER_RATIO: f32 = 0.35;
const LOWE_RATIO_DEFAULT: f32 = 0.80;
const MAX_TPS_CONTROL_POINTS: usize = 64;
const TPS_LAMBDA: f64 = 1e-3;
const TPS_GRID_STEP: u32 = 16;

// ---------------------------------------------------------------------------
// Decoupled feature extraction & correspondence interfaces (T07)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct KeypointSet {
    pub keypoints: Vec<[f32; 2]>,
    pub descriptors: Vec<Vec<f32>>,
}

pub trait KeypointExtractor: Send {
    fn id(&self) -> &str;
    fn extract(&mut self, img: &RgbImage, ctx: &RunContext) -> Result<KeypointSet, EngineError>;
}

#[derive(Debug, Clone, Default)]
pub struct CorrespondenceResult {
    pub kp_base_count: usize,
    pub kp_top_count: usize,
    pub pts_top: Vec<[f64; 2]>,
    pub pts_base: Vec<[f64; 2]>,
    pub device: String,
    pub warnings: Vec<String>,
}

pub trait CorrespondenceProvider: Send {
    fn id(&self) -> &str;
    fn find_correspondences(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<CorrespondenceResult, EngineError>;
}

/// ONNX-backed XFeat keypoint extractor wired to `ManagedSession`.
/// Only usable when a verified `models/xfeat_backbone.onnx` session is supplied.
pub struct XFeatOnnxExtractor {
    id: String,
    session: Arc<Mutex<ManagedSession>>,
}

impl XFeatOnnxExtractor {
    pub fn new(session: Arc<Mutex<ManagedSession>>) -> Self {
        Self {
            id: "extractor.xfeat_onnx".to_string(),
            session,
        }
    }

    pub fn actual_device_name(&self) -> String {
        self.session
            .lock()
            .map(|g| g.actual_device.as_str().to_lowercase())
            .unwrap_or_else(|_| "unknown".to_string())
    }
}

impl KeypointExtractor for XFeatOnnxExtractor {
    fn id(&self) -> &str {
        &self.id
    }

    fn extract(&mut self, img: &RgbImage, ctx: &RunContext) -> Result<KeypointSet, EngineError> {
        ctx.check_cancelled(PipelineStage::Align)?;
        let managed = self.session.lock().map_err(|e| {
            EngineError::new(
                PipelineStage::Align,
                ErrorCode::Other,
                format!("锁定 XFeat 托管会话失败: {e}"),
            )
        })?;
        if let Some(ref warn) = managed.device_warning {
            ctx.record_diagnostic(warn.clone());
        }
        let mut ort_guard = managed.session.lock().map_err(|e| {
            EngineError::new(
                PipelineStage::Align,
                ErrorCode::Other,
                format!("锁定 XFeat ORT 会话失败: {e}"),
            )
        })?;
        let (kps, descs) = extract_xfeat(img, &mut ort_guard).map_err(|e| {
            EngineError::new(
                PipelineStage::Align,
                ErrorCode::AlignmentFailed,
                format!("XFeat 特征提取失败: {e}"),
            )
            .with_source(e.to_string())
        })?;
        Ok(KeypointSet {
            keypoints: kps.into_iter().map(|[x, y]| [x as f32, y as f32]).collect(),
            descriptors: descs,
        })
    }
}

/// Adapts any `KeypointExtractor` into a `CorrespondenceProvider` using MNN + Lowe's ratio test.
/// Direction is strictly **candidate `top` -> reference `base`**.
pub struct ExtractorCorrespondenceProvider {
    extractor: Box<dyn KeypointExtractor>,
    ratio_threshold: f32,
    device: String,
}

impl ExtractorCorrespondenceProvider {
    pub fn new(extractor: Box<dyn KeypointExtractor>, ratio_threshold: f32) -> Self {
        Self {
            extractor,
            ratio_threshold,
            device: "cpu".to_string(),
        }
    }

    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }
}

impl CorrespondenceProvider for ExtractorCorrespondenceProvider {
    fn id(&self) -> &str {
        self.extractor.id()
    }

    fn find_correspondences(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        ctx: &RunContext,
    ) -> Result<CorrespondenceResult, EngineError> {
        ctx.check_cancelled(PipelineStage::Align)?;
        let kp_top = self.extractor.extract(top, ctx)?;
        ctx.check_cancelled(PipelineStage::Align)?;
        let kp_base = self.extractor.extract(base, ctx)?;

        let matches =
            match_descriptors_mnn(&kp_top.descriptors, &kp_base.descriptors, self.ratio_threshold);
        let mut pts_top = Vec::with_capacity(matches.len());
        let mut pts_base = Vec::with_capacity(matches.len());
        for (i_top, j_base) in matches {
            let pt = kp_top.keypoints[i_top];
            let pb = kp_base.keypoints[j_base];
            pts_top.push([pt[0] as f64, pt[1] as f64]);
            pts_base.push([pb[0] as f64, pb[1] as f64]);
        }

        Ok(CorrespondenceResult {
            kp_base_count: kp_base.keypoints.len(),
            kp_top_count: kp_top.keypoints.len(),
            pts_top,
            pts_base,
            device: self.device.clone(),
            warnings: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// Quality gate thresholds & checks (T07)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AlignQualityThresholds {
    pub min_matches: usize,
    pub min_inliers: usize,
    pub min_inlier_ratio: f32,
    pub max_median_reproj_error_px: f64,
    pub ransac_iterations: usize,
    pub ransac_reproj_thresh_px: f64,
    pub min_area_ratio: f64,
    pub max_area_ratio: f64,
    pub min_overlap_ratio: f64,
    pub min_eigen_ratio: f64,
    pub tps_lambda: f64,
    pub tps_grid_step: u32,
    pub max_tps_control_points: usize,
}

impl Default for AlignQualityThresholds {
    fn default() -> Self {
        Self {
            min_matches: MIN_INLIERS,
            min_inliers: MIN_INLIERS,
            min_inlier_ratio: MIN_INLIER_RATIO,
            max_median_reproj_error_px: DEFAULT_REPROJ_THRESH,
            ransac_iterations: DEFAULT_RANSAC_ITERS,
            ransac_reproj_thresh_px: DEFAULT_REPROJ_THRESH,
            min_area_ratio: 0.2,
            max_area_ratio: 5.0,
            min_overlap_ratio: 0.25,
            min_eigen_ratio: 1e-3,
            tps_lambda: TPS_LAMBDA,
            tps_grid_step: TPS_GRID_STEP,
            max_tps_control_points: MAX_TPS_CONTROL_POINTS,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AlignQualityCheck {
    pub passed: bool,
    pub reasons: Vec<String>,
    pub median_reproj_error_px: Option<f64>,
    pub p95_reproj_error_px: Option<f64>,
    pub area_ratio: Option<f64>,
    pub overlap_ratio: Option<f64>,
    pub eigen_ratio: Option<f64>,
    pub orientation_preserved: bool,
}

fn empty_page_id() -> PageId {
    PageId {
        source_root_id: String::new(),
        relative_path: PathBuf::new(),
        region: CropRegion::Full,
    }
}

fn median_and_p95(errors: &mut [f64]) -> (Option<f64>, Option<f64>) {
    if errors.is_empty() {
        return (None, None);
    }
    errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = errors.len();
    let median = if n % 2 == 1 {
        errors[n / 2]
    } else {
        0.5 * (errors[n / 2 - 1] + errors[n / 2])
    };
    let p95_idx = (((n - 1) as f64) * 0.95).round() as usize;
    let p95 = errors[p95_idx.min(n - 1)];
    (Some(median), Some(p95))
}

fn covariance_eigen_ratio(pts: &[[f64; 2]]) -> Option<f64> {
    if pts.len() < 3 {
        return Some(0.0);
    }
    let n = pts.len() as f64;
    let mut mx = 0.0;
    let mut my = 0.0;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx /= n;
    my /= n;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    cxx /= n;
    cxy /= n;
    cyy /= n;

    let trace = cxx + cyy;
    if trace <= 1e-12 {
        return Some(0.0);
    }
    let diff = cxx - cyy;
    let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
    let lambda_max = 0.5 * (trace + disc);
    let lambda_min = (0.5 * (trace - disc)).max(0.0);
    if lambda_max <= 1e-12 {
        Some(0.0)
    } else {
        Some(lambda_min / lambda_max)
    }
}

fn polygon_signed_area(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    0.5 * sum
}

fn clip_halfplane<F, I>(poly: &[[f64; 2]], inside: F, intersect: I) -> Vec<[f64; 2]>
where
    F: Fn([f64; 2]) -> bool,
    I: Fn([f64; 2], [f64; 2]) -> [f64; 2],
{
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + 1);
    let mut prev = poly[n - 1];
    let mut prev_in = inside(prev);
    for &curr in poly {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

fn clip_polygon_to_rect(poly: &[[f64; 2]], w: f64, h: f64) -> Vec<[f64; 2]> {
    let intersect_x = |a: [f64; 2], b: [f64; 2], x: f64| -> [f64; 2] {
        let dx = b[0] - a[0];
        let t = if dx.abs() < 1e-12 { 0.0 } else { (x - a[0]) / dx };
        [x, a[1] + t * (b[1] - a[1])]
    };
    let intersect_y = |a: [f64; 2], b: [f64; 2], y: f64| -> [f64; 2] {
        let dy = b[1] - a[1];
        let t = if dy.abs() < 1e-12 { 0.0 } else { (y - a[1]) / dy };
        [a[0] + t * (b[0] - a[0]), y]
    };

    let p = clip_halfplane(poly, |pt| pt[0] >= 0.0, |a, b| intersect_x(a, b, 0.0));
    let p = clip_halfplane(&p, |pt| pt[0] <= w, |a, b| intersect_x(a, b, w));
    let p = clip_halfplane(&p, |pt| pt[1] >= 0.0, |a, b| intersect_y(a, b, 0.0));
    clip_halfplane(&p, |pt| pt[1] <= h, |a, b| intersect_y(a, b, h))
}

fn ensure_ccw(poly: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if polygon_signed_area(poly) < 0.0 {
        let mut rev = poly.to_vec();
        rev.reverse();
        rev
    } else {
        poly.to_vec()
    }
}

/// Evaluates Homography alignment quality (`top -> base` convention).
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

fn build_fallback_or_err(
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
fn sampled_g_mae(base: &RgbImage, candidate: &RgbImage) -> f32 {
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

fn compute_mae_before(base: &RgbImage, top: &RgbImage) -> f32 {
    if base.dimensions() == top.dimensions() {
        sampled_g_mae(base, top)
    } else {
        direct_resize_centered(base, top)
            .map(|resized| sampled_g_mae(base, &resized))
            .unwrap_or(0.0)
    }
}

fn homography_max_displacement_px(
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

fn tps_max_displacement_px(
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

fn build_alignment_metrics(
    mode_used: &str,
    mae_before: f32,
    mae_after: f32,
    metrics: &AlignMetrics,
    p95_reproj_error_px: Option<f32>,
    max_displacement_px: Option<f32>,
    fallback_reason: Option<&str>,
) -> AlignmentMetrics {
    let mut reasons = Vec::new();
    let quality_grade = if mae_after > 32.0 {
        reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过硬上限 32.0"));
        if let Some(fb) = fallback_reason {
            reasons.push(fb.to_string());
        }
        AlignmentQualityGrade::Poor
    } else if mae_after > 28.0 || fallback_reason.is_some() {
        if mae_after > 28.0 {
            reasons.push(format!("对齐后 MAE ({mae_after:.2}) 超过复核阈值 28.00"));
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

// Real `ports::Aligner` implementations (T07)
// ---------------------------------------------------------------------------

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

#[derive(Debug, Clone)]
pub struct AlignReport {
    pub aligned_image: RgbImage,
    pub mode_used: AlignMode,
    pub inliers: usize,
    pub total_matches: usize,
    pub inlier_ratio: f32,
    pub fallback_used: bool,
    pub warning: Option<String>,
}

/// Deterministic xorshift64 PRNG for reproducible RANSAC sampling.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn direct_resize_centered(ref_img: &RgbImage, top_img: &RgbImage) -> Result<RgbImage, CoreError> {
    let (ref_w, ref_h) = ref_img.dimensions();
    let (top_w, top_h) = top_img.dimensions();
    if ref_w == 0 || ref_h == 0 || top_w == 0 || top_h == 0 {
        return Err(CoreError::InvalidInput(
            "Image dimensions must be > 0 for resize".to_string(),
        ));
    }

    let scale = (ref_w as f32 / top_w as f32).min(ref_h as f32 / top_h as f32);
    let new_w = ((top_w as f32 * scale).round() as u32).clamp(1, ref_w);
    let new_h = ((top_h as f32 * scale).round() as u32).clamp(1, ref_h);

    let src = Image::from_vec_u8(top_w, top_h, top_img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("fast_image_resize src error: {e}")))?;
    let mut dst = Image::new(new_w, new_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src, &mut dst, None)
        .map_err(|e| CoreError::InvalidInput(format!("fast_image_resize resize error: {e}")))?;

    let mut canvas = RgbImage::from_pixel(ref_w, ref_h, Rgb([255, 255, 255]));
    let offset_x = (ref_w - new_w) / 2;
    let offset_y = (ref_h - new_h) / 2;
    let buf = dst.buffer();

    for y in 0..new_h {
        for x in 0..new_w {
            let idx = ((y * new_w + x) * 3) as usize;
            canvas.put_pixel(
                x + offset_x,
                y + offset_y,
                Rgb([buf[idx], buf[idx + 1], buf[idx + 2]]),
            );
        }
    }
    Ok(canvas)
}

fn fallback_report(
    ref_img: &RgbImage,
    top_img: &RgbImage,
    total_matches: usize,
    inliers: usize,
    warning: String,
) -> Result<AlignReport, CoreError> {
    let aligned = direct_resize_centered(ref_img, top_img)?;
    let inlier_ratio = if total_matches > 0 {
        inliers as f32 / total_matches as f32
    } else {
        0.0
    };
    Ok(AlignReport {
        aligned_image: aligned,
        mode_used: AlignMode::DirectResize,
        inliers,
        total_matches,
        inlier_ratio,
        fallback_used: true,
        warning: Some(warning),
    })
}

fn extract_xfeat(
    img: &RgbImage,
    session: &mut Session,
) -> Result<(Vec<[f64; 2]>, Vec<Vec<f32>>), CoreError> {
    let (orig_w, orig_h) = img.dimensions();
    // Scale down to keep longest side <= 1024 and divisible by 32 for XFeat compatibility.
    let max_side = 1024.0f32;
    let scale = (max_side / orig_w.max(orig_h) as f32).min(1.0);
    let in_w = (((orig_w as f32 * scale) / 32.0).round() as u32 * 32).max(32);
    let in_h = (((orig_h as f32 * scale) / 32.0).round() as u32 * 32).max(32);

    let src = Image::from_vec_u8(orig_w, orig_h, img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("xfeat resize src error: {e}")))?;
    let mut dst = Image::new(in_w, in_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src, &mut dst, None)
        .map_err(|e| CoreError::InvalidInput(format!("xfeat resize error: {e}")))?;

    let buf = dst.buffer();
    let plane = (in_w * in_h) as usize;
    let mut tensor_data = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        tensor_data[i] = buf[i * 3] as f32 / 255.0;
        tensor_data[plane + i] = buf[i * 3 + 1] as f32 / 255.0;
        tensor_data[2 * plane + i] = buf[i * 3 + 2] as f32 / 255.0;
    }

    let input_arr = Array4::from_shape_vec((1, 3, in_h as usize, in_w as usize), tensor_data)
        .map_err(|e| CoreError::Ort(format!("Failed to build XFeat input: {e}")))?;
    let input_tensor = Tensor::from_array(input_arr)
        .map_err(|e| CoreError::Ort(format!("Failed to create XFeat tensor: {e}")))?;

    let outputs = session
        .run(ort::inputs![input_tensor])
        .map_err(|e| CoreError::Ort(format!("XFeat inference failed: {e}")))?;

    // Kornia XFeat backbone exports dense descriptors plus full-resolution
    // keypoint heatmap and reliability. Suppress adjacent peaks before sampling.
    let get = |name:&str| outputs.get(name).ok_or_else(||CoreError::Ort(format!("XFeat missing {name}")))?
        .try_extract_tensor::<f32>().map_err(|e|CoreError::Ort(e.to_string()));
    let (ds,d)=get("descriptors")?;
    let (hs,heat)=get("heatmap")?;
    let (rs,rel)=get("reliability")?;
    let (w,h)=(in_w as usize,in_h as usize);
    let (dw,dh)=(w/8,h/8);
    let rel_is_full = rs.as_ref() == [1, 1, h as i64, w as i64];
    let rel_is_coarse = rs.as_ref() == [1, 1, dh as i64, dw as i64];
    if ds.as_ref() != [1, 64, dh as i64, dw as i64]
        || hs.as_ref() != [1, 1, h as i64, w as i64]
        || (!rel_is_full && !rel_is_coarse)
    {
        return Err(CoreError::Ort(format!(
            "Invalid XFeat output dimensions: descriptors={ds:?}, heatmap={hs:?}, reliability={rs:?}"
        )));
    }
    let _ = ();
    let mut peaks=Vec::new();
    for y in 4..h-4 {for x in 4..w-4 {
        let i=y*w+x;
        let rel_val = if rel_is_full {
            rel[i]
        } else {
            rel[(y / 8).min(dh - 1) * dw + (x / 8).min(dw - 1)]
        };
        let score = heat[i] * rel_val;
        if heat[i]>0.05 && score.is_finite() && score>0.0001 &&
          (y-2..=y+2).all(|v|(x-2..=x+2).all(|u|heat[v*w+u]<=heat[i])){
            peaks.push((score,x,y));
        }
    }}
    peaks.sort_unstable_by(|a,b|b.0.total_cmp(&a.0));
    let mut kps=Vec::new();
    let mut descs=Vec::new();
    for (_,x,y) in peaks.into_iter().take(1024){
        let fx=(x as f32+0.5)/8.-0.5;
        let fy=(y as f32+0.5)/8.-0.5;
        let fx = fx.clamp(0.0, (dw.saturating_sub(1)) as f32 - 1e-4);
        let fy = fy.clamp(0.0, (dh.saturating_sub(1)) as f32 - 1e-4);
        let (ix, iy) = ((fx as usize).min(dw.saturating_sub(2)), (fy as usize).min(dh.saturating_sub(2)));
        let (a, b) = (fx - ix as f32, fy - iy as f32);
        let mut desc=Vec::with_capacity(64);
        for c in 0..64{
            let i=(c*dh+iy)*dw+ix;
            desc.push((1.-b)*((1.-a)*d[i]+a*d[i+1])+b*((1.-a)*d[i+dw]+a*d[i+dw+1]));
        }
        let norm=desc.iter().map(|v|v*v).sum::<f32>().sqrt();
        if norm>1e-6 && norm.is_finite(){
            for v in &mut desc{*v/=norm}
            kps.push([x as f64*orig_w as f64/w as f64,y as f64*orig_h as f64/h as f64]);
            descs.push(desc);
        }
    }
    Ok((kps, descs))
}

fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn best_and_second(query: &[f32], candidates: &[Vec<f32>]) -> Option<(usize, f32, f32)> {
    if candidates.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_d = f32::INFINITY;
    let mut second_d = f32::INFINITY;
    for (idx, c) in candidates.iter().enumerate() {
        let d = l2_distance_sq(query, c);
        if d < best_d {
            second_d = best_d;
            best_d = d;
            best_idx = idx;
        } else if d < second_d {
            second_d = d;
        }
    }
    Some((best_idx, best_d.sqrt(), second_d.sqrt()))
}

/// Mutual nearest neighbor matching with Lowe's ratio test.
/// Explicit direction: candidate page `top` -> reference page `base`.
pub fn match_descriptors_mnn(
    desc_top: &[Vec<f32>],
    desc_base: &[Vec<f32>],
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    if desc_top.is_empty() || desc_base.is_empty() {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for (i, d_top) in desc_top.iter().enumerate() {
        let Some((j, best_d, second_d)) = best_and_second(d_top, desc_base) else {
            continue;
        };
        if second_d.is_finite() && best_d > ratio_threshold * second_d {
            continue;
        }
        if let Some((back_i, _, _)) = best_and_second(&desc_base[j], desc_top) {
            if back_i == i {
                matches.push((i, j));
            }
        }
    }
    matches
}

/// Backward-compatible alias for `match_descriptors_mnn` (`src=top`, `dst=base`).
pub fn mutual_nearest_neighbor(
    desc_src: &[Vec<f32>],
    desc_dst: &[Vec<f32>],
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    match_descriptors_mnn(desc_src, desc_dst, ratio_threshold)
}

fn hartley_normalize(pts: &[[f64; 2]]) -> Option<(Vec<[f64; 2]>, Matrix3<f64>)> {
    if pts.is_empty() {
        return None;
    }
    let n = pts.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n;
    cy /= n;

    let mut mean_dist = 0.0;
    for p in pts {
        mean_dist += ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
    }
    mean_dist /= n;
    if mean_dist < 1e-12 {
        return None;
    }

    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let t = Matrix3::new(
        scale, 0.0, -scale * cx,
        0.0, scale, -scale * cy,
        0.0, 0.0, 1.0,
    );
    let norm_pts = pts
        .iter()
        .map(|p| [(p[0] - cx) * scale, (p[1] - cy) * scale])
        .collect();
    Some((norm_pts, t))
}

/// Normalized DLT (Hartley normalization + SVD) to estimate 3x3 Homography H mapping src -> dst.
pub fn compute_homography_dlt(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Matrix3<f64>> {
    let n = src.len();
    if n < 4 || n != dst.len() {
        return None;
    }

    let (src_n, t_src) = hartley_normalize(src)?;
    let (dst_n, t_dst) = hartley_normalize(dst)?;
    let t_dst_inv = t_dst.try_inverse()?;

    let mut ata = nalgebra::SMatrix::<f64, 9, 9>::zeros();
    for i in 0..n {
        let [x, y] = src_n[i];
        let [u, v] = dst_n[i];

        let r0 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r1 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];

        for c in 0..9 {
            for k in 0..9 {
                ata[(c, k)] += r0[c] * r0[k] + r1[c] * r1[k];
            }
        }
    }

    let eigen = ata.symmetric_eigen();
    let mut min_idx = 0usize;
    let mut min_val = eigen.eigenvalues[0];
    for i in 1..9 {
        if eigen.eigenvalues[i] < min_val {
            min_val = eigen.eigenvalues[i];
            min_idx = i;
        }
    }
    let vec = eigen.eigenvectors.column(min_idx);
    let h_norm = Matrix3::new(
        vec[0], vec[1], vec[2],
        vec[3], vec[4], vec[5],
        vec[6], vec[7], vec[8],
    );

    let mut h = t_dst_inv * h_norm * t_src;
    if h[(2, 2)].abs() > 1e-12 {
        h /= h[(2, 2)];
    } else if h.norm() < 1e-12 {
        return None;
    }
    Some(h)
}

pub fn apply_homography(h: &Matrix3<f64>, p: [f64; 2]) -> Option<[f64; 2]> {
    let v = h * Vector3::new(p[0], p[1], 1.0);
    if v[2].abs() < 1e-12 {
        return None;
    }
    Some([v[0] / v[2], v[1] / v[2]])
}

pub fn ransac_homography(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    iterations: usize,
    reproj_thresh: f64,
) -> Option<(Matrix3<f64>, Vec<usize>)> {
    let n = src.len();
    if n < 4 || n != dst.len() {
        return None;
    }

    let thresh_sq = reproj_thresh * reproj_thresh;
    let mut rng = XorShift64(0x5EED_CAFE_BABE_1234);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_h: Option<Matrix3<f64>> = None;

    for _ in 0..iterations {
        let mut sample_idx = [0usize; 4];
        let mut count = 0;
        while count < 4 {
            let idx = rng.next_usize(n);
            if !sample_idx[..count].contains(&idx) {
                sample_idx[count] = idx;
                count += 1;
            }
        }

        let s4 = [
            src[sample_idx[0]],
            src[sample_idx[1]],
            src[sample_idx[2]],
            src[sample_idx[3]],
        ];
        let d4 = [
            dst[sample_idx[0]],
            dst[sample_idx[1]],
            dst[sample_idx[2]],
            dst[sample_idx[3]],
        ];

        let Some(h) = compute_homography_dlt(&s4, &d4) else {
            continue;
        };

        let mut inliers = Vec::new();
        for i in 0..n {
            if let Some(proj) = apply_homography(&h, src[i]) {
                let dx = proj[0] - dst[i][0];
                let dy = proj[1] - dst[i][1];
                if dx * dx + dy * dy <= thresh_sq {
                    inliers.push(i);
                }
            }
        }

        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_h = Some(h);
        }
    }

    if best_inliers.len() >= 4 {
        let in_src: Vec<[f64; 2]> = best_inliers.iter().map(|&i| src[i]).collect();
        let in_dst: Vec<[f64; 2]> = best_inliers.iter().map(|&i| dst[i]).collect();
        let refit_h = compute_homography_dlt(&in_src, &in_dst).or(best_h)?;
        Some((refit_h, best_inliers))
    } else {
        None
    }
}

fn sample_bilinear_rgb(img: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    let (w, h) = img.dimensions();
    if x < 0.0 || y < 0.0 || x > (w.saturating_sub(1)) as f64 || y > (h.saturating_sub(1)) as f64 {
        return Rgb([255, 255, 255]);
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let v00 = p00[c] as f64;
        let v10 = p10[c] as f64;
        let v01 = p01[c] as f64;
        let v11 = p11[c] as f64;
        let top = v00 * (1.0 - fx) + v10 * fx;
        let bot = v01 * (1.0 - fx) + v11 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

/// Parallel inverse bilinear warp using homography H (mapping src -> dst).
pub fn warp_perspective(src: &RgbImage, h: &Matrix3<f64>, out_w: u32, out_h: u32) -> Option<RgbImage> {
    let h_inv = h.try_inverse()?;
    let row_len = (out_w * 3) as usize;
    let mut out_buf = vec![255u8; row_len * out_h as usize];

    out_buf
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            for x in 0..out_w {
                let xf = x as f64;
                if let Some([sx, sy]) = apply_homography(&h_inv, [xf, yf]) {
                    let px = sample_bilinear_rgb(src, sx, sy).0;
                    let idx = (x * 3) as usize;
                    row[idx] = px[0];
                    row[idx + 1] = px[1];
                    row[idx + 2] = px[2];
                }
            }
        });

    RgbImage::from_raw(out_w, out_h, out_buf)
}

#[derive(Debug, Clone)]
pub struct TpsModel {
    ctrl_pts: Vec<[f64; 2]>,
    weights_x: DVector<f64>,
    weights_y: DVector<f64>,
}

fn tps_rbf(r_sq: f64) -> f64 {
    if r_sq <= 1e-12 {
        0.0
    } else {
        r_sq * (r_sq + 1e-12).ln()
    }
}

impl TpsModel {
    /// Fits a regularized Thin-Plate Spline mapping `dst -> src` (for inverse warping).
    pub fn fit(dst_pts: &[[f64; 2]], src_pts: &[[f64; 2]], lambda: f64) -> Option<Self> {
        let n = dst_pts.len();
        if n < 3 || n != src_pts.len() {
            return None;
        }
        let dim = n + 3;
        let mut l = DMatrix::zeros(dim, dim);

        for i in 0..n {
            for j in 0..n {
                let dx = dst_pts[i][0] - dst_pts[j][0];
                let dy = dst_pts[i][1] - dst_pts[j][1];
                l[(i, j)] = tps_rbf(dx * dx + dy * dy);
            }
            l[(i, i)] += lambda;

            l[(i, n)] = 1.0;
            l[(i, n + 1)] = dst_pts[i][0];
            l[(i, n + 2)] = dst_pts[i][1];

            l[(n, i)] = 1.0;
            l[(n + 1, i)] = dst_pts[i][0];
            l[(n + 2, i)] = dst_pts[i][1];
        }

        let mut bx = DVector::zeros(dim);
        let mut by = DVector::zeros(dim);
        for i in 0..n {
            bx[i] = src_pts[i][0];
            by[i] = src_pts[i][1];
        }

        let lu = l.lu();
        let weights_x = lu.solve(&bx)?;
        let weights_y = lu.solve(&by)?;

        Some(Self {
            ctrl_pts: dst_pts.to_vec(),
            weights_x,
            weights_y,
        })
    }

    pub fn eval(&self, p: [f64; 2]) -> [f64; 2] {
        let n = self.ctrl_pts.len();
        let mut x = self.weights_x[n] + self.weights_x[n + 1] * p[0] + self.weights_x[n + 2] * p[1];
        let mut y = self.weights_y[n] + self.weights_y[n + 1] * p[0] + self.weights_y[n + 2] * p[1];
        for i in 0..n {
            let dx = p[0] - self.ctrl_pts[i][0];
            let dy = p[1] - self.ctrl_pts[i][1];
            let u = tps_rbf(dx * dx + dy * dy);
            x += self.weights_x[i] * u;
            y += self.weights_y[i] * u;
        }
        [x, y]
    }
}

/// Sparse-grid accelerated TPS inverse warp with parallel bilinear interpolation.
pub fn warp_tps(src: &RgbImage, tps: &TpsModel, out_w: u32, out_h: u32, step: u32) -> RgbImage {
    let step = step.max(1);
    let gw = (out_w + step - 1) / step + 1;
    let gh = (out_h + step - 1) / step + 1;

    let grid: Vec<[f64; 2]> = (0..gh)
        .into_par_iter()
        .flat_map_iter(|gy| {
            let y = (gy * step).min(out_h.saturating_sub(1)) as f64;
            (0..gw).map(move |gx| {
                let x = (gx * step).min(out_w.saturating_sub(1)) as f64;
                tps.eval([x, y])
            })
        })
        .collect();

    let row_len = (out_w * 3) as usize;
    let mut out_buf = vec![255u8; row_len * out_h as usize];

    out_buf
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let y_u = y as u32;
            let gy = (y_u / step).min(gh.saturating_sub(2));
            let fy = ((y_u as f64) - (gy * step) as f64) / step as f64;

            for x in 0..out_w {
                let gx = (x / step).min(gw.saturating_sub(2));
                let fx = ((x as f64) - (gx * step) as f64) / step as f64;

                let p00 = grid[(gy * gw + gx) as usize];
                let p10 = grid[(gy * gw + gx + 1) as usize];
                let p01 = grid[((gy + 1) * gw + gx) as usize];
                let p11 = grid[((gy + 1) * gw + gx + 1) as usize];

                let sx = (p00[0] * (1.0 - fx) + p10[0] * fx) * (1.0 - fy)
                    + (p01[0] * (1.0 - fx) + p11[0] * fx) * fy;
                let sy = (p00[1] * (1.0 - fx) + p10[1] * fx) * (1.0 - fy)
                    + (p01[1] * (1.0 - fx) + p11[1] * fx) * fy;

                let px = sample_bilinear_rgb(src, sx, sy).0;
                let idx = (x * 3) as usize;
                row[idx] = px[0];
                row[idx + 1] = px[1];
                row[idx + 2] = px[2];
            }
        });

    RgbImage::from_raw(out_w, out_h, out_buf).unwrap_or_else(|| RgbImage::new(out_w, out_h))
}

fn subsample_uniform<T: Clone>(items: &[T], max_count: usize) -> Vec<T> {
    if items.len() <= max_count {
        return items.to_vec();
    }
    let step = items.len() as f64 / max_count as f64;
    (0..max_count)
        .map(|i| items[((i as f64 * step).floor() as usize).min(items.len() - 1)].clone())
        .collect()
}

pub fn align_image(
    ref_img: &RgbImage,
    top_img: &RgbImage,
    xfeat_session: Option<&mut Session>,
    mode: AlignMode,
) -> Result<AlignReport, CoreError> {
    if matches!(mode, AlignMode::DirectResize) {
        let aligned = direct_resize_centered(ref_img, top_img)?;
        return Ok(AlignReport {
            aligned_image: aligned,
            mode_used: AlignMode::DirectResize,
            inliers: 0,
            total_matches: 0,
            inlier_ratio: 0.0,
            fallback_used: false,
            warning: None,
        });
    }

    let Some(session) = xfeat_session else {
        return Err(CoreError::InvalidInput(format!(
            "对齐模式 {mode:?} 缺少可用的 XFeat 模型会话，禁止静默退回 DirectResize"
        )));
    };

    let (kp_src, desc_src) = extract_xfeat(top_img, session)?;
    let (kp_dst, desc_dst) = extract_xfeat(ref_img, session)?;
    let matches = mutual_nearest_neighbor(&desc_src, &desc_dst, LOWE_RATIO_DEFAULT);
    let total_matches = matches.len();

    if total_matches < MIN_INLIERS {
        return fallback_report(
            ref_img,
            top_img,
            total_matches,
            0,
            format!("Too few feature matches ({total_matches} < {MIN_INLIERS})"),
        );
    }

    let src_pts: Vec<[f64; 2]> = matches.iter().map(|&(i, _)| kp_src[i]).collect();
    let dst_pts: Vec<[f64; 2]> = matches.iter().map(|&(_, j)| kp_dst[j]).collect();

    let Some((h, inlier_idx)) =
        ransac_homography(&src_pts, &dst_pts, DEFAULT_RANSAC_ITERS, DEFAULT_REPROJ_THRESH)
    else {
        return fallback_report(
            ref_img,
            top_img,
            total_matches,
            0,
            "RANSAC homography estimation failed (singular or insufficient inliers)".to_string(),
        );
    };

    let inliers = inlier_idx.len();
    let inlier_ratio = inliers as f32 / total_matches as f32;
    if inliers < MIN_INLIERS || inlier_ratio < MIN_INLIER_RATIO {
        return fallback_report(
            ref_img,
            top_img,
            total_matches,
            inliers,
            format!(
                "Insufficient inliers ({inliers}/{total_matches}, ratio={inlier_ratio:.2})"
            ),
        );
    }

    let (ref_w, ref_h) = ref_img.dimensions();
    match mode {
        AlignMode::Homography => {
            let Some(warped) = warp_perspective(top_img, &h, ref_w, ref_h) else {
                return fallback_report(
                    ref_img,
                    top_img,
                    total_matches,
                    inliers,
                    "Homography matrix is singular during inverse warp".to_string(),
                );
            };
            Ok(AlignReport {
                aligned_image: warped,
                mode_used: AlignMode::Homography,
                inliers,
                total_matches,
                inlier_ratio,
                fallback_used: false,
                warning: None,
            })
        }
        AlignMode::Tps => {
            let sampled = subsample_uniform(&inlier_idx, MAX_TPS_CONTROL_POINTS);
            let ctrl_dst: Vec<[f64; 2]> = sampled.iter().map(|&i| dst_pts[i]).collect();
            let ctrl_src: Vec<[f64; 2]> = sampled.iter().map(|&i| src_pts[i]).collect();
            let Some(tps) = TpsModel::fit(&ctrl_dst, &ctrl_src, TPS_LAMBDA) else {
                return fallback_report(
                    ref_img,
                    top_img,
                    total_matches,
                    inliers,
                    "TPS linear system failed to solve".to_string(),
                );
            };
            let warped = warp_tps(top_img, &tps, ref_w, ref_h, TPS_GRID_STEP);
            Ok(AlignReport {
                aligned_image: warped,
                mode_used: AlignMode::Tps,
                inliers,
                total_matches,
                inlier_ratio,
                fallback_used: false,
                warning: None,
            })
        }
        AlignMode::DirectResize => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ransac_homography_recovers_matrix_with_outliers() {
        let h_true = Matrix3::new(
            1.05, 0.04, 18.0,
            -0.03, 0.98, -12.0,
            0.0001, -0.00005, 1.0,
        );

        let mut src = Vec::new();
        let mut dst = Vec::new();
        // 40 inliers
        for i in 0..40 {
            let x = (i % 8) as f64 * 45.0 + 20.0;
            let y = (i / 8) as f64 * 55.0 + 15.0;
            let p = [x, y];
            let q = apply_homography(&h_true, p).expect("valid projection");
            src.push(p);
            dst.push(q);
        }
        // 15 outliers
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
        for _ in 0..15 {
            src.push([rng.next_usize(400) as f64, rng.next_usize(400) as f64]);
            dst.push([rng.next_usize(400) as f64 + 120.0, rng.next_usize(400) as f64 - 80.0]);
        }

        let (h_est, inliers) = ransac_homography(&src, &dst, 1000, 5.0).expect("ransac ok");
        assert!(inliers.len() >= 40);

        let mut max_err = 0.0f64;
        for i in 0..40 {
            let q_est = apply_homography(&h_est, src[i]).expect("valid proj");
            let err = ((q_est[0] - dst[i][0]).powi(2) + (q_est[1] - dst[i][1]).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.0, "max reprojection error was {max_err}");
    }

    #[test]
    fn test_tps_fit_and_eval_error() {
        let deform = |p: [f64; 2]| -> [f64; 2] {
            let dx = 4.0 * (p[1] / 120.0).sin();
            let dy = 3.0 * (p[0] / 150.0).cos();
            [p[0] + dx, p[1] + dy]
        };

        let mut dst_pts = Vec::new();
        let mut src_pts = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let p = [gx as f64 * 40.0 + 10.0, gy as f64 * 40.0 + 10.0];
                dst_pts.push(p);
                src_pts.push(deform(p));
            }
        }

        let tps = TpsModel::fit(&dst_pts, &src_pts, TPS_LAMBDA).expect("tps fit ok");
        let mut max_err = 0.0f64;
        for (&p, &expected) in dst_pts.iter().zip(src_pts.iter()) {
            let got = tps.eval(p);
            let err = ((got[0] - expected[0]).powi(2) + (got[1] - expected[1]).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.5, "max TPS error was {max_err}");
    }

    #[test]
    fn test_direct_resize_matches_ref_dimensions_and_rejects_missing_xfeat_session() {
        let ref_img = RgbImage::new(320, 480);
        let top_img = RgbImage::from_pixel(200, 300, Rgb([100, 150, 200]));
        let report =
            align_image(&ref_img, &top_img, None, AlignMode::DirectResize).expect("direct ok");
        assert!(!report.fallback_used);
        assert_eq!(report.mode_used, AlignMode::DirectResize);
        assert_eq!(report.aligned_image.dimensions(), (320, 480));
        assert!(report.warning.is_none());

        assert!(align_image(&ref_img, &top_img, None, AlignMode::Homography).is_err());
        assert!(align_image(&ref_img, &top_img, None, AlignMode::Tps).is_err());
    }

    struct StubCorrespondenceProvider {
        result: CorrespondenceResult,
    }

    impl CorrespondenceProvider for StubCorrespondenceProvider {
        fn id(&self) -> &str {
            "provider.test_stub"
        }

        fn find_correspondences(
            &mut self,
            _base: &RgbImage,
            _top: &RgbImage,
            _ctx: &RunContext,
        ) -> Result<CorrespondenceResult, EngineError> {
            Ok(self.result.clone())
        }
    }

    fn median_error(errors: &mut [f64]) -> f64 {
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = errors.len();
        if n % 2 == 1 {
            errors[n / 2]
        } else {
            0.5 * (errors[n / 2 - 1] + errors[n / 2])
        }
    }

    #[test]
    fn test_t07_homography_held_out_control_points_under_1px() {
        let h_true = Matrix3::new(
            1.02, 0.03, 12.0,
            -0.02, 0.99, -8.0,
            0.00015, -0.00008, 1.0,
        );
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_0007);
        let mut fit_top = Vec::new();
        let mut fit_base = Vec::new();
        for _ in 0..32 {
            let p = [
                20.0 + rng.next_usize(360) as f64,
                20.0 + rng.next_usize(360) as f64,
            ];
            fit_top.push(p);
            fit_base.push(apply_homography(&h_true, p).expect("proj"));
        }

        // Held-out independent control points (never passed to RANSAC/DLT)
        let mut held_top = Vec::new();
        let mut held_base = Vec::new();
        for _ in 0..20 {
            let p = [
                30.0 + rng.next_usize(340) as f64,
                30.0 + rng.next_usize(340) as f64,
            ];
            held_top.push(p);
            held_base.push(apply_homography(&h_true, p).expect("proj"));
        }

        let (h_est, inliers) =
            ransac_homography(&fit_top, &fit_base, 1000, 3.0).expect("ransac ok");
        let check = evaluate_homography_quality(
            &h_est,
            &fit_top,
            &fit_base,
            &inliers,
            (400, 400),
            (400, 400),
            &AlignQualityThresholds::default(),
        );
        assert!(check.passed, "expected quality pass, got {:?}", check.reasons);

        let mut errs: Vec<f64> = held_top
            .iter()
            .zip(held_base.iter())
            .map(|(&pt, &pb)| {
                let est = apply_homography(&h_est, pt).expect("held proj");
                ((est[0] - pb[0]).powi(2) + (est[1] - pb[1]).powi(2)).sqrt()
            })
            .collect();
        let med = median_error(&mut errs);
        assert!(med <= 1.0, "held-out median error was {med:.4}px > 1.0px");
    }

    #[test]
    fn test_t07_tps_held_out_control_points_and_aligner() {
        // Non-rigid smooth deformation mapping base -> top
        let deform_base_to_top = |p: [f64; 2]| -> [f64; 2] {
            let dx = 5.0 * (p[1] / 80.0).sin();
            let dy = 4.0 * (p[0] / 90.0).cos();
            [p[0] + dx, p[1] + dy]
        };

        let mut fit_base = Vec::new();
        let mut fit_top = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let pb = [gx as f64 * 45.0 + 15.0, gy as f64 * 45.0 + 15.0];
                fit_base.push(pb);
                fit_top.push(deform_base_to_top(pb));
            }
        }

        // Held-out grid points halfway between training nodes
        let mut held_errs = Vec::new();
        let tps = TpsModel::fit(&fit_base, &fit_top, TPS_LAMBDA).expect("tps fit ok");
        for gy in 0..5 {
            for gx in 0..5 {
                let pb = [gx as f64 * 45.0 + 37.5, gy as f64 * 45.0 + 37.5];
                let expected = deform_base_to_top(pb);
                let got = tps.eval(pb);
                held_errs.push(((got[0] - expected[0]).powi(2) + (got[1] - expected[1]).powi(2)).sqrt());
            }
        }
        let med = median_error(&mut held_errs);
        assert!(med <= 1.5, "TPS held-out median error was {med:.4}px > 1.5px");

        // Image-level verification via TpsAligner
        let base = RgbImage::from_pixel(280, 280, Rgb([0, 0, 0]));
        let top = RgbImage::from_fn(280, 280, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let provider = Box::new(StubCorrespondenceProvider {
            result: CorrespondenceResult {
                kp_base_count: fit_base.len(),
                kp_top_count: fit_top.len(),
                pts_top: fit_top,
                pts_base: fit_base,
                device: "cpu".to_string(),
                warnings: Vec::new(),
            },
        });
        let mut thresholds = AlignQualityThresholds::default();
        thresholds.ransac_reproj_thresh_px = 10.0;
        thresholds.max_median_reproj_error_px = 2.0;
        let mut aligner = TpsAligner::new(provider, thresholds, false);
        let ctx = RunContext::new();
        let aligned = aligner.align(&base, &top, &ctx).expect("tps align ok");
        assert_eq!(aligned.image.dimensions(), (280, 280));
        assert_eq!(aligned.report.actual_algorithm, ids::ALIGN_XFEAT_TPS);
        assert!(aligned.report.fallback_reason.is_none());
        let m = aligned.report.align_metrics.expect("metrics present");
        assert!(m.inliers >= 16);
    }

    #[test]
    fn test_t07_quality_gates_reject_and_fallback_reports_honestly() {
        let base = RgbImage::from_pixel(200, 200, Rgb([10, 10, 10]));
        let top = RgbImage::from_pixel(200, 200, Rgb([220, 220, 220]));
        let ctx = RunContext::new();

        // 1. Blank page (0 keypoints / 0 matches)
        let blank_corr = CorrespondenceResult {
            kp_base_count: 0,
            kp_top_count: 0,
            pts_top: Vec::new(),
            pts_base: Vec::new(),
            device: "cpu".to_string(),
            warnings: Vec::new(),
        };
        let mut strict_blank = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: blank_corr.clone(),
            }),
            AlignQualityThresholds::default(),
            false,
        );
        let err = strict_blank
            .align(&base, &top, &ctx)
            .expect_err("blank page must fail");
        assert_eq!(err.code, ErrorCode::AlignmentFailed);

        // With allow_resize_fallback = true -> honest fallback report
        let mut fb_blank = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider { result: blank_corr }),
            AlignQualityThresholds::default(),
            true,
        );
        let fb = fb_blank.align(&base, &top, &ctx).expect("fallback ok");
        assert_eq!(fb.report.requested_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        assert_eq!(fb.report.actual_algorithm, ids::ALIGN_DIRECT_RESIZE);
        assert!(fb.report.fallback_reason.is_some());
        assert!(fb
            .report
            .warning_codes
            .iter()
            .any(|w| w == "align_fallback_to_resize"));
        assert!(fb
            .report
            .warning_codes
            .iter()
            .any(|w| w == "needs_review"));

        // 2. Collinear points
        let collinear: Vec<[f64; 2]> = (0..24).map(|i| [10.0 + i as f64 * 7.0, 50.0]).collect();
        let mut collinear_aligner = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: CorrespondenceResult {
                    kp_base_count: 24,
                    kp_top_count: 24,
                    pts_top: collinear.clone(),
                    pts_base: collinear,
                    device: "cpu".to_string(),
                    warnings: Vec::new(),
                },
            }),
            AlignQualityThresholds::default(),
            false,
        );
        assert_eq!(
            collinear_aligner.align(&base, &top, &ctx).unwrap_err().code,
            ErrorCode::AlignmentFailed
        );

        // 3. Extreme stretch (20x scale) and flip (reflection)
        let mut grid_top = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                grid_top.push([x as f64 * 30.0 + 20.0, y as f64 * 30.0 + 20.0]);
            }
        }
        let stretched_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [p[0] * 20.0, p[1] * 20.0]).collect();
        let flipped_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [200.0 - p[0], p[1]]).collect();
        let id_h = Matrix3::identity();
        let stretch_h = Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 1.0);
        let flip_h = Matrix3::new(-1.0, 0.0, 200.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let idx_all: Vec<usize> = (0..grid_top.len()).collect();
        assert!(
            !evaluate_homography_quality(
                &stretch_h,
                &grid_top,
                &stretched_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );
        assert!(
            !evaluate_homography_quality(
                &flip_h,
                &grid_top,
                &flipped_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );

        // 4. Out-of-bounds no overlap
        let oob_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [p[0] + 1000.0, p[1] + 1000.0]).collect();
        let oob_h = Matrix3::new(1.0, 0.0, 1000.0, 0.0, 1.0, 1000.0, 0.0, 0.0, 1.0);
        assert!(
            !evaluate_homography_quality(
                &oob_h,
                &grid_top,
                &oob_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );

        // 5. Low inlier ratio (< 0.35)
        let partial_idx: Vec<usize> = (0..16).collect();
        let mut many_top = grid_top.clone();
        let mut many_base = grid_top.clone();
        for i in 0..40 {
            many_top.push([i as f64, 0.0]);
            many_base.push([0.0, i as f64]);
        }
        assert!(
            !evaluate_homography_quality(
                &id_h,
                &many_top,
                &many_base,
                &partial_idx,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );
    }

    #[test]
    fn test_t07_homography_aligner_wires_into_render_engine() {
        use crate::application::RenderEngine;
        use crate::domain::{ConfigV2, PagePlan, PageRecord};

        let mut pts_top = Vec::new();
        let mut pts_base = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                let p = [x as f64 * 20.0 + 10.0, y as f64 * 20.0 + 10.0];
                pts_top.push(p);
                pts_base.push([p[0] + 5.0, p[1] + 3.0]);
            }
        }
        let aligner = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: CorrespondenceResult {
                    kp_base_count: pts_base.len(),
                    kp_top_count: pts_top.len(),
                    pts_top,
                    pts_base,
                    device: "cpu".to_string(),
                    warnings: Vec::new(),
                },
            }),
            AlignQualityThresholds::default(),
            false,
        );
        let mut engine = RenderEngine::new(Box::new(aligner), None);

        let base = RgbImage::from_pixel(120, 120, Rgb([20, 20, 20]));
        let mut top = RgbImage::from_pixel(120, 120, Rgb([10, 10, 10]));
        top.put_pixel(30, 30, Rgb([250, 200, 150]));

        let rec = PageRecord {
            path: PathBuf::from("01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let plan = PagePlan {
            raw: rec.clone(),
            matched: Some(rec),
            decision: None,
            no_mask: true,
        };
        let mut cfg = ConfigV2::default();
        cfg.mask.model_id = ids::MASK_BLANK_PROJECT.to_string();
        cfg.enhance.auto_color = false;
        cfg.enhance.auto_gray = false;
        cfg.enhance.blur_filter.radius = 0;
        cfg.enhance.usm_filter.quantity = 0.0;

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &RunContext::new())
            .expect("render_page with HomographyAligner ok");
        assert_eq!(layers.top.dimensions(), (120, 120));
        // (30, 30) in top shifted by (+5, +3) lands at (35, 33) in base
        assert_eq!(layers.top.get_pixel(35, 33), &Rgb([250, 200, 150]));
        assert_eq!(layers.reports[0].actual_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        assert!(layers.reports[0].align_metrics.is_some());
    }

    #[test]
    fn test_live_xfeat_onnx_homography_and_tps_alignment() {
        use crate::adapters::onnx::{resolve_model_path, xfeat_descriptor, SessionManager};

        let Some(model_path) = resolve_model_path("xfeat_backbone.onnx", None) else {
            eprintln!("skipping test_live_xfeat_onnx_homography_and_tps_alignment: xfeat_backbone.onnx not found");
            return;
        };
        let data_path = model_path.with_extension("onnx.data");
        if !data_path.is_file() {
            eprintln!("skipping test_live_xfeat_onnx_homography_and_tps_alignment: xfeat_backbone.onnx.data not found");
            return;
        }

        let (w, h) = (512u32, 512u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([242, 242, 242]));
        for y in 0..h {
            for x in 0..w {
                let mut v = 240i32;
                if (x >= 24 && x <= 488 && (y == 24 || y == 25 || y == 487 || y == 488 || y == 256 || y == 257))
                    || (y >= 24 && y <= 488 && (x == 24 || x == 25 || x == 487 || x == 488 || x == 256 || x == 257))
                {
                    v = 20;
                }
                let cell_x = x / 64;
                let cell_y = y / 64;
                let lx = (x % 64) as i32 - 32;
                let ly = (y % 64) as i32 - 32;
                let hash = ((cell_x * 37 + cell_y * 73 + 11) % 7) as i32;
                match hash {
                    0 => {
                        if lx.abs() + ly.abs() < 20 && (lx.abs() + ly.abs()) % 5 < 2 {
                            v = 35;
                        }
                    }
                    1 => {
                        let r2 = lx * lx + ly * ly;
                        if r2 < 420 && ((x + y) % 6 < 2) {
                            v = 45;
                        }
                    }
                    2 => {
                        if lx.abs() < 18 && ly.abs() < 18 && ((lx / 6 + ly / 6) & 1) == 0 {
                            v = 55;
                        }
                    }
                    3 => {
                        if ((lx - ly).abs() < 5 || (lx + ly).abs() < 5) && lx.abs() < 22 && ly.abs() < 22 {
                            v = 25;
                        }
                    }
                    4 => {
                        let r2 = lx * lx + ly * ly;
                        if (r2 - 320).abs() < 80 || (lx.abs() < 6 && ly.abs() < 22) {
                            v = 30;
                        }
                    }
                    5 => {
                        if ly.abs() < 20 && lx.abs() < 22 && ((x * 3 + y * 5) % 11 < 3) {
                            v = 50;
                        }
                    }
                    _ => {
                        if (lx.abs() < 20 && (ly == -12 || ly == 0 || ly == 12))
                            || (ly.abs() < 20 && (lx == -12 || lx == 12))
                        {
                            v = 40;
                        }
                    }
                }
                let u = v.clamp(0, 255) as u8;
                base.put_pixel(x, y, Rgb([u, u, u]));
            }
        }

        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let theta = 1.5_f64.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        let scale = 1.02_f64;
        let tx = 10.0_f64;
        let ty = -8.0_f64;
        let mut top = RgbImage::from_pixel(w, h, Rgb([242, 242, 242]));
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx - tx;
                let dy = y as f64 - cy - ty;
                let sx = (ct * dx + st * dy) / scale + cx;
                let sy = (-st * dx + ct * dy) / scale + cy;
                let px = sample_bilinear_rgb(&base, sx, sy);
                top.put_pixel(x, y, px);
            }
        }

        let unaligned_mae = sampled_g_mae(&base, &top);
        assert!(
            unaligned_mae > 10.0,
            "expected meaningful unaligned MAE, got {unaligned_mae}"
        );

        let desc = xfeat_descriptor();
        let ctx = RunContext::new();
        let mgr = SessionManager::new();

        let managed_h = mgr
            .get_or_load(&desc, &model_path, false, false)
            .expect("load verified xfeat session for homography");
        let extractor_h = XFeatOnnxExtractor::new(managed_h);
        let provider_h = ExtractorCorrespondenceProvider::new(Box::new(extractor_h), 0.85);
        let mut h_aligner = HomographyAligner::new(
            Box::new(provider_h),
            AlignQualityThresholds::default(),
            false,
        );
        let h_res = h_aligner
            .align(&base, &top, &ctx)
            .expect("live XFeat HomographyAligner should succeed without fallback");
        assert!(h_res.report.fallback_reason.is_none());
        assert_eq!(h_res.report.actual_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        let h_am = h_res
            .report
            .alignment_metrics
            .as_ref()
            .expect("HomographyAligner must populate alignment_metrics");
        assert!(
            h_am.inliers.unwrap_or(0) >= 12,
            "expected >=12 homography inliers, got {:?}",
            h_am.inliers
        );
        assert!(h_am.total_matches.unwrap_or(0) >= h_am.inliers.unwrap_or(0));
        assert!(h_am.inlier_ratio.unwrap_or(0.0) > 0.0);
        assert!(h_am.median_reproj_error_px.is_some());
        assert!(h_am.p95_reproj_error_px.is_some());
        assert!(h_am.mae_before.is_some());
        assert!(
            h_am.mae_after < unaligned_mae * 0.6,
            "expected homography mae_after ({:.2}) < 60% of unaligned ({:.2})",
            h_am.mae_after,
            unaligned_mae
        );

        let managed_t = mgr
            .get_or_load(&desc, &model_path, false, false)
            .expect("load verified xfeat session for tps");
        let extractor_t = XFeatOnnxExtractor::new(managed_t);
        let provider_t = ExtractorCorrespondenceProvider::new(Box::new(extractor_t), 0.85);
        let mut t_aligner = TpsAligner::new(
            Box::new(provider_t),
            AlignQualityThresholds::default(),
            false,
        );
        let t_res = t_aligner
            .align(&base, &top, &ctx)
            .expect("live XFeat TpsAligner should succeed without fallback");
        assert!(t_res.report.fallback_reason.is_none());
        assert_eq!(t_res.report.actual_algorithm, ids::ALIGN_XFEAT_TPS);
        let t_am = t_res
            .report
            .alignment_metrics
            .as_ref()
            .expect("TpsAligner must populate alignment_metrics");
        assert!(
            t_am.inliers.unwrap_or(0) >= 12,
            "expected >=12 tps inliers, got {:?}",
            t_am.inliers
        );
        assert!(t_am.median_reproj_error_px.is_some());
        assert!(t_am.p95_reproj_error_px.is_some());
        assert!(t_am.mae_before.is_some());
        assert!(
            t_am.mae_after < unaligned_mae * 0.6,
            "expected tps mae_after ({:.2}) < 60% of unaligned ({:.2})",
            t_am.mae_after,
            unaligned_mae
        );
    }
}
