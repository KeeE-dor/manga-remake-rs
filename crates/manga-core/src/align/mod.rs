use crate::adapters::onnx::ManagedSession;
use crate::config::AlignMode;
use crate::domain::{
    ids, AlignMetrics, AlignmentMetrics, AlignmentQualityGrade, EngineError, ErrorCode, PageId,
    PipelineStage, StageReport,
};
use crate::ort_session::CoreError;
use crate::ports::{AlignedPage, RunContext};
use crate::split::CropRegion;
use fast_image_resize::images::Image;
use fast_image_resize::{PixelType, Resizer};
use image::{Rgb, RgbImage};
use nalgebra::{DMatrix, DVector, Matrix3};
use ort::session::Session;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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


mod aligners;
mod quality;
mod tps;
mod xfeat;
#[cfg(test)]
mod tests;

pub use aligners::{HomographyAligner, TpsAligner};
#[allow(unused_imports)]
pub(self) use quality::sampled_g_mae;
pub use quality::{evaluate_homography_quality, evaluate_tps_quality};
pub(self) use tps::subsample_uniform;
pub use tps::{warp_tps, TpsModel};
pub(self) use xfeat::{extract_xfeat, sample_bilinear_rgb};
pub use xfeat::{apply_homography, compute_homography_dlt, match_descriptors_mnn, mutual_nearest_neighbor, ransac_homography, warp_perspective};
