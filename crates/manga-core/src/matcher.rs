use crate::adapters::onnx::ManagedSession;
use crate::domain::{
    ids, EngineError, ErrorCode, MatchCandidate, MatchDecision, MatchStatus, PageId, PipelineStage,
};
use crate::ort_session::CoreError;
use crate::ports::{Embedding, FeatureExtractor, RunContext};
use crate::split::{load_page_rgb, PageRef};
use fast_image_resize::images::Image;
use fast_image_resize::{PixelType, Resizer};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use pathfinding::kuhn_munkres::kuhn_munkres;
use pathfinding::matrix::Matrix;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DEFAULT_BATCH_SIZE: usize = 8;
const DEFAULT_TOP_K: usize = 3;
const DEFAULT_MARGIN_THRESHOLD: f32 = 0.03;
const ZERO_NORM_EPS: f64 = 1e-12;
const SCORE_UNIT_SCALE: f64 = 10_000.0;
const LEGACY_WEIGHT_SCALE: f64 = 1_000_000.0;

pub use crate::domain::types::MatchSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[derive(Default)]
pub enum AssignmentStrategy {
    #[default]
    Hungarian,
    Greedy,
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignmentOptions {
    pub strategy: AssignmentStrategy,
    pub threshold: f32,
    pub top_k: usize,
    pub margin_threshold: f32,
    /// `(raw_idx, cand_idx)` pairs locked by the user before automatic assignment.
    pub locked_assignments: Vec<(usize, usize)>,
}

impl Default for AssignmentOptions {
    fn default() -> Self {
        Self {
            strategy: AssignmentStrategy::Hungarian,
            threshold: 0.75,
            top_k: DEFAULT_TOP_K,
            margin_threshold: DEFAULT_MARGIN_THRESHOLD,
            locked_assignments: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct MatchStats {
    pub total_pages: usize,
    pub auto_accepted_count: usize,
    pub needs_review_count: usize,
    pub manual_count: usize,
    pub by_order_count: usize,
    pub unmatched_count: usize,
    /// Ratio of `auto_accepted_count` over non-ByOrder pages.
    /// `ByOrder` rows are strictly excluded from automatic matching statistics.
    pub auto_coverage: f32,
}

impl MatchStats {
    pub fn from_decisions(decisions: &[MatchDecision]) -> Self {
        let mut stats = Self {
            total_pages: decisions.len(),
            ..Self::default()
        };
        for d in decisions {
            match d.source {
                MatchSource::ByOrder => {
                    stats.by_order_count += 1;
                }
                MatchSource::Manual => {
                    if d.matched_page.is_some() {
                        stats.manual_count += 1;
                    } else {
                        stats.unmatched_count += 1;
                    }
                }
                MatchSource::Auto => match d.status {
                    MatchStatus::Confirmed => stats.auto_accepted_count += 1,
                    MatchStatus::NeedsReview => stats.needs_review_count += 1,
                    MatchStatus::Unmatched | MatchStatus::Rejected => stats.unmatched_count += 1,
                },
            }
        }
        let auto_denom = stats.total_pages.saturating_sub(stats.by_order_count);
        stats.auto_coverage = if auto_denom > 0 {
            stats.auto_accepted_count as f32 / auto_denom as f32
        } else {
            0.0
        };
        stats
    }

    pub fn from_items(items: &[MatchItem]) -> Self {
        let mut stats = Self {
            total_pages: items.len(),
            ..Self::default()
        };
        for item in items {
            match item.source {
                MatchSource::ByOrder => {
                    stats.by_order_count += 1;
                }
                MatchSource::Manual => {
                    if item.match_page.is_some() {
                        stats.manual_count += 1;
                    } else {
                        stats.unmatched_count += 1;
                    }
                }
                MatchSource::Auto => {
                    if let Some(ref d) = item.decision {
                        match d.status {
                            MatchStatus::Confirmed => stats.auto_accepted_count += 1,
                            MatchStatus::NeedsReview => stats.needs_review_count += 1,
                            MatchStatus::Unmatched | MatchStatus::Rejected => {
                                stats.unmatched_count += 1
                            }
                        }
                    } else if item.match_page.is_some() {
                        stats.auto_accepted_count += 1;
                    } else {
                        stats.unmatched_count += 1;
                    }
                }
            }
        }
        let auto_denom = stats.total_pages.saturating_sub(stats.by_order_count);
        stats.auto_coverage = if auto_denom > 0 {
            stats.auto_accepted_count as f32 / auto_denom as f32
        } else {
            0.0
        };
        stats
    }
}

#[derive(Debug, Clone)]
pub struct MatchItem {
    pub raw_page: PageRef,
    pub match_page: Option<PageRef>,
    pub source: MatchSource,
    pub similarity: Option<f32>,
    pub decision: Option<MatchDecision>,
}

impl MatchItem {
    pub fn is_locked(&self) -> bool {
        self.decision.as_ref().map(|d| d.locked).unwrap_or(false)
            || self.source == MatchSource::Manual
    }

    pub fn status(&self) -> MatchStatus {
        if let Some(ref d) = self.decision {
            d.status
        } else if self.match_page.is_none() {
            MatchStatus::Unmatched
        } else if self.source == MatchSource::ByOrder {
            MatchStatus::NeedsReview
        } else {
            MatchStatus::Confirmed
        }
    }

    pub fn second_best_gap(&self) -> Option<f32> {
        self.decision.as_ref().and_then(|d| d.second_best_gap)
    }

    pub fn reason(&self) -> Option<&str> {
        self.decision.as_ref().and_then(|d| d.reason.as_deref())
    }

    pub fn similarity_display(&self) -> String {
        if self.match_page.is_none() {
            return "未匹配".to_string();
        }
        match (self.source, self.similarity) {
            (MatchSource::Auto, Some(s)) => format!("{s:.4}"),
            (MatchSource::Manual, _) => "手动".to_string(),
            (MatchSource::ByOrder, _) => "按序·待复核".to_string(),
            (MatchSource::Auto, None) => "无分数".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MatchProgress {
    pub done: usize,
    pub total: usize,
    pub stage: String,
}

fn page_id_from_ref(page: &PageRef) -> PageId {
    PageId {
        source_root_id: page.source_root_id.clone(),
        relative_path: page.relative_path.clone(),
        region: page.region,
    }
}

/// Aspect-ratio-preserving resize with black padding to `target_size x target_size`,
/// normalized with ImageNet mean/std in CHW layout.
pub fn preprocess_image_for_matcher(img: &RgbImage, target_size: u32) -> Result<Vec<f32>, CoreError> {
    let (src_w, src_h) = img.dimensions();
    if src_w == 0 || src_h == 0 || target_size == 0 {
        return Err(CoreError::InvalidInput(
            "Image dimensions and target_size must be > 0".to_string(),
        ));
    }

    let scale = (target_size as f32 / src_w as f32).min(target_size as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, target_size);
    let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, target_size);

    let src_image = Image::from_vec_u8(src_w, src_h, img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("fast_image_resize src error: {e}")))?;
    let mut dst_image = Image::new(new_w, new_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src_image, &mut dst_image, None)
        .map_err(|e| CoreError::InvalidInput(format!("fast_image_resize resize error: {e}")))?;

    let resized = dst_image.buffer();
    let pad_x = (target_size - new_w) / 2;
    let pad_y = (target_size - new_h) / 2;

    let size = target_size as usize;
    let plane = size * size;
    let mut out = vec![0.0f32; 3 * plane];

    // Fill background with ImageNet-normalized black (0.0)
    for c in 0..3 {
        let fill = -IMAGENET_MEAN[c] / IMAGENET_STD[c];
        out[c * plane..(c + 1) * plane].fill(fill);
    }

    for y in 0..new_h as usize {
        for x in 0..new_w as usize {
            let src_idx = (y * new_w as usize + x) * 3;
            let dst_y = y + pad_y as usize;
            let dst_x = x + pad_x as usize;
            let dst_pos = dst_y * size + dst_x;
            for c in 0..3 {
                let v = resized[src_idx + c] as f32 / 255.0;
                out[c * plane + dst_pos] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }

    Ok(out)
}

fn validate_and_l2_normalize(v: &mut [f32]) -> Result<(), String> {
    if v.is_empty() {
        return Err("特征向量为空".to_string());
    }
    let mut norm_sq: f64 = 0.0;
    for &x in v.iter() {
        if !x.is_finite() {
            return Err("特征向量包含非有限值 (NaN/Inf)".to_string());
        }
        norm_sq += (x as f64) * (x as f64);
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= ZERO_NORM_EPS {
        return Err("特征向量为零范数（可能为空白页或模型输出异常）".to_string());
    }
    for x in v.iter_mut() {
        *x = ((*x as f64) / norm) as f32;
    }
    Ok(())
}

/// Layer 1: ResNet50 feature extraction adapter implementing `ports::FeatureExtractor`.
pub struct ResNet50FeatureExtractor {
    dino: bool,
    managed_session: Arc<Mutex<ManagedSession>>,
    target_size: u32,
    batch_size: usize,
    stage_label: String,
}

impl ResNet50FeatureExtractor {
    pub fn new(managed_session: Arc<Mutex<ManagedSession>>) -> Self {
        let dino=managed_session.lock().map(|s|s.key.model_id==ids::MATCHER_DINOV2).unwrap_or(false);
        Self {
            dino,
            managed_session,
            target_size: 224,
            batch_size: DEFAULT_BATCH_SIZE,
            stage_label: "extract_features".to_string(),
        }
    }

    pub fn with_stage_label(mut self, stage_label: impl Into<String>) -> Self {
        self.stage_label = stage_label.into();
        self
    }
}

impl FeatureExtractor for ResNet50FeatureExtractor {
    fn id(&self) -> &str {
        if self.dino {ids::MATCHER_DINOV2} else {ids::MATCHER_RESNET50}
    }

    fn extract(
        &mut self,
        pages: &[PageRef],
        ctx: &RunContext,
    ) -> Result<Vec<Embedding>, EngineError> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }

        let ort_session_arc = {
            let guard = self.managed_session.lock().map_err(|e| {
                EngineError::new(
                    PipelineStage::Match,
                    ErrorCode::Other,
                    format!("锁定托管匹配会话失败: {e}"),
                )
            })?;
            Arc::clone(&guard.session)
        };
        let mut session = ort_session_arc.lock().map_err(|e| {
            EngineError::new(
                PipelineStage::Match,
                ErrorCode::Other,
                format!("锁定 ORT 匹配会话失败: {e}"),
            )
        })?;

        let vecs = extract_features_batched_with_cancel(
            pages,
            &mut session,
            self.target_size,
            self.batch_size,
            &self.stage_label,
            Some(ctx),
            &|prog| ctx.report_progress(&prog.stage, prog.done, prog.total),
        )
        .map_err(|e| {
            if matches!(e, CoreError::InvalidInput(_)) {
                let code = if e.to_string().contains("已取消") {
                    ErrorCode::Cancelled
                } else {
                    ErrorCode::InvalidShape
                };
                EngineError::new(PipelineStage::Match, code, e.to_string())
            } else {
                EngineError::from(e)
            }
        })?;

        Ok(pages
            .iter()
            .zip(vecs)
            .map(|(page, vector)| Embedding {
                page_id: page_id_from_ref(page),
                vector,
            })
            .collect())
    }
}

fn extract_features_batched_with_cancel(
    pages: &[PageRef],
    session: &mut Session,
    target_size: u32,
    batch_size: usize,
    stage: &str,
    ctx: Option<&RunContext>,
    on_progress: &impl Fn(MatchProgress),
) -> Result<Vec<Vec<f32>>, CoreError> {
    let total = pages.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let mut features = Vec::with_capacity(total);
    let bs = batch_size.max(1);
    let size = target_size as usize;
    let chw_len = 3 * size * size;

    for (batch_idx, chunk) in pages.chunks(bs).enumerate() {
        if let Some(c) = ctx {
            if c.is_cancelled() {
                return Err(CoreError::InvalidInput("匹配特征提取已取消".to_string()));
            }
        }
        let mut batch_data = Vec::with_capacity(chunk.len() * chw_len);
        for page in chunk {
            let rgb = load_page_rgb(page)?;
            let tensor_chw = preprocess_image_for_matcher(&rgb, target_size)?;
            batch_data.extend_from_slice(&tensor_chw);
        }

        let input_array = Array4::from_shape_vec((chunk.len(), 3, size, size), batch_data)
            .map_err(|e| CoreError::Ort(format!("Failed to build input tensor: {e}")))?;
        let input_tensor = Tensor::from_array(input_array)
            .map_err(|e| CoreError::Ort(format!("Failed to create ORT tensor: {e}")))?;

        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| CoreError::Ort(format!("ONNX matcher inference failed: {e}")))?;

        if outputs.len() == 0 {
            return Err(CoreError::Ort("Matcher model returned no outputs".to_string()));
        }

        let (shape, data) = outputs.get("last_hidden_state").unwrap_or(&outputs[0])
            .try_extract_tensor::<f32>()
            .map_err(|e| CoreError::Ort(format!("Failed to extract output tensor: {e}")))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.len() < 2 || dims[0] != chunk.len() {
            return Err(CoreError::Ort(format!(
                "Unexpected matcher output shape: {dims:?}"
            )));
        }
        // DINOv2 exports all patches. Only the first (CLS) token describes the page.
        let stride: usize = dims[1..].iter().product();
        let feat_dim = if outputs.get("last_hidden_state").is_some() {
            if dims[1..] != [257,384] {
                return Err(CoreError::Ort(format!("Unexpected DINOv2 shape: {dims:?}")));
            }
            384
        } else {stride};
        if feat_dim == 0 || data.len() < chunk.len() * stride {
            return Err(CoreError::Ort(
                "Invalid feature dimension from matcher model".to_string(),
            ));
        }

        for (i, page) in chunk.iter().enumerate() {
            let start = i * stride;
            let mut vec = data[start..start + feat_dim].to_vec();
            validate_and_l2_normalize(&mut vec).map_err(|reason| {
                CoreError::InvalidInput(format!("页面 `{}` {reason}", page.display_name))
            })?;
            features.push(vec);
        }

        let done = ((batch_idx + 1) * bs).min(total);
        on_progress(MatchProgress {
            done,
            total,
            stage: stage.to_string(),
        });
    }

    Ok(features)
}

/// Layer 2: Safe cosine similarity matrix calculation.
/// Returns `None` for empty, mismatched-dimension, zero-norm, or non-finite embeddings
/// so invalid entries never pollute the assignment solver.
pub fn compute_similarity_matrix(raw: &[Embedding], cand: &[Embedding]) -> Vec<Vec<Option<f32>>> {
    compute_similarity_matrix_with_diagnostics(raw, cand).0
}

pub fn compute_similarity_matrix_with_diagnostics(
    raw: &[Embedding],
    cand: &[Embedding],
) -> (Vec<Vec<Option<f32>>>, Vec<String>) {
    let mut diagnostics = Vec::new();
    let mut matrix = Vec::with_capacity(raw.len());

    let validate_vec = |v: &[f32]| -> Result<f64, &'static str> {
        if v.is_empty() {
            return Err("empty_vector");
        }
        let mut norm_sq = 0.0f64;
        for &x in v {
            if !x.is_finite() {
                return Err("non_finite_value");
            }
            norm_sq += (x as f64) * (x as f64);
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= ZERO_NORM_EPS {
            return Err("zero_norm_vector");
        }
        Ok(norm)
    };

    let raw_norms: Vec<Result<f64, &'static str>> = raw
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let res = validate_vec(&e.vector);
            if let Err(code) = res {
                diagnostics.push(format!("raw[{i}] 无效向量: {code}"));
            }
            res
        })
        .collect();

    let cand_norms: Vec<Result<f64, &'static str>> = cand
        .iter()
        .enumerate()
        .map(|(j, e)| {
            let res = validate_vec(&e.vector);
            if let Err(code) = res {
                diagnostics.push(format!("cand[{j}] 无效向量: {code}"));
            }
            res
        })
        .collect();

    for (i, r) in raw.iter().enumerate() {
        let mut row = Vec::with_capacity(cand.len());
        let Ok(r_norm) = raw_norms[i] else {
            row.resize(cand.len(), None);
            matrix.push(row);
            continue;
        };
        for (j, c) in cand.iter().enumerate() {
            let Ok(c_norm) = cand_norms[j] else {
                row.push(None);
                continue;
            };
            if r.vector.len() != c.vector.len() {
                diagnostics.push(format!(
                    "维度不匹配: raw[{i}] len={} != cand[{j}] len={}",
                    r.vector.len(),
                    c.vector.len()
                ));
                row.push(None);
                continue;
            }
            let dot: f64 = r
                .vector
                .iter()
                .zip(c.vector.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let sim = dot / (r_norm * c_norm);
            if !sim.is_finite() {
                diagnostics.push(format!("相似度非有限值: raw[{i}], cand[{j}]"));
                row.push(None);
            } else {
                row.push(Some(sim.clamp(-1.0, 1.0) as f32));
            }
        }
        matrix.push(row);
    }

    (matrix, diagnostics)
}

/// Legacy global one-to-one optimal assignment using Kuhn-Munkres (Hungarian algorithm).
/// Handles rectangular matrices (N > M or N < M) by padding with zero-weight dummy columns/rows.
pub fn hungarian_match(sim_matrix: &[Vec<f32>]) -> Vec<(usize, Option<usize>, f32)> {
    let n = sim_matrix.len();
    if n == 0 {
        return Vec::new();
    }
    let m = sim_matrix[0].len();
    if m == 0 {
        return (0..n).map(|i| (i, None, 0.0)).collect();
    }

    let dim = n.max(m);
    let mut weights = Matrix::new(dim, dim, 0i64);
    for r in 0..n {
        for c in 0..m {
            let sim = sim_matrix[r].get(c).copied().unwrap_or(0.0);
            let w = if sim.is_finite() {
                ((sim as f64) * LEGACY_WEIGHT_SCALE).round() as i64
            } else {
                0
            };
            weights[(r, c)] = w;
        }
    }

    let (_total, assignments) = kuhn_munkres(&weights);
    (0..n)
        .map(|r| {
            let c = assignments[r];
            if c < m {
                let sim = sim_matrix[r].get(c).copied().unwrap_or(0.0);
                (r, Some(c), sim)
            } else {
                (r, None, 0.0)
            }
        })
        .collect()
}

/// Legacy greedy matching fallback (each raw page picks its highest-similarity candidate independently).
pub fn greedy_match(sim_matrix: &[Vec<f32>]) -> Vec<(usize, Option<usize>, f32)> {
    sim_matrix
        .iter()
        .enumerate()
        .map(|(r, row)| {
            if row.is_empty() {
                return (r, None, 0.0);
            }
            let (best_c, best_sim) = row
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|(ia, a), (ib, b)| {
                    a.partial_cmp(b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(idx, &val)| (idx, val))
                .unwrap_or((0, 0.0));
            (r, Some(best_c), best_sim)
        })
        .collect()
}

/// Two-level Kuhn-Munkres assignment over unlocked rows and unlocked candidate columns:
/// 1. Edges below `threshold` or `None` are masked with weight `-1`.
/// 2. Each unlocked row has an unmatched virtual slot with weight `0`.
/// 3. Each valid edge (`score >= threshold`) receives `MATCH_BONUS + scaled_score + tie_break`,
///    where `MATCH_BONUS` is strictly greater than the maximum possible total score term of all rows.
///    Therefore, the solver strictly maximizes the number of valid pairs first, and then maximizes
///    total similarity deterministically.
fn solve_unlocked_hungarian(
    sim_matrix: &[Vec<Option<f32>>],
    unlocked_rows: &[usize],
    unlocked_cols: &[usize],
    threshold: f32,
) -> Vec<(usize, Option<usize>)> {
    let r_len = unlocked_rows.len();
    let c_len = unlocked_cols.len();
    if r_len == 0 {
        return Vec::new();
    }
    if c_len == 0 {
        return unlocked_rows.iter().map(|&r| (r, None)).collect();
    }

    let use_tie_break = r_len.saturating_mul(c_len) <= 10_000;
    let tie_stride: i64 = if use_tie_break {
        ((r_len as i64) * (r_len as i64) * (c_len as i64)) + 1
    } else {
        1
    };
    let max_tie: i64 = if use_tie_break {
        (r_len as i64) * (c_len as i64)
    } else {
        0
    };
    // Normalized score term maps [-1.0, 1.0] -> [0, 20_000].
    let max_score_term: i64 = (2.0 * SCORE_UNIT_SCALE).round() as i64 * tie_stride + max_tie;
    let match_bonus: i64 = (r_len as i64) * max_score_term + 1;

    // Rows 0..r_len are unlocked raw pages.
    // Cols 0..c_len are unlocked candidate pages.
    // Cols c_len..(c_len + r_len) are virtual "unmatched" slots (weight 0).
    let dim = r_len + c_len;
    let mut weights = Matrix::new(dim, dim, 0i64);

    for (ri, &raw_idx) in unlocked_rows.iter().enumerate() {
        for (ci, &cand_idx) in unlocked_cols.iter().enumerate() {
            let sim_opt = sim_matrix
                .get(raw_idx)
                .and_then(|row| row.get(cand_idx))
                .copied()
                .flatten();
            match sim_opt {
                Some(sim) if sim.is_finite() && sim >= threshold => {
                    let scaled = ((sim.clamp(-1.0, 1.0) as f64 + 1.0) * SCORE_UNIT_SCALE).round() as i64;
                    let tie = if use_tie_break {
                        // Non-separable tie-break so diagonal (0->0, 1->1) strictly beats anti-diagonal.
                        ((r_len - ri) as i64) * ((c_len - ci) as i64)
                    } else {
                        0
                    };
                    weights[(ri, ci)] = match_bonus + scaled * tie_stride + tie;
                }
                _ => {
                    // Strictly worse than the virtual unmatched slot (0).
                    weights[(ri, ci)] = -1;
                }
            }
        }
    }

    let (_total, assignments) = kuhn_munkres(&weights);
    unlocked_rows
        .iter()
        .enumerate()
        .map(|(ri, &raw_idx)| {
            let chosen_ci = assignments[ri];
            if chosen_ci < c_len {
                let cand_idx = unlocked_cols[chosen_ci];
                let valid = sim_matrix
                    .get(raw_idx)
                    .and_then(|row| row.get(cand_idx))
                    .copied()
                    .flatten()
                    .map(|s| s.is_finite() && s >= threshold)
                    .unwrap_or(false);
                if valid {
                    (raw_idx, Some(cand_idx))
                } else {
                    (raw_idx, None)
                }
            } else {
                (raw_idx, None)
            }
        })
        .collect()
}

fn solve_unlocked_greedy(
    sim_matrix: &[Vec<Option<f32>>],
    unlocked_rows: &[usize],
    unlocked_cols: &[usize],
    threshold: f32,
) -> Vec<(usize, Option<usize>)> {
    unlocked_rows
        .iter()
        .map(|&raw_idx| {
            let mut best: Option<(usize, f32)> = None;
            for &cand_idx in unlocked_cols {
                let Some(sim) = sim_matrix
                    .get(raw_idx)
                    .and_then(|row| row.get(cand_idx))
                    .copied()
                    .flatten()
                else {
                    continue;
                };
                if !sim.is_finite() || sim < threshold {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((best_c, best_s)) => {
                        sim > best_s || (sim == best_s && cand_idx < best_c)
                    }
                };
                if replace {
                    best = Some((cand_idx, sim));
                }
            }
            (raw_idx, best.map(|(c, _)| c))
        })
        .collect()
}

fn top_k_candidates(
    row: &[Option<f32>],
    candidate_pages: &[PageRef],
    top_k: usize,
) -> (Vec<MatchCandidate>, Option<f32>, Option<f32>) {
    let mut scored: Vec<(usize, f32)> = row
        .iter()
        .enumerate()
        .filter_map(|(c_idx, v)| {
            v.filter(|s| s.is_finite() && c_idx < candidate_pages.len())
                .map(|s| (c_idx, s))
        })
        .collect();
    scored.sort_by(|(ia, a), (ib, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let best_score = scored.first().map(|(_, s)| *s);
    let second_best_gap = if scored.len() >= 2 {
        Some((scored[0].1 - scored[1].1).max(0.0))
    } else {
        None
    };
    let k = top_k.max(1);
    let candidates = scored
        .into_iter()
        .take(k)
        .map(|(c_idx, score)| MatchCandidate {
            page_id: page_id_from_ref(&candidate_pages[c_idx]),
            score,
        })
        .collect();
    (candidates, best_score, second_best_gap)
}

/// Layers 3 & 4: Assign matches respecting manual locks, threshold gating, virtual unmatched slots,
/// and review policy (Top-K candidates, second-best gap, status, and human-readable reasons).
pub fn assign_matches(
    raw_pages: &[PageRef],
    candidate_pages: &[PageRef],
    sim_matrix: &[Vec<Option<f32>>],
    options: &AssignmentOptions,
) -> Vec<MatchDecision> {
    let n = raw_pages.len();
    let m = candidate_pages.len();
    if n == 0 {
        return Vec::new();
    }

    let mut locked_by_row: Vec<Option<usize>> = vec![None; n];
    let mut used_locked_cols: HashSet<usize> = HashSet::new();
    for &(r, c) in &options.locked_assignments {
        if r < n && c < m && locked_by_row[r].is_none() {
            locked_by_row[r] = Some(c);
            used_locked_cols.insert(c);
        }
    }

    let unlocked_rows: Vec<usize> = (0..n).filter(|&r| locked_by_row[r].is_none()).collect();
    let unlocked_cols: Vec<usize> = (0..m).filter(|&c| !used_locked_cols.contains(&c)).collect();
    let all_cols: Vec<usize> = (0..m).collect();

    let unlocked_pairs = match options.strategy {
        AssignmentStrategy::Hungarian => {
            solve_unlocked_hungarian(sim_matrix, &unlocked_rows, &unlocked_cols, options.threshold)
        }
        AssignmentStrategy::Greedy => {
            solve_unlocked_greedy(sim_matrix, &unlocked_rows, &all_cols, options.threshold)
        }
    };

    let mut assigned_by_row: Vec<Option<usize>> = locked_by_row.clone();
    for (r, c_opt) in unlocked_pairs {
        assigned_by_row[r] = c_opt;
    }

    let mut decisions = Vec::with_capacity(n);
    for (r, raw_page) in raw_pages.iter().enumerate() {
        let raw_id = page_id_from_ref(raw_page);
        let row_slice = sim_matrix.get(r).map(|v| v.as_slice()).unwrap_or(&[]);
        let (candidates, best_score, second_best_gap) =
            top_k_candidates(row_slice, candidate_pages, options.top_k);

        if let Some(locked_c) = locked_by_row[r] {
            let mut d = MatchDecision::manual(
                raw_id,
                Some(page_id_from_ref(&candidate_pages[locked_c])),
                MatchStatus::Confirmed,
                Some("人工锁定".to_string()),
            );
            d.candidates = candidates;
            d.second_best_gap = second_best_gap;
            decisions.push(d);
            continue;
        }

        if best_score.is_none() {
            let mut d = MatchDecision::auto(
                raw_id,
                None,
                None,
                candidates,
                MatchStatus::Unmatched,
                Some("无效特征或空白页（无可用相似度）".to_string()),
            );
            d.second_best_gap = None;
            decisions.push(d);
            continue;
        }

        match assigned_by_row[r] {
            Some(c_idx) => {
                let score = row_slice
                    .get(c_idx)
                    .copied()
                    .flatten()
                    .filter(|s| s.is_finite());
                let (status, reason) = match second_best_gap {
                    Some(gap) if gap < options.margin_threshold => (
                        MatchStatus::NeedsReview,
                        Some(format!(
                            "次优差距过小（{gap:.4} < {:.2}），疑似重复封面或相似页",
                            options.margin_threshold
                        )),
                    ),
                    _ => (MatchStatus::Confirmed, None),
                };
                let mut d = MatchDecision::auto(
                    raw_id,
                    Some(page_id_from_ref(&candidate_pages[c_idx])),
                    score,
                    candidates,
                    status,
                    reason,
                );
                d.second_best_gap = second_best_gap;
                decisions.push(d);
            }
            None => {
                let reason = match best_score {
                    Some(best) if best < options.threshold => {
                        format!("低于阈值（最高 {best:.4} < {:.2}）", options.threshold)
                    }
                    Some(_) => "全局分配未选中（候选已被更优配对占用）".to_string(),
                    None => "无可用候选".to_string(),
                };
                let mut d = MatchDecision::auto(
                    raw_id,
                    None,
                    best_score,
                    candidates,
                    MatchStatus::Unmatched,
                    Some(reason),
                );
                d.second_best_gap = second_best_gap;
                decisions.push(d);
            }
        }
    }

    decisions
}

/// Converts `MatchDecision`s produced by `assign_matches` back into UI-compatible `MatchItem`s.
pub fn decisions_to_match_items(
    raw_pages: &[PageRef],
    candidate_pages: &[PageRef],
    decisions: Vec<MatchDecision>,
) -> Vec<MatchItem> {
    decisions
        .into_iter()
        .enumerate()
        .map(|(i, decision)| {
            let raw_page = raw_pages[i].clone();
            let match_page = decision.matched_page.as_ref().and_then(|pid| {
                candidate_pages
                    .iter()
                    .find(|c| page_id_from_ref(c) == *pid)
                    .cloned()
            });
            let source = decision.source;
            let similarity = decision.score;
            MatchItem {
                raw_page,
                match_page,
                source,
                similarity,
                decision: Some(decision),
            }
        })
        .collect()
}

/// Normalizes macOS APFS/HFS+ NFD Japanese kana combining marks (`\u{3099}`, `\u{309A}`)
/// to NFC precomposed characters, then applies ASCII lowercase folding.
pub fn normalize_filename_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\u{3099}' => {
                if let Some(prev) = out.pop() {
                    let composed = match prev {
                        'か' => Some('が'), 'き' => Some('ぎ'), 'く' => Some('ぐ'), 'け' => Some('げ'), 'こ' => Some('ご'),
                        'さ' => Some('ざ'), 'し' => Some('じ'), 'す' => Some('ず'), 'せ' => Some('ぜ'), 'そ' => Some('ぞ'),
                        'た' => Some('だ'), 'ち' => Some('ぢ'), 'つ' => Some('づ'), 'て' => Some('で'), 'と' => Some('ど'),
                        'は' => Some('ば'), 'ひ' => Some('び'), 'ふ' => Some('ぶ'), 'へ' => Some('べ'), 'ほ' => Some('ぼ'),
                        'う' => Some('ゔ'), 'ゝ' => Some('ゞ'),
                        'カ' => Some('ガ'), 'キ' => Some('ギ'), 'ク' => Some('グ'), 'ケ' => Some('ゲ'), 'コ' => Some('ゴ'),
                        'サ' => Some('ザ'), 'シ' => Some('ジ'), 'ス' => Some('ズ'), 'セ' => Some('ゼ'), 'ソ' => Some('ゾ'),
                        'タ' => Some('ダ'), 'チ' => Some('ヂ'), 'ツ' => Some('ヅ'), 'テ' => Some('デ'), 'ト' => Some('ド'),
                        'ハ' => Some('バ'), 'ヒ' => Some('ビ'), 'フ' => Some('ブ'), 'ヘ' => Some('ベ'), 'ホ' => Some('ボ'),
                        'ウ' => Some('ヴ'), 'ワ' => Some('ヷ'), 'ヰ' => Some('ヸ'), 'ヱ' => Some('ヹ'), 'ヲ' => Some('ヺ'),
                        'ヽ' => Some('ヾ'),
                        _ => None,
                    };
                    if let Some(ch) = composed {
                        out.push(ch);
                    } else {
                        out.push(prev);
                        out.push(c);
                    }
                } else {
                    out.push(c);
                }
            }
            '\u{309A}' => {
                if let Some(prev) = out.pop() {
                    let composed = match prev {
                        'は' => Some('ぱ'), 'ひ' => Some('ぴ'), 'ふ' => Some('ぷ'), 'へ' => Some('ぺ'), 'ほ' => Some('ぽ'),
                        'ハ' => Some('パ'), 'ヒ' => Some('ピ'), 'フ' => Some('プ'), 'ヘ' => Some('ペ'), 'ホ' => Some('ポ'),
                        _ => None,
                    };
                    if let Some(ch) = composed {
                        out.push(ch);
                    } else {
                        out.push(prev);
                        out.push(c);
                    }
                } else {
                    out.push(c);
                }
            }
            _ => out.push(c.to_ascii_lowercase()),
        }
    }
    out
}

fn page_name_stem_key(page: &PageRef) -> String {
    let base = if let Some(stem) = page
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
    {
        match page.region {
            crate::split::CropRegion::Full => stem.to_string(),
            crate::split::CropRegion::RightHalf => format!("{stem}_1"),
            crate::split::CropRegion::LeftHalf => format!("{stem}_2"),
        }
    } else {
        page.display_name.clone()
    };
    normalize_filename_key(&base)
}

fn page_relative_parent_key(page: &PageRef) -> String {
    if !page.relative_path.as_os_str().is_empty() && page.relative_path.is_relative() {
        if let Some(parent) = page.relative_path.parent() {
            return normalize_filename_key(&parent.to_string_lossy());
        }
    }
    String::new()
}

/// Deterministic filename-stem matching (ignoring file extensions).
/// Only matches when raw and candidate share the exact same filename stem (case-insensitive).
/// Unmatched raw pages remain unmatched and are never force-paired.
pub fn match_by_name(
    raw_pages: &[PageRef],
    candidate_pages: &[PageRef],
) -> Result<Vec<MatchItem>, CoreError> {
    if raw_pages.is_empty() {
        return Ok(Vec::new());
    }
    if candidate_pages.is_empty() {
        return Err(CoreError::InvalidInput(
            "候选目录为空，无法执行按名字匹配".to_string(),
        ));
    }

    let mut by_stem: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, cand) in candidate_pages.iter().enumerate() {
        by_stem
            .entry(page_name_stem_key(cand))
            .or_default()
            .push(idx);
    }

    let mut items = Vec::with_capacity(raw_pages.len());
    for raw_page in raw_pages {
        let raw_id = page_id_from_ref(raw_page);
        let key = page_name_stem_key(raw_page);
        let raw_parent = page_relative_parent_key(raw_page);
        let chosen = by_stem.get(&key).and_then(|indices| {
            indices
                .iter()
                .copied()
                .find(|&idx| page_relative_parent_key(&candidate_pages[idx]) == raw_parent)
                .or_else(|| {
                    indices.iter().copied().find(|&idx| {
                        raw_parent.is_empty()
                            || page_relative_parent_key(&candidate_pages[idx]).is_empty()
                    })
                })
        });

        if let Some(cand_idx) = chosen {
            let cand = candidate_pages[cand_idx].clone();
            let cand_id = page_id_from_ref(&cand);
            let decision = MatchDecision::manual(
                raw_id,
                Some(cand_id),
                MatchStatus::Confirmed,
                Some("按文件名匹配（忽略后缀）".to_string()),
            );
            let mut decision = decision;
            decision.source = MatchSource::Auto;
            decision.locked = false;
            items.push(MatchItem {
                raw_page: raw_page.clone(),
                match_page: Some(cand),
                similarity: None,
                source: MatchSource::Auto,
                decision: Some(decision),
            });
        } else {
            let decision = MatchDecision::manual(
                raw_id,
                None,
                MatchStatus::Unmatched,
                Some("未找到同名上层图".to_string()),
            );
            let mut decision = decision;
            decision.source = MatchSource::Auto;
            decision.locked = false;
            items.push(MatchItem {
                raw_page: raw_page.clone(),
                match_page: None,
                similarity: None,
                source: MatchSource::Auto,
                decision: Some(decision),
            });
        }
    }

    Ok(items)
}

/// Explicit position-based pairing requested by the user.
/// Never fabricates similarity scores (`similarity` is always `None`).
pub fn match_by_order(
    raw_pages: &[PageRef],
    candidate_pages: &[PageRef],
) -> Result<Vec<MatchItem>, CoreError> {
    if raw_pages.is_empty() {
        return Ok(Vec::new());
    }
    if candidate_pages.is_empty() {
        return Err(CoreError::InvalidInput(
            "候选目录为空，无法执行按页序配对".to_string(),
        ));
    }
    Ok(raw_pages
        .iter()
        .enumerate()
        .map(|(i, raw_page)| {
            let matched = candidate_pages.get(i).cloned();
            let decision = MatchDecision::by_order(
                page_id_from_ref(raw_page),
                matched.as_ref().map(page_id_from_ref),
                Some("按页序配对（无模型分数，待人工复核）".to_string()),
            );
            MatchItem {
                raw_page: raw_page.clone(),
                match_page: matched,
                source: MatchSource::ByOrder,
                similarity: None,
                decision: Some(decision),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn dummy_page(name: &str) -> PageRef {
        let rel = std::path::PathBuf::from(format!("{name}.png"));
        PageRef {
            path: rel.clone(),
            region: crate::split::CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: "test".to_string(),
            relative_path: rel,
            content_fingerprint: None,
        }
    }

    fn emb(name: &str, vector: Vec<f32>) -> Embedding {
        Embedding {
            page_id: page_id_from_ref(&dummy_page(name)),
            vector,
        }
    }

    #[test]
    fn test_hungarian_square_matrix() {
        let sim = vec![
            vec![0.9, 0.2, 0.1],
            vec![0.1, 0.8, 0.3],
            vec![0.2, 0.1, 0.95],
        ];
        let res = hungarian_match(&sim);
        assert_eq!(res.len(), 3);
        assert_eq!(res[0].1, Some(0));
        assert_eq!(res[1].1, Some(1));
        assert_eq!(res[2].1, Some(2));
    }

    #[test]
    fn test_hungarian_more_rows_than_cols() {
        let sim = vec![
            vec![0.9, 0.1],
            vec![0.2, 0.85],
            vec![0.3, 0.4],
        ];
        let res = hungarian_match(&sim);
        assert_eq!(res.len(), 3);
        assert_eq!(res[0].1, Some(0));
        assert_eq!(res[1].1, Some(1));
        assert_eq!(res[2].1, None);
    }

    #[test]
    fn test_hungarian_more_cols_than_rows() {
        let sim = vec![
            vec![0.1, 0.9, 0.2],
            vec![0.8, 0.2, 0.3],
        ];
        let res = hungarian_match(&sim);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].1, Some(1));
        assert_eq!(res[1].1, Some(0));
    }

    #[test]
    fn test_hungarian_global_optimum_beats_greedy() {
        let sim = vec![
            vec![0.95, 0.85],
            vec![0.90, 0.10],
        ];
        let greedy = greedy_match(&sim);
        assert_eq!(greedy[0].1, Some(0));
        assert_eq!(greedy[1].1, Some(0));

        let hung = hungarian_match(&sim);
        let used: HashSet<usize> = hung.iter().filter_map(|(_, c, _)| *c).collect();
        assert_eq!(used.len(), 2);
        assert_eq!(hung[0].1, Some(1));
        assert_eq!(hung[1].1, Some(0));
    }

    #[test]
    fn test_t06_two_level_hungarian_maximizes_qualified_pairs_first() {
        // Classic T06 sample:
        // [[0.99, 0.76], [0.76, 0.74]], threshold = 0.75
        // Must pick (0 -> 1: 0.76) and (1 -> 0: 0.76) (2 qualified pairs),
        // NOT (0 -> 0: 0.99) + (1 -> unmatched) (only 1 qualified pair).
        let raw = vec![dummy_page("r0"), dummy_page("r1")];
        let cand = vec![dummy_page("c0"), dummy_page("c1")];
        let sim = vec![
            vec![Some(0.99), Some(0.76)],
            vec![Some(0.76), Some(0.74)],
        ];
        let opts = AssignmentOptions {
            strategy: AssignmentStrategy::Hungarian,
            threshold: 0.75,
            top_k: 3,
            margin_threshold: 0.03,
            locked_assignments: Vec::new(),
        };

        let decisions = assign_matches(&raw, &cand, &sim, &opts);
        assert_eq!(decisions.len(), 2);
        assert_eq!(decisions[0].matched_page, Some(page_id_from_ref(&cand[1])));
        assert!((decisions[0].score.unwrap() - 0.76).abs() < 1e-6);
        assert_eq!(decisions[1].matched_page, Some(page_id_from_ref(&cand[0])));
        assert!((decisions[1].score.unwrap() - 0.76).abs() < 1e-6);

        let stats = MatchStats::from_decisions(&decisions);
        assert_eq!(stats.auto_accepted_count + stats.needs_review_count, 2);
        assert_eq!(stats.unmatched_count, 0);
    }

    #[test]
    fn test_t06_missing_pages_n_gt_m_and_n_lt_m() {
        let raw3 = vec![dummy_page("r0"), dummy_page("r1"), dummy_page("r2")];
        let cand2 = vec![dummy_page("c0"), dummy_page("c1")];
        let sim_3x2 = vec![
            vec![Some(0.92), Some(0.10)],
            vec![Some(0.15), Some(0.88)],
            vec![Some(0.80), Some(0.79)],
        ];
        let opts = AssignmentOptions::default();
        let d_3x2 = assign_matches(&raw3, &cand2, &sim_3x2, &opts);
        assert_eq!(d_3x2[0].matched_page, Some(page_id_from_ref(&cand2[0])));
        assert_eq!(d_3x2[1].matched_page, Some(page_id_from_ref(&cand2[1])));
        assert!(d_3x2[2].matched_page.is_none());
        assert_eq!(d_3x2[2].status, MatchStatus::Unmatched);
        assert!(d_3x2[2].reason.as_deref().unwrap().contains("全局分配未选中"));

        let raw2 = vec![dummy_page("r0"), dummy_page("r1")];
        let cand3 = vec![dummy_page("c0"), dummy_page("c1"), dummy_page("c2")];
        let sim_2x3 = vec![
            vec![Some(0.10), Some(0.95), Some(0.20)],
            vec![Some(0.91), Some(0.15), Some(0.10)],
        ];
        let d_2x3 = assign_matches(&raw2, &cand3, &sim_2x3, &opts);
        assert_eq!(d_2x3[0].matched_page, Some(page_id_from_ref(&cand3[1])));
        assert_eq!(d_2x3[1].matched_page, Some(page_id_from_ref(&cand3[0])));
    }

    #[test]
    fn test_t06_duplicate_cover_triggers_needs_review_and_gap() {
        let raw = vec![dummy_page("cover")];
        let cand = vec![dummy_page("c0"), dummy_page("c1"), dummy_page("c2")];
        let sim = vec![vec![Some(0.90), Some(0.885), Some(0.40)]];
        let opts = AssignmentOptions {
            threshold: 0.75,
            top_k: 3,
            margin_threshold: 0.03,
            ..AssignmentOptions::default()
        };

        let decisions = assign_matches(&raw, &cand, &sim, &opts);
        let d = &decisions[0];
        assert_eq!(d.status, MatchStatus::NeedsReview);
        assert_eq!(d.candidates.len(), 3);
        let gap = d.second_best_gap.expect("gap must be recorded");
        assert!((gap - 0.015).abs() < 1e-5);
        assert!(d.reason.as_deref().unwrap().contains("次优差距过小"));
    }

    #[test]
    fn test_t06_invalid_zero_nan_and_mismatched_embeddings_are_safe() {
        let raw = vec![
            emb("valid", vec![1.0, 0.0]),
            emb("zero", vec![0.0, 0.0]),
            emb("nan", vec![f32::NAN, 1.0]),
            emb("mismatch", vec![1.0, 0.0, 0.0]),
        ];
        let cand = vec![
            emb("c0", vec![1.0, 0.0]),
            emb("c_inf", vec![f32::INFINITY, 0.0]),
        ];
        let (mat, diags) = compute_similarity_matrix_with_diagnostics(&raw, &cand);
        assert!(!diags.is_empty());
        assert!((mat[0][0].unwrap() - 1.0).abs() < 1e-6);
        assert!(mat[0][1].is_none());
        assert!(mat[1][0].is_none());
        assert!(mat[2][0].is_none());
        assert!(mat[3][0].is_none());

        let raw_pages = vec![
            dummy_page("valid"),
            dummy_page("zero"),
            dummy_page("nan"),
            dummy_page("mismatch"),
        ];
        let cand_pages = vec![dummy_page("c0"), dummy_page("c_inf")];
        let decisions = assign_matches(&raw_pages, &cand_pages, &mat, &AssignmentOptions::default());
        assert_eq!(decisions[0].matched_page, Some(page_id_from_ref(&cand_pages[0])));
        for d in &decisions[1..4] {
            assert!(d.matched_page.is_none());
            assert_eq!(d.status, MatchStatus::Unmatched);
            assert!(d.reason.as_deref().unwrap().contains("无效特征或空白页"));
        }
    }

    #[test]
    fn test_t06_locked_assignments_are_preserved_and_deducted_from_pool() {
        let raw = vec![dummy_page("r0"), dummy_page("r1")];
        let cand = vec![dummy_page("c0"), dummy_page("c1")];
        // Without lock, r0 would strongly prefer c0 (0.99).
        // With lock (r0 -> c1), c1 is deducted and r1 must get c0.
        let sim = vec![
            vec![Some(0.99), Some(0.40)],
            vec![Some(0.85), Some(0.95)],
        ];
        let opts = AssignmentOptions {
            locked_assignments: vec![(0, 1)],
            threshold: 0.75,
            ..AssignmentOptions::default()
        };
        let decisions = assign_matches(&raw, &cand, &sim, &opts);
        assert!(decisions[0].locked);
        assert_eq!(decisions[0].source, MatchSource::Manual);
        assert!(decisions[0].score.is_none());
        assert_eq!(decisions[0].matched_page, Some(page_id_from_ref(&cand[1])));

        assert!(!decisions[1].locked);
        assert_eq!(decisions[1].source, MatchSource::Auto);
        assert_eq!(decisions[1].matched_page, Some(page_id_from_ref(&cand[0])));
        assert!((decisions[1].score.unwrap() - 0.85).abs() < 1e-6);
    }

    #[test]
    fn test_t06_equal_scores_are_deterministic() {
        let raw = vec![dummy_page("r0"), dummy_page("r1")];
        let cand = vec![dummy_page("c0"), dummy_page("c1")];
        let sim = vec![
            vec![Some(0.80), Some(0.80)],
            vec![Some(0.80), Some(0.80)],
        ];
        let opts = AssignmentOptions::default();
        let d1 = assign_matches(&raw, &cand, &sim, &opts);
        let d2 = assign_matches(&raw, &cand, &sim, &opts);
        assert_eq!(d1, d2);
        assert_eq!(d1[0].matched_page, Some(page_id_from_ref(&cand[0])));
        assert_eq!(d1[1].matched_page, Some(page_id_from_ref(&cand[1])));
    }

    #[test]
    fn test_t06_by_order_excluded_from_auto_stats() {
        let r0 = dummy_page("r0");
        let r1 = dummy_page("r1");
        let c0 = dummy_page("c0");
        let c1 = dummy_page("c1");
        let decisions = vec![
            MatchDecision::auto(
                page_id_from_ref(&r0),
                Some(page_id_from_ref(&c0)),
                Some(0.92),
                Vec::new(),
                MatchStatus::Confirmed,
                None,
            ),
            MatchDecision::by_order(
                page_id_from_ref(&r1),
                Some(page_id_from_ref(&c1)),
                Some("by order".to_string()),
            ),
        ];
        let stats = MatchStats::from_decisions(&decisions);
        assert_eq!(stats.total_pages, 2);
        assert_eq!(stats.by_order_count, 1);
        assert_eq!(stats.auto_accepted_count, 1);
        assert_eq!(stats.needs_review_count, 0);
        // auto_denom = 2 - 1 = 1 -> auto_coverage = 1.0 (ByOrder excluded from auto denominator).
        assert!((stats.auto_coverage - 1.0).abs() < 1e-6);

        let only_by_order = vec![MatchDecision::by_order(
            page_id_from_ref(&r0),
            Some(page_id_from_ref(&c0)),
            None,
        )];
        let stats_bo = MatchStats::from_decisions(&only_by_order);
        assert_eq!(stats_bo.auto_accepted_count, 0);
        assert_eq!(stats_bo.by_order_count, 1);
        assert_eq!(stats_bo.auto_coverage, 0.0);
    }

    #[test]
    fn test_match_by_name_ignores_extension_and_skips_unmatched() {
        let make = |path: &str, rel: &str| PageRef {
            path: std::path::PathBuf::from(path),
            relative_path: std::path::PathBuf::from(rel),
            region: crate::split::CropRegion::Full,
            display_name: std::path::Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(rel)
                .to_string(),
            content_fingerprint: None,
            source_root_id: String::new(),
        };
        let raws = vec![
            make("raw/001.png", "001.png"),
            make("raw/002.WEBP", "002.WEBP"),
            make("raw/003.png", "003.png"),
        ];
        let cands = vec![
            make("top/002.jpg", "002.jpg"),
            make("top/001.jpeg", "001.jpeg"),
            make("top/999.png", "999.png"),
        ];
        let items = match_by_name(&raws, &cands).expect("match_by_name should succeed");
        assert_eq!(items.len(), 3);
        assert_eq!(
            items[0].match_page.as_ref().map(|p| p.path.as_path()),
            Some(std::path::Path::new("top/001.jpeg"))
        );
        assert_eq!(
            items[1].match_page.as_ref().map(|p| p.path.as_path()),
            Some(std::path::Path::new("top/002.jpg"))
        );
        assert!(items[2].match_page.is_none());
        assert_eq!(
            items[2].decision.as_ref().map(|d| d.status),
            Some(MatchStatus::Unmatched)
        );
    }

    #[test]
    fn test_match_by_order_has_no_fabricated_score() {
        let raw = vec![dummy_page("r1"), dummy_page("r2"), dummy_page("r3")];
        let cand = vec![dummy_page("c1"), dummy_page("c2")];
        let items = match_by_order(&raw, &cand).expect("by-order ok");
        assert_eq!(items.len(), 3);
        for item in &items {
            assert_eq!(item.source, MatchSource::ByOrder);
            assert!(item.similarity.is_none());
        }
        assert!(items[0].match_page.is_some());
        assert!(items[1].match_page.is_some());
        assert!(items[2].match_page.is_none());
        assert_eq!(items[0].similarity_display(), "按序·待复核");
        assert_eq!(items[2].similarity_display(), "未匹配");
    }

    #[test]
    fn test_match_by_order_empty_candidates_errors() {
        let raw = vec![dummy_page("r1")];
        let err = match_by_order(&raw, &[]).expect_err("empty candidates must err");
        assert!(err.to_string().contains("候选目录为空"));
    }

    #[test]
    fn test_normalize_filename_key_nfd_to_nfc_kana() {
        assert_eq!(
            normalize_filename_key("か\u{3099}01"),
            normalize_filename_key("が01")
        );
        assert_eq!(
            normalize_filename_key("カ\u{3099}は\u{309A}ウ\u{3099}_AB"),
            normalize_filename_key("ガぱヴ_ab")
        );
    }

    #[test]
    fn test_match_by_name_no_double_suffix_and_no_cross_chapter_pairing() {
        let virtual_spread = PageRef {
            path: std::path::PathBuf::new(),
            relative_path: std::path::PathBuf::from("001_1.png"),
            region: crate::split::CropRegion::RightHalf,
            display_name: "001_1".to_string(),
            content_fingerprint: None,
            source_root_id: String::new(),
        };
        assert_eq!(page_name_stem_key(&virtual_spread), "001_1");

        let make_sub = |rel: &str| PageRef {
            path: std::path::PathBuf::from(rel),
            relative_path: std::path::PathBuf::from(rel),
            region: crate::split::CropRegion::Full,
            display_name: "001".to_string(),
            content_fingerprint: None,
            source_root_id: String::new(),
        };
        // Distinct non-empty chapters (ch01 vs ch02) must NOT cross-pair
        let raws = vec![make_sub("ch01/001.png")];
        let cands_other_chapter = vec![make_sub("ch02/001.png")];
        let cross = match_by_name(&raws, &cands_other_chapter).expect("match_by_name");
        assert!(cross[0].match_page.is_none());

        // Chapter raw vs flat candidate still falls back safely
        let cands_flat = vec![make_sub("001.png")];
        let flat_fallback = match_by_name(&raws, &cands_flat).expect("match_by_name flat");
        assert!(flat_fallback[0].match_page.is_some());
    }
}
