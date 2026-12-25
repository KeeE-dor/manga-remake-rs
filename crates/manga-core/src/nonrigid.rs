use image::{GrayImage, RgbImage};
use rayon::prelude::*;

const GRID_CELLS: usize = 12;
const GRID_NODES: usize = GRID_CELLS + 1;
const PATCH_RADIUS: i32 = 12;
const PATCH_STEP: i32 = 2;
const MIN_TEXTURE_STD: f32 = 12.0;
const MAX_MATCH_MEAN_DIFF: f32 = 28.0;
const OUTLIER_MEDIAN_TOL_PX: f32 = 4.0;
const MIN_VALID_NODES: usize = 10;
const LAPLACIAN_ITERS: usize = 50;
const ANCHOR_WEIGHT: f32 = 0.65;

#[derive(Debug, Clone)]
pub struct NonRigidRefineResult {
    pub image: RgbImage,
    pub mae_before: f32,
    pub mae_after: f32,
    pub valid_nodes: usize,
    pub total_nodes: usize,
    pub max_local_disp_px: f32,
}

fn sampled_g_mae(base: &RgbImage, other: &RgbImage) -> f32 {
    let sample_count = (base.len() / 3).div_ceil(13).max(1) as f64;
    let sum: u64 = base
        .pixels()
        .zip(other.pixels())
        .step_by(13)
        .map(|(a, b)| a[1].abs_diff(b[1]) as u64)
        .sum();
    (sum as f64 / sample_count) as f32
}

#[inline]
fn gray_at(img: &GrayImage, x: i32, y: i32) -> u8 {
    img.as_raw()[(y as u32 * img.width() + x as u32) as usize]
}

fn patch_sad(top: &GrayImage, samples: &[(i32, i32, u8)], dx: i32, dy: i32, cutoff: u32) -> u32 {
    let mut sum = 0u32;
    for &(px, py, val) in samples {
        sum += val.abs_diff(gray_at(top, px + dx, py + dy)) as u32;
        if sum >= cutoff {
            return sum;
        }
    }
    sum
}

fn search_node_displacement(
    base: &GrayImage,
    top: &GrayImage,
    cx: i32,
    cy: i32,
    search_r: i32,
) -> Option<(f32, f32)> {
    let (w, h) = (base.width() as i32, base.height() as i32);
    let margin = PATCH_RADIUS + search_r;
    if cx < margin || cy < margin || cx + margin >= w || cy + margin >= h {
        return None;
    }

    let mut samples = Vec::with_capacity(169);
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    let mut dy = -PATCH_RADIUS;
    while dy <= PATCH_RADIUS {
        let mut dx = -PATCH_RADIUS;
        while dx <= PATCH_RADIUS {
            let px = cx + dx;
            let py = cy + dy;
            let v = gray_at(base, px, py);
            let vf = v as f32;
            sum += vf;
            sum_sq += vf * vf;
            samples.push((px, py, v));
            dx += PATCH_STEP;
        }
        dy += PATCH_STEP;
    }

    let n = samples.len() as f32;
    if n <= 0.0 {
        return None;
    }
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    if var.sqrt() < MIN_TEXTURE_STD {
        return None;
    }

    let zero_sad = patch_sad(top, &samples, 0, 0, u32::MAX);
    if zero_sad == 0 {
        return None;
    }

    // Coarse search (step 2)
    let mut best_sad = zero_sad;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut sy = -search_r;
    while sy <= search_r {
        let mut sx = -search_r;
        while sx <= search_r {
            let sad = patch_sad(top, &samples, sx, sy, best_sad);
            if sad < best_sad {
                best_sad = sad;
                best_dx = sx;
                best_dy = sy;
            }
            sx += 2;
        }
        sy += 2;
    }

    // Fine search (step 1) around coarse optimum
    let y_lo = (best_dy - 2).max(-search_r);
    let y_hi = (best_dy + 2).min(search_r);
    let x_lo = (best_dx - 2).max(-search_r);
    let x_hi = (best_dx + 2).min(search_r);
    for fy in y_lo..=y_hi {
        for fx in x_lo..=x_hi {
            let sad = patch_sad(top, &samples, fx, fy, best_sad);
            if sad < best_sad {
                best_sad = sad;
                best_dx = fx;
                best_dy = fy;
            }
        }
    }

    // Require clear improvement over zero displacement and low residual (filters text changes)
    if (best_sad as u64) * 100 >= (zero_sad as u64) * 90 {
        return None;
    }
    let best_mean_diff = best_sad as f32 / n;
    if best_mean_diff >= MAX_MATCH_MEAN_DIFF {
        return None;
    }

    // 1D parabolic sub-pixel refinement clamped within [-0.5, 0.5] and search_r
    let mut rx = best_dx as f32;
    if best_dx > -search_r && best_dx < search_r {
        let s_l = patch_sad(top, &samples, best_dx - 1, best_dy, u32::MAX) as f32;
        let s_c = best_sad as f32;
        let s_r = patch_sad(top, &samples, best_dx + 1, best_dy, u32::MAX) as f32;
        let denom = s_l - 2.0 * s_c + s_r;
        if denom > 1e-3 {
            let delta = (0.5 * (s_l - s_r) / denom).clamp(-0.5, 0.5);
            rx = (rx + delta).clamp(-(search_r as f32), search_r as f32);
        }
    }
    let mut ry = best_dy as f32;
    if best_dy > -search_r && best_dy < search_r {
        let s_u = patch_sad(top, &samples, best_dx, best_dy - 1, u32::MAX) as f32;
        let s_c = best_sad as f32;
        let s_d = patch_sad(top, &samples, best_dx, best_dy + 1, u32::MAX) as f32;
        let denom = s_u - 2.0 * s_c + s_d;
        if denom > 1e-3 {
            let delta = (0.5 * (s_u - s_d) / denom).clamp(-0.5, 0.5);
            ry = (ry + delta).clamp(-(search_r as f32), search_r as f32);
        }
    }

    Some((rx, ry))
}

fn median_f32(vals: &mut [f32]) -> f32 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn sample_bilinear_rgb(img: &RgbImage, x: f32, y: f32) -> [u8; 3] {
    let (w, h) = img.dimensions();
    let x0 = (x.floor() as u32).min(w - 1);
    let y0 = (y.floor() as u32).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Two-stage local non-rigid mesh refinement to correct residual page curl, gutter stretch,
/// and local layout drift that a global Homography cannot remove.
pub fn refine_local_mesh(
    base: &RgbImage,
    aligned_top: &RgbImage,
) -> Option<NonRigidRefineResult> {
    let (w, h) = base.dimensions();
    if aligned_top.dimensions() != (w, h) || w.min(h) < 320 {
        return None;
    }

    let base_gray = image::imageops::grayscale(base);
    let top_gray = image::imageops::grayscale(aligned_top);
    let search_r = ((w.min(h) / 100).clamp(6, 12)) as i32;
    let cell_w = (w - 1) as f32 / GRID_CELLS as f32;
    let cell_h = (h - 1) as f32 / GRID_CELLS as f32;

    // 1) Local residual search at interior control nodes (1..GRID_CELLS)
    let interior_coords: Vec<(usize, usize)> = (1..GRID_CELLS)
        .flat_map(|gy| (1..GRID_CELLS).map(move |gx| (gx, gy)))
        .collect();

    type GridNodeHit = (usize, usize, Option<(f32, f32)>);
    let raw_hits: Vec<GridNodeHit> = interior_coords
        .into_par_iter()
        .map(|(gx, gy)| {
            let cx = (gx as f32 * cell_w).round() as i32;
            let cy = (gy as f32 * cell_h).round() as i32;
            let disp = search_node_displacement(&base_gray, &top_gray, cx, cy, search_r);
            (gx, gy, disp)
        })
        .collect();

    let total_nodes = GRID_NODES * GRID_NODES;
    let mut observed: Vec<Option<(f32, f32)>> = vec![None; total_nodes];
    for (gx, gy, disp) in raw_hits {
        observed[gy * GRID_NODES + gx] = disp;
    }

    // 2) 3x3 neighborhood median consistency outlier filter
    let mut filtered = observed.clone();
    for gy in 1..GRID_CELLS {
        for gx in 1..GRID_CELLS {
            let idx = gy * GRID_NODES + gx;
            let Some((dx, dy)) = observed[idx] else {
                continue;
            };
            let mut nxs = Vec::with_capacity(8);
            let mut nys = Vec::with_capacity(8);
            for ny in (gy - 1)..=(gy + 1) {
                for nx in (gx - 1)..=(gx + 1) {
                    if nx == gx && ny == gy {
                        continue;
                    }
                    if let Some((ndx, ndy)) = observed[ny * GRID_NODES + nx] {
                        nxs.push(ndx);
                        nys.push(ndy);
                    }
                }
            }
            if nxs.len() >= 2 {
                let med_x = median_f32(&mut nxs);
                let med_y = median_f32(&mut nys);
                let dist = ((dx - med_x).powi(2) + (dy - med_y).powi(2)).sqrt();
                if dist > OUTLIER_MEDIAN_TOL_PX {
                    filtered[idx] = None;
                }
            }
        }
    }

    let valid_nodes = filtered.iter().filter(|v| v.is_some()).count();
    if valid_nodes < MIN_VALID_NODES {
        return None;
    }

    // 3) Laplacian smoothing / diffusion over the full 13x13 grid
    let mut field = vec![(0.0f32, 0.0f32); total_nodes];
    for (i, obs) in filtered.iter().enumerate() {
        if let Some(d) = obs {
            field[i] = *d;
        }
    }
    let mut next_field = field.clone();
    for _ in 0..LAPLACIAN_ITERS {
        for gy in 0..GRID_NODES {
            for gx in 0..GRID_NODES {
                let mut sum_x = 0.0f32;
                let mut sum_y = 0.0f32;
                let mut count = 0.0f32;
                if gx > 0 {
                    let v = field[gy * GRID_NODES + (gx - 1)];
                    sum_x += v.0;
                    sum_y += v.1;
                    count += 1.0;
                }
                if gx + 1 < GRID_NODES {
                    let v = field[gy * GRID_NODES + (gx + 1)];
                    sum_x += v.0;
                    sum_y += v.1;
                    count += 1.0;
                }
                if gy > 0 {
                    let v = field[(gy - 1) * GRID_NODES + gx];
                    sum_x += v.0;
                    sum_y += v.1;
                    count += 1.0;
                }
                if gy + 1 < GRID_NODES {
                    let v = field[(gy + 1) * GRID_NODES + gx];
                    sum_x += v.0;
                    sum_y += v.1;
                    count += 1.0;
                }
                let avg_x = sum_x / count;
                let avg_y = sum_y / count;
                let idx = gy * GRID_NODES + gx;
                if let Some((ox, oy)) = filtered[idx] {
                    next_field[idx] = (
                        ANCHOR_WEIGHT * ox + (1.0 - ANCHOR_WEIGHT) * avg_x,
                        ANCHOR_WEIGHT * oy + (1.0 - ANCHOR_WEIGHT) * avg_y,
                    );
                } else {
                    next_field[idx] = (avg_x, avg_y);
                }
            }
        }
        std::mem::swap(&mut field, &mut next_field);
    }

    // 4) Anti-folding geometric monotonicity & displacement bound check
    let mut max_local_disp_px = 0.0f32;
    for &(dx, dy) in &field {
        if !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        let mag = (dx * dx + dy * dy).sqrt();
        if mag > max_local_disp_px {
            max_local_disp_px = mag;
        }
    }
    if max_local_disp_px > search_r as f32 * 1.25 {
        return None;
    }

    let min_step_x = cell_w * 0.25;
    let min_step_y = cell_h * 0.25;
    for gy in 0..GRID_NODES {
        for gx in 0..GRID_CELLS {
            let x0 = gx as f32 * cell_w + field[gy * GRID_NODES + gx].0;
            let x1 = (gx + 1) as f32 * cell_w + field[gy * GRID_NODES + gx + 1].0;
            if x1 - x0 < min_step_x {
                return None;
            }
        }
    }
    for gy in 0..GRID_CELLS {
        for gx in 0..GRID_NODES {
            let y0 = gy as f32 * cell_h + field[gy * GRID_NODES + gx].1;
            let y1 = (gy + 1) as f32 * cell_h + field[(gy + 1) * GRID_NODES + gx].1;
            if y1 - y0 < min_step_y {
                return None;
            }
        }
    }

    // 5) Bilinear mesh resampling (out-of-bounds preserves base pixel)
    let row_len = (w * 3) as usize;
    let mut out_buf = vec![0u8; row_len * h as usize];
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;

    out_buf
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f32;
            let gy_f = yf / cell_h;
            let gy = (gy_f.floor() as usize).min(GRID_CELLS - 1);
            let ty = (gy_f - gy as f32).clamp(0.0, 1.0);
            let row0 = gy * GRID_NODES;
            let row1 = (gy + 1) * GRID_NODES;

            for x in 0..w {
                let xf = x as f32;
                let gx_f = xf / cell_w;
                let gx = (gx_f.floor() as usize).min(GRID_CELLS - 1);
                let tx = (gx_f - gx as f32).clamp(0.0, 1.0);

                let d00 = field[row0 + gx];
                let d10 = field[row0 + gx + 1];
                let d01 = field[row1 + gx];
                let d11 = field[row1 + gx + 1];

                let dx = (d00.0 * (1.0 - tx) + d10.0 * tx) * (1.0 - ty)
                    + (d01.0 * (1.0 - tx) + d11.0 * tx) * ty;
                let dy = (d00.1 * (1.0 - tx) + d10.1 * tx) * (1.0 - ty)
                    + (d01.1 * (1.0 - tx) + d11.1 * tx) * ty;

                let sx = xf + dx;
                let sy = yf + dy;
                let px = if sx < 0.0 || sy < 0.0 || sx > max_x || sy > max_y {
                    base.get_pixel(x, y as u32).0
                } else {
                    sample_bilinear_rgb(aligned_top, sx, sy)
                };
                let idx = (x * 3) as usize;
                row[idx] = px[0];
                row[idx + 1] = px[1];
                row[idx + 2] = px[2];
            }
        });

    let refined = RgbImage::from_raw(w, h, out_buf)?;

    // 6) Strict MAE gate
    let mae_before = sampled_g_mae(base, aligned_top);
    let mae_after = sampled_g_mae(base, &refined);
    if mae_after < mae_before * 0.97 && (mae_before - mae_after) >= 0.5 {
        Some(NonRigidRefineResult {
            image: refined,
            mae_before,
            mae_after,
            valid_nodes,
            total_nodes,
            max_local_disp_px,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use std::f32::consts::PI;

    fn make_textured_manga_page(w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([242, 242, 242]));
        for y in 0..h {
            for x in 0..w {
                let mut v = 242u8;
                // Panel borders and internal grids
                if x % 60 < 3 || y % 60 < 3 {
                    v = 25;
                } else if (x + y) % 29 < 2 {
                    v = 80;
                } else if (x as i32 - y as i32).rem_euclid(37) < 2 {
                    v = 120;
                }
                // Varied localized circles & blocks so patches have distinct textures
                let bx = (x / 60) as i32;
                let by = (y / 60) as i32;
                let lx = (x % 60) as i32 - 30;
                let ly = (y % 60) as i32 - 30;
                let r2 = lx * lx + ly * ly;
                let target_r = 10 + ((bx * 3 + by * 5) % 11);
                if (r2 - target_r * target_r).abs() < 32 {
                    v = v.min(40);
                }
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        img
    }

    #[test]
    fn test_nonrigid_mesh_corrects_local_page_curl_without_folding() {
        let (w, h) = (480u32, 480u32);
        let base = make_textured_manga_page(w, h);
        let mut curled = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32;
                let yf = y as f32;
                let dx = 6.0 * (PI * yf / h as f32).sin() * (PI * xf / w as f32).sin();
                let dy = 4.0 * (PI * xf / w as f32).sin();
                let sx = (xf - dx).clamp(0.0, (w - 1) as f32);
                let sy = (yf - dy).clamp(0.0, (h - 1) as f32);
                curled.put_pixel(x, y, Rgb(sample_bilinear_rgb(&base, sx, sy)));
            }
        }

        let res = refine_local_mesh(&base, &curled).expect("nonrigid mesh should refine page curl");
        assert!(
            res.valid_nodes >= 10,
            "expected valid_nodes >= 10, got {}",
            res.valid_nodes
        );
        assert!(
            res.max_local_disp_px > 1.5,
            "expected max_local_disp_px > 1.5, got {}",
            res.max_local_disp_px
        );
        assert!(
            res.mae_after < res.mae_before * 0.7,
            "expected mae_after ({:.2}) < 0.7 * mae_before ({:.2})",
            res.mae_after,
            res.mae_before
        );
    }

    #[test]
    fn test_nonrigid_mesh_skips_identical_images_without_distortion() {
        let base = make_textured_manga_page(480, 480);
        assert!(refine_local_mesh(&base, &base).is_none());
    }
}
