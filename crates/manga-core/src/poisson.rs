use image::{GrayImage, Rgb, RgbImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
struct RoiBox {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

fn collect_roi_boxes(mask: &GrayImage, w: u32, h: u32, pad: u32) -> Vec<RoiBox> {
    let labels = connected_components(mask, Connectivity::Eight, image::Luma([0u8]));
    let mut max_label = 0u32;
    for &lbl in labels.iter() {
        if lbl > max_label {
            max_label = lbl;
        }
    }
    if max_label == 0 {
        return Vec::new();
    }

    let mut boxes: Vec<Option<RoiBox>> = vec![None; (max_label + 1) as usize];
    for y in 0..h.min(mask.height()) {
        for x in 0..w.min(mask.width()) {
            let lbl = labels.get_pixel(x, y)[0];
            if lbl == 0 {
                continue;
            }
            let x0 = x.saturating_sub(pad);
            let y0 = y.saturating_sub(pad);
            let x1 = (x + pad).min(w.saturating_sub(1));
            let y1 = (y + pad).min(h.saturating_sub(1));
            match &mut boxes[lbl as usize] {
                Some(b) => {
                    b.x0 = b.x0.min(x0);
                    b.y0 = b.y0.min(y0);
                    b.x1 = b.x1.max(x1);
                    b.y1 = b.y1.max(y1);
                }
                None => {
                    boxes[lbl as usize] = Some(RoiBox { x0, y0, x1, y1 });
                }
            }
        }
    }

    boxes.into_iter().flatten().collect()
}

fn solve_roi_poisson(
    bottom: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    roi: RoiBox,
    iterations: usize,
    omega: f32,
) -> Vec<(u32, u32, Rgb<u8>)> {
    let rw = (roi.x1 - roi.x0 + 1) as usize;
    let rh = (roi.y1 - roi.y0 + 1) as usize;
    let n = rw * rh;
    if n == 0 {
        return Vec::new();
    }

    let mut in_mask = vec![false; n];
    let mut div_r = vec![0.0f32; n];
    let mut div_g = vec![0.0f32; n];
    let mut div_b = vec![0.0f32; n];
    let mut u_r = vec![0.0f32; n];
    let mut u_g = vec![0.0f32; n];
    let mut u_b = vec![0.0f32; n];

    let sample_top = |gx: i32, gy: i32, ch: usize| -> f32 {
        let cx = gx.clamp(0, top.width() as i32 - 1) as u32;
        let cy = gy.clamp(0, top.height() as i32 - 1) as u32;
        f32::from(top.get_pixel(cx, cy)[ch])
    };
    let sample_bot = |gx: i32, gy: i32, ch: usize| -> f32 {
        let cx = gx.clamp(0, bottom.width() as i32 - 1) as u32;
        let cy = gy.clamp(0, bottom.height() as i32 - 1) as u32;
        f32::from(bottom.get_pixel(cx, cy)[ch])
    };

    for ly in 0..rh {
        let gy = roi.y0 + ly as u32;
        for lx in 0..rw {
            let gx = roi.x0 + lx as u32;
            let idx = ly * rw + lx;
            let b_px = bottom.get_pixel(gx, gy);
            u_r[idx] = f32::from(b_px[0]);
            u_g[idx] = f32::from(b_px[1]);
            u_b[idx] = f32::from(b_px[2]);

            let m = mask.get_pixel(gx, gy)[0] > 127;
            in_mask[idx] = m;
            if m {
                let gxi = gx as i32;
                let gyi = gy as i32;
                div_r[idx] = 4.0 * sample_top(gxi, gyi, 0)
                    - sample_top(gxi - 1, gyi, 0)
                    - sample_top(gxi + 1, gyi, 0)
                    - sample_top(gxi, gyi - 1, 0)
                    - sample_top(gxi, gyi + 1, 0);
                div_g[idx] = 4.0 * sample_top(gxi, gyi, 1)
                    - sample_top(gxi - 1, gyi, 1)
                    - sample_top(gxi + 1, gyi, 1)
                    - sample_top(gxi, gyi - 1, 1)
                    - sample_top(gxi, gyi + 1, 1);
                div_b[idx] = 4.0 * sample_top(gxi, gyi, 2)
                    - sample_top(gxi - 1, gyi, 2)
                    - sample_top(gxi + 1, gyi, 2)
                    - sample_top(gxi, gyi - 1, 2)
                    - sample_top(gxi, gyi + 1, 2);
            }
        }
    }

    let iters = iterations.max(1);
    for _ in 0..iters {
        for parity in 0..2usize {
            for ly in 0..rh {
                let gy = roi.y0 + ly as u32;
                for lx in 0..rw {
                    if (lx + ly) % 2 != parity {
                        continue;
                    }
                    let idx = ly * rw + lx;
                    if !in_mask[idx] {
                        continue;
                    }
                    let gx = roi.x0 + lx as u32;

                    let neighbor_val = |nlx: isize, nly: isize, ngx: i32, ngy: i32, ch: usize, arr: &[f32]| -> f32 {
                        if nlx >= 0 && nlx < rw as isize && nly >= 0 && nly < rh as isize {
                            arr[nly as usize * rw + nlx as usize]
                        } else {
                            sample_bot(ngx, ngy, ch)
                        }
                    };

                    let lx_i = lx as isize;
                    let ly_i = ly as isize;
                    let gx_i = gx as i32;
                    let gy_i = gy as i32;

                    let sum_r = neighbor_val(lx_i - 1, ly_i, gx_i - 1, gy_i, 0, &u_r)
                        + neighbor_val(lx_i + 1, ly_i, gx_i + 1, gy_i, 0, &u_r)
                        + neighbor_val(lx_i, ly_i - 1, gx_i, gy_i - 1, 0, &u_r)
                        + neighbor_val(lx_i, ly_i + 1, gx_i, gy_i + 1, 0, &u_r);
                    let target_r = ((sum_r + div_r[idx]) * 0.25).clamp(0.0, 255.0);
                    u_r[idx] = (u_r[idx] + omega * (target_r - u_r[idx])).clamp(0.0, 255.0);

                    let sum_g = neighbor_val(lx_i - 1, ly_i, gx_i - 1, gy_i, 1, &u_g)
                        + neighbor_val(lx_i + 1, ly_i, gx_i + 1, gy_i, 1, &u_g)
                        + neighbor_val(lx_i, ly_i - 1, gx_i, gy_i - 1, 1, &u_g)
                        + neighbor_val(lx_i, ly_i + 1, gx_i, gy_i + 1, 1, &u_g);
                    let target_g = ((sum_g + div_g[idx]) * 0.25).clamp(0.0, 255.0);
                    u_g[idx] = (u_g[idx] + omega * (target_g - u_g[idx])).clamp(0.0, 255.0);

                    let sum_b = neighbor_val(lx_i - 1, ly_i, gx_i - 1, gy_i, 2, &u_b)
                        + neighbor_val(lx_i + 1, ly_i, gx_i + 1, gy_i, 2, &u_b)
                        + neighbor_val(lx_i, ly_i - 1, gx_i, gy_i - 1, 2, &u_b)
                        + neighbor_val(lx_i, ly_i + 1, gx_i, gy_i + 1, 2, &u_b);
                    let target_b = ((sum_b + div_b[idx]) * 0.25).clamp(0.0, 255.0);
                    u_b[idx] = (u_b[idx] + omega * (target_b - u_b[idx])).clamp(0.0, 255.0);
                }
            }
        }
    }

    let mut updates = Vec::new();
    for ly in 0..rh {
        for lx in 0..rw {
            let idx = ly * rw + lx;
            if in_mask[idx] {
                let r = u_r[idx].round().clamp(0.0, 255.0) as u8;
                let g = u_g[idx].round().clamp(0.0, 255.0) as u8;
                let b = u_b[idx].round().clamp(0.0, 255.0) as u8;
                updates.push((roi.x0 + lx as u32, roi.y0 + ly as u32, Rgb([r, g, b])));
            }
        }
    }
    updates
}

/// Pure Rust ROI-based Poisson seamless cloning using Red-Black Gauss-Seidel SOR.
pub fn poisson_blend(
    bottom: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    iterations: usize,
) -> RgbImage {
    let (w, h) = bottom.dimensions();
    if w == 0 || h == 0 || top.dimensions() != (w, h) || mask.dimensions() != (w, h) {
        return bottom.clone();
    }

    let rois = collect_roi_boxes(mask, w, h, 4);
    if rois.is_empty() {
        return bottom.clone();
    }

    let omega = 1.8f32;
    let iters = if iterations == 0 { 120 } else { iterations };

    let roi_updates: Vec<Vec<(u32, u32, Rgb<u8>)>> = rois
        .par_iter()
        .map(|&roi| solve_roi_poisson(bottom, top, mask, roi, iters, omega))
        .collect();

    let mut out = bottom.clone();
    for updates in roi_updates {
        for (x, y, px) in updates {
            out.put_pixel(x, y, px);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_poisson_blend_64x64_continuity_and_bounds() {
        let (w, h) = (64, 64);
        let bottom = RgbImage::from_pixel(w, h, Rgb([120, 130, 140]));
        let mut top = RgbImage::from_pixel(w, h, Rgb([230, 230, 230]));
        let mut mask = GrayImage::new(w, h);

        for y in 16..48 {
            for x in 16..48 {
                mask.put_pixel(x, y, image::Luma([255]));
                if (24..40).contains(&x) && (24..40).contains(&y) {
                    top.put_pixel(x, y, Rgb([30, 30, 30]));
                }
            }
        }

        let blended = poisson_blend(&bottom, &top, &mask, 120);
        assert_eq!(blended.dimensions(), (w, h));
        let center_px = blended.get_pixel(32, 32);
        assert!(
            center_px[0] < 120 && center_px[1] < 130 && center_px[2] < 140,
            "expected dark blended center, got {:?}",
            center_px
        );

        let border_px = blended.get_pixel(16, 32);
        let diff = (f32::from(border_px[0]) - 120.0).abs();
        assert!(diff < 45.0, "border discontinuity too large: diff={diff}");
    }
}
