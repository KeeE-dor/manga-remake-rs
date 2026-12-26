use crate::align::{apply_homography, ransac_homography, warp_perspective};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;

// Match textured patches at quarter resolution, then refine their offsets at full resolution.
pub(crate) struct PatchRegistrationResult {
    pub image: RgbImage,
    pub mae_before: f32,
    #[cfg(test)]
    pub mae_after: f32,
    pub inliers: usize,
    pub total_patches: usize,
    pub max_delta_px: f32,
}

pub(crate) fn register_with_metrics(
    base: &RgbImage,
    top: &RgbImage,
) -> Option<PatchRegistrationResult> {
    let (w, h) = base.dimensions();
    if w.min(h) < 400 || top.dimensions() != (w, h) {
        return None;
    }
    let a = image::imageops::grayscale(base);
    let b = image::imageops::grayscale(top);
    let small = |im: &GrayImage| image::imageops::thumbnail(im, w / 4, h / 4);
    let (sa, sb) = (small(&a), small(&b));
    let radius = (w.min(h) / 42).clamp(5, 56) as i32;
    let patches: Vec<_> = (0..144)
        .into_par_iter()
        .filter_map(|i| {
            let center = |size: u32, j: i32| {
                let margin = radius + 9;
                margin + (size as i32 - 2 * margin) * j / 11
            };
            let x = center(sa.width(), i % 12);
            let y = center(sa.height(), i / 12);
            let search = |l: &GrayImage,
                          r: &GrayImage,
                          x: i32,
                          y: i32,
                          dx: i32,
                          dy: i32,
                          range: i32,
                          step: i32| {
                let pixel = |im: &GrayImage, x: i32, y: i32| {
                    im.as_raw()[(y as u32 * im.width() + x as u32) as usize]
                };
                let mut samples = Vec::new();
                for j in -7..=7 {
                    for k in -7..=7 {
                        let (u, v) = (x + k * step, y + j * step);
                        samples.push((u, v, pixel(l, u, v)));
                    }
                }
                let dark = samples.iter().filter(|s| s.2 < 110).count();
                if !(14..=200).contains(&dark) {
                    return None;
                }
                let mut best = (u32::MAX, 0, 0);
                for v in dy - range..=dy + range {
                    for u in dx - range..=dx + range {
                        let mut cost = 0;
                        for &(px, py, val) in &samples {
                            cost += val.abs_diff(pixel(r, px + u, py + v)) as u32;
                            if cost >= best.0 {
                                break;
                            }
                        }
                        if cost < best.0 {
                            best = (cost, u, v)
                        }
                    }
                }
                (best.0 < 225 * 35).then_some((best.1, best.2))
            };
            let (dx, dy) = search(&sa, &sb, x, y, 0, 0, radius, 1)?;
            let (x, y) = (x * 4, y * 4);
            let (dx, dy) = search(&a, &b, x, y, dx * 4, dy * 4, 4, 3)?;
            Some(([(x + dx) as f64, (y + dy) as f64], [x as f64, y as f64]))
        })
        .collect();
    if patches.len() < 12 {
        return None;
    }
    let (s, d): (Vec<_>, Vec<_>) = patches.into_iter().unzip();
    let (m, inliers) = ransac_homography(&s, &d, 256, 2.5)?;
    let total_patches = s.len();
    let inlier_count = inliers.len();
    if inlier_count < 12 || inlier_count * 2 < total_patches {
        return None;
    }
    let mut quadrants = 0u8;
    for i in inliers {
        quadrants |=
            1 << ((d[i][0] > w as f64 / 2.) as usize + 2 * (d[i][1] > h as f64 / 2.) as usize);
    }
    if quadrants.count_ones() < 3 {
        return None;
    }
    let mut max_delta = 0.0f64;
    for x in [0., w as f64] {
        for y in [0., h as f64] {
            let [u, v] = apply_homography(&m, [x, y])?;
            max_delta = max_delta.max((x - u).abs()).max((y - v).abs());
        }
    }
    if max_delta < 0.6 || max_delta > radius as f64 * 5. {
        return None;
    }
    let mut corrected = warp_perspective(top, &m, w, h)?;
    // Keep original pixels outside the translated scan instead of importing white margins.
    let inverse = m.try_inverse()?;
    let border = max_delta.ceil() as u32 + 2;
    for y in 0..h {
        for x in 0..w {
            if x.min(w - 1 - x).min(y.min(h - 1 - y)) >= border {
                continue;
            }
            let [u, v] = apply_homography(&inverse, [x as f64, y as f64])?;
            if u < 0. || v < 0. || u > (w - 1) as f64 || v > (h - 1) as f64 {
                corrected[(x, y)] = base[(x, y)];
            }
        }
    }
    let error = |image: &RgbImage| {
        base.pixels()
            .zip(image.pixels())
            .step_by(13)
            .map(|(p, q)| p[1].abs_diff(q[1]) as u64)
            .sum::<u64>()
    };
    let sample_count = (base.len() / 3).div_ceil(13).max(1) as f64;
    let err_before = error(top);
    let err_after = error(&corrected);
    if err_after * 100 >= err_before * 97 {
        return None;
    }
    Some(PatchRegistrationResult {
        image: corrected,
        mae_before: (err_before as f64 / sample_count) as f32,
        #[cfg(test)]
        mae_after: (err_after as f64 / sample_count) as f32,
        inliers: inlier_count,
        total_patches,
        max_delta_px: max_delta as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    #[test]
    fn restores_shifted_linework() {
        let a = RgbImage::from_fn(640, 800, |x, y| {
            Rgb(
                [if ((x / 7) * 179 + (y / 8) * 73 + (x / 7) * (y / 8)) % 13 < 5 {
                    0
                } else {
                    255
                }; 3],
            )
        });
        let b = RgbImage::from_fn(640, 800, |x, y| a[((x + 18) % 640, (y + 3) % 800)]);
        let fixed = register_with_metrics(&a, &b).unwrap().image;
        let mismatch = a
            .pixels()
            .zip(fixed.pixels())
            .filter(|(p, q)| p[0].abs_diff(q[0]) > 100)
            .count();
        assert!(mismatch < 640 * 800 / 20);
        assert!(register_with_metrics(&a, &a).is_none());
    }
    #[test]
    fn register_with_metrics_reports_improvement_and_inliers() {
        let a = RgbImage::from_fn(640, 800, |x, y| {
            Rgb(
                [if ((x / 7) * 179 + (y / 8) * 73 + (x / 7) * (y / 8)) % 13 < 5 {
                    0
                } else {
                    255
                }; 3],
            )
        });
        let b = RgbImage::from_fn(640, 800, |x, y| a[((x + 18) % 640, (y + 3) % 800)]);
        let res = register_with_metrics(&a, &b).expect("patch registration should succeed");
        assert!(res.mae_after < res.mae_before);
        assert!(res.inliers >= 12);
        assert!(res.max_delta_px > 0.0);
    }
}
