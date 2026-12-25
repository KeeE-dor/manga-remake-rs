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

#[cfg(test)]
pub(crate) fn register(base: &RgbImage, top: &RgbImage) -> Option<RgbImage> {
    register_with_metrics(base, top).map(|r| r.image)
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

// Ink present on only one page is a potential changed glyph. Require both
// removals and additions locally, tolerating antialiasing and small edge shifts.
pub(crate) fn changed_ink(base: &RgbImage, top: &RgbImage) -> Option<GrayImage> {
    let (w, h) = base.dimensions();
    if w.min(h) < 400 || top.dimensions() != (w, h) {
        return None;
    }
    let a = image::imageops::grayscale(base);
    let b = image::imageops::grayscale(top);
    let tile = (w.min(h) / 90).clamp(9, 32);
    let (cols, rows) = (w.div_ceil(tile), h.div_ceil(tile));
    let index = |x: u32, y: u32| (y * cols + x) as usize;
    let mut counts = vec![[0u32; 2]; (cols * rows) as usize];
    let r = (tile / 7).clamp(2, 4);
    let mut seeds = GrayImage::new(w, h);
    let mut errors = 0u64;
    for y in r..h - r {
        for x in r..w - r {
            let p = a[(x, y)][0];
            let q = b[(x, y)][0];
            errors += p.abs_diff(q) as u64;
            if p.min(q) > 108 || p.abs_diff(q) < 105 {
                continue;
            }
            let light = if p < q { &b } else { &a };
            if (y - r..=y + r).all(|v| (x - r..=x + r).all(|u| light[(u, v)][0] > 145)) {
                counts[index(x / tile, y / tile)][(p > q) as usize] += 1;
                seeds[(x, y)][0] = 255;
            }
        }
    }
    // Unrelated pages and poor registrations must not generate broad overlays.
    if errors > 32 * w as u64 * h as u64 {
        return None;
    }
    let mut active = vec![false; counts.len()];
    let min = (tile * tile / 18).max(6);
    for y in 1..rows - 1 {
        for x in 1..cols - 1 {
            let mut sum = [0, 0];
            for v in y - 1..=y + 1 {
                for u in x - 1..=x + 1 {
                    let c = counts[index(u, v)];
                    sum[0] += c[0];
                    sum[1] += c[1];
                }
            }
            if sum[0].min(sum[1]) >= min && sum[0] + sum[1] >= min * 5 {
                for v in y - 1..=y + 1 {
                    for u in x - 1..=x + 1 {
                        active[index(u, v)] = true;
                    }
                }
            }
        }
    }
    // A centered translation may sit several character widths away from
    // the old column. Match dense opposite-polarity tiles along either axis.
    // Mark the endpoints only: the intervening artwork is not a text mask.
    let dense = (tile * tile / 8).max(10);
    for y in 0..rows {
        for x in 0..cols {
            let i = index(x, y);
            if counts[i][0] < dense {
                continue;
            }
            for v in y.saturating_sub(5)..=(y + 5).min(rows - 1) {
                for u in x.saturating_sub(5)..=(x + 5).min(cols - 1) {
                    if v.abs_diff(y).min(u.abs_diff(x)) > 1 {
                        continue;
                    }
                    let j = index(u, v);
                    if counts[j][1] >= dense {
                        active[i] = true;
                        active[j] = true;
                    }
                }
            }
        }
    }
    // Translations often span a different number of lines. Follow nearby
    // one-sided changes out to the ends of the original and translated runs.
    for _ in 0..6 {
        let previous = active.clone();
        for y in 1..rows - 1 {
            for x in 1..cols - 1 {
                let i = index(x, y);
                let c = counts[i];
                if !active[i]
                    && c[0] + c[1] >= min / 2
                    && (y - 1..=y + 1).any(|v| (x - 1..=x + 1).any(|u| previous[index(u, v)]))
                {
                    active[i] = true;
                }
            }
        }
    }
    // One non-recursive pass for detached ruby, punctuation and short
    // strokes. Do not grow through a sequence of sparse background dots.
    let runs = active.clone();
    for y in 0..rows {
        for x in 0..cols {
            let i = index(x, y);
            let c = counts[i];
            if active[i] || c[0] + c[1] < 2 {
                continue;
            }
            active[i] = (y.saturating_sub(2)..=(y + 2).min(rows - 1)).any(|v| {
                (x.saturating_sub(2)..=(x + 2).min(cols - 1)).any(|u| {
                    let j = index(u, v);
                    runs[j] && counts[j][0] + counts[j][1] >= min
                })
            });
        }
    }
    if active.iter().filter(|&&v| v).count() * 3 > active.len() {
        active = runs;
    }
    if active.iter().filter(|&&v| v).count() * 3 > active.len() {
        return None;
    }
    let mut out = GrayImage::new(w, h);
    // Use a compact circular (Euclidean) dilation radius instead of an oversized square tile pad
    // to minimize spillover onto adjacent bubble borders and screentones.
    let pad = (tile / 2 + 1).clamp(4, 12);
    let r2 = (pad * pad) as i32;
    let spans: Vec<u32> = (0..=pad)
        .map(|dy| ((r2 - (dy * dy) as i32).max(0) as f32).sqrt().floor() as u32)
        .collect();
    for (x, y, p) in seeds.enumerate_pixels() {
        if p[0] == 0 || !active[index(x / tile, y / tile)] {
            continue;
        }
        let v_start = y.saturating_sub(pad);
        let v_end = (y + pad).min(h - 1);
        for v in v_start..=v_end {
            let dx = spans[v.abs_diff(y) as usize];
            let start = (v * w + x.saturating_sub(dx)) as usize;
            let end = (v * w + (x + dx + 1).min(w)) as usize;
            out.as_mut()[start..end].fill(255);
        }
    }
    Some(out)
}

/// Computes fine-grained per-pixel change support (`0..=255`) between aligned `base` and `top`.
/// Uses a ±1px (3x3) minimum-difference tolerance to suppress sub-pixel shift artifacts while
/// preserving dark stroke changes and strong color changes without coarse tile dilation.
pub(crate) fn text_change_support(base: &RgbImage, top: &RgbImage) -> GrayImage {
    let (w, h) = base.dimensions();
    if w == 0 || h == 0 || top.dimensions() != (w, h) {
        return GrayImage::new(w, h);
    }

    let max_chan_diff = |a: &image::Rgb<u8>, b: &image::Rgb<u8>| -> u8 {
        a[0].abs_diff(b[0])
            .max(a[1].abs_diff(b[1]))
            .max(a[2].abs_diff(b[2]))
    };
    let luma = |p: &image::Rgb<u8>| -> f32 {
        0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
    };

    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let bp = base.get_pixel(x, y);
            let tp = top.get_pixel(x, y);

            let mut min_diff_top = u8::MAX;
            let mut min_diff_base = u8::MAX;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let b_nb = base.get_pixel(nx, ny);
                    let t_nb = top.get_pixel(nx, ny);
                    min_diff_top = min_diff_top.min(max_chan_diff(tp, b_nb));
                    min_diff_base = min_diff_base.min(max_chan_diff(bp, t_nb));
                }
            }

            let robust_diff = f32::from(min_diff_top.max(min_diff_base));
            if robust_diff < 12.0 {
                continue;
            }

            let base_l = luma(bp);
            let top_l = luma(tp);
            let involves_dark = base_l.min(top_l) < 120.0;
            let chroma_diff = (f32::from(bp[0].abs_diff(tp[0]))
                + f32::from(bp[1].abs_diff(tp[1]))
                + f32::from(bp[2].abs_diff(tp[2])))
                / 3.0;

            let weight = if involves_dark {
                1.45
            } else if chroma_diff > 20.0 {
                1.25
            } else {
                0.9
            };
            let score = ((robust_diff - 12.0) * weight).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, image::Luma([score]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    #[test]
    fn translated_ink_covers_both_scripts_but_not_unchanged_edges() {
        let mut a = RgbImage::from_pixel(600, 600, Rgb([255; 3]));
        for y in 50..550 {
            for x in 30..35 {
                a[(x, y)] = Rgb([0; 3]);
            }
        }
        let mut b = a.clone();
        for y in 200..270 {
            for x in 200..205 {
                a[(x, y)] = Rgb([0; 3]);
                b[(x + 11, y)] = Rgb([0; 3]);
            }
        }
        let mask = changed_ink(&a, &b).unwrap();
        assert_eq!(mask[(202, 230)][0], 255);
        assert_eq!(mask[(213, 230)][0], 255);
        assert_eq!(mask[(32, 230)][0], 0);
        assert!(changed_ink(&a, &a).unwrap().iter().all(|&x| x == 0));
    }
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
        let fixed = register(&a, &b).unwrap();
        let mismatch = a
            .pixels()
            .zip(fixed.pixels())
            .filter(|(p, q)| p[0].abs_diff(q[0]) > 100)
            .count();
        assert!(mismatch < 640 * 800 / 20);
        assert!(register(&a, &a).is_none());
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
    #[test]
    fn separate_columns_and_detached_ruby_without_pasting_art() {
        let mut a = RgbImage::from_pixel(900, 1000, Rgb([255; 3]));
        let mut b = a.clone();
        for y in 120..210 {
            for x in 200..207 {
                if y % 12 < 8 {
                    a[(x, y)] = Rgb([0; 3]);
                    b[(x + 40, y)] = Rgb([0; 3]);
                }
            }
            a[(220, y)] = Rgb([0; 3]);
            b[(220, y)] = Rgb([0; 3]);
        }
        for x in 181..184 {
            a[(x, 155)] = Rgb([0; 3]);
        }
        a[(750, 750)] = Rgb([0; 3]);
        let m = changed_ink(&a, &b).unwrap();
        for pt in [(204, 121), (245, 121), (182, 155)] {
            assert_eq!(m[pt][0], 255);
        }
        for pt in [(220, 151), (750, 750)] {
            assert_eq!(m[pt][0], 0);
        }
        assert!(changed_ink(&a, &a).unwrap().iter().all(|&v| v == 0));
    }
}
