use image::{GrayImage, Luma, Rgb, RgbImage};

#[inline]
fn luma_f32(p: &Rgb<u8>) -> f32 {
    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
}

fn min_filter_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut m = src[row + x];
            if x > 0 {
                m = m.min(src[row + x - 1]);
            }
            if x + 1 < w {
                m = m.min(src[row + x + 1]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut m = tmp[row + x];
            if y > 0 {
                m = m.min(tmp[(y - 1) * w + x]);
            }
            if y + 1 < h {
                m = m.min(tmp[(y + 1) * w + x]);
            }
            out[row + x] = m;
        }
    }
    out
}

/// Computes Chebyshev distance (clamped to `0..=255`) from every foreground pixel (`mask > 0`)
/// to the nearest background pixel (`mask == 0`).
fn distance_to_background(mask: &GrayImage) -> Vec<u8> {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let raw = mask.as_raw();
    let mut dist = vec![255u8; w * h];
    for i in 0..w * h {
        if raw[i] == 0 {
            dist[i] = 0;
        }
    }

    // Forward pass (top-left to bottom-right)
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let mut d = dist[idx];
            if d == 0 {
                continue;
            }
            if x > 0 {
                d = d.min(dist[idx - 1].saturating_add(1));
            }
            if y > 0 {
                let prev_row = (y - 1) * w;
                d = d.min(dist[prev_row + x].saturating_add(1));
                if x > 0 {
                    d = d.min(dist[prev_row + x - 1].saturating_add(1));
                }
                if x + 1 < w {
                    d = d.min(dist[prev_row + x + 1].saturating_add(1));
                }
            }
            dist[idx] = d;
        }
    }

    // Backward pass (bottom-right to top-left)
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let idx = row + x;
            let mut d = dist[idx];
            if d == 0 {
                continue;
            }
            if x + 1 < w {
                d = d.min(dist[idx + 1].saturating_add(1));
            }
            if y + 1 < h {
                let next_row = (y + 1) * w;
                d = d.min(dist[next_row + x].saturating_add(1));
                if x > 0 {
                    d = d.min(dist[next_row + x - 1].saturating_add(1));
                }
                if x + 1 < w {
                    d = d.min(dist[next_row + x + 1].saturating_add(1));
                }
            }
            dist[idx] = d;
        }
    }

    dist
}

/// Protects shared stable dark lineart and speech-bubble black borders from being overwritten by
/// lower-resolution translated pixels, while keeping replaced text regions fully covered.
///
/// - Pixels near the mask boundary (1..=5px from background) that match shared stable dark lineart
///   are strongly attenuated (`alpha *= 1.0 - 0.95 * lineart_conf`) to preserve crisp raw bubble
///   outlines.
/// - Interior pixels matching shared stable dark lineart with low `change_support` are smoothly
///   attenuated (`alpha *= 1.0 - 0.85 * lineart_conf`) to preserve hair/background linework.
/// - Replaced text cores (erased original dark ink or newly added translated dark ink) are never
///   attenuated.
pub fn preserve_shared_lineart_and_borders(
    base: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    change_support: Option<&GrayImage>,
) -> GrayImage {
    let (w_u32, h_u32) = mask.dimensions();
    if w_u32 == 0
        || h_u32 == 0
        || base.dimensions() != (w_u32, h_u32)
        || top.dimensions() != (w_u32, h_u32)
    {
        return mask.clone();
    }
    if mask.as_raw().iter().all(|&v| v == 0) {
        return mask.clone();
    }

    let valid_cs = change_support.filter(|cs| cs.dimensions() == (w_u32, h_u32));
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let total = w * h;

    let mut l_base = vec![0.0f32; total];
    let mut l_top = vec![0.0f32; total];
    for y in 0..h_u32 {
        let row = y as usize * w;
        for x in 0..w_u32 {
            let idx = row + x as usize;
            l_base[idx] = luma_f32(base.get_pixel(x, y));
            l_top[idx] = luma_f32(top.get_pixel(x, y));
        }
    }

    let min_base_3x3 = min_filter_3x3(&l_base, w, h);
    let min_top_3x3 = min_filter_3x3(&l_top, w, h);
    let dist_to_bg = distance_to_background(mask);

    let mask_raw = mask.as_raw();
    let cs_raw = valid_cs.map(|cs| cs.as_raw().as_slice());

    let mut out_raw = vec![0u8; total];
    for idx in 0..total {
        let orig_alpha = mask_raw[idx];
        if orig_alpha == 0 {
            continue;
        }

        let lb = l_base[idx];
        let lt = l_top[idx];
        let mt = min_top_3x3[idx];
        let mb = min_base_3x3[idx];
        let cs_val = cs_raw.map(|raw| raw[idx]);

        let cs_ok = cs_val.is_none_or(|v| v <= 55);
        let luma_diff = (lb - lt).abs();
        let no_drastic_contrast = luma_diff <= 115.0 && lt <= 185.0;

        let lineart_conf = if lb <= 115.0 && mt <= 135.0 && cs_ok && no_drastic_contrast {
            let dark_score = ((115.0 - lb) / 85.0).clamp(0.0, 1.0);
            let top_dark_score = ((135.0 - mt) / 95.0).clamp(0.0, 1.0);
            let direct_consistency = (1.0 - (luma_diff - 15.0).max(0.0) / 100.0).clamp(0.0, 1.0);
            let nb_consistency =
                (1.0 - ((mb - mt).abs() - 15.0).max(0.0) / 90.0).clamp(0.0, 1.0);
            let consistency = direct_consistency.max(0.75 * nb_consistency);
            let support_factor = match cs_val {
                Some(v) => (1.0 - (f32::from(v) - 10.0).max(0.0) / 50.0).clamp(0.0, 1.0),
                None => 1.0,
            };
            (dark_score * top_dark_score * consistency * support_factor).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if lineart_conf <= 0.0 {
            out_raw[idx] = orig_alpha;
            continue;
        }

        let d = dist_to_bg[idx];
        let in_border_ring = (1..=5).contains(&d);
        let factor = if in_border_ring {
            1.0 - 0.95 * lineart_conf
        } else if cs_val.is_none_or(|v| v <= 40) {
            1.0 - 0.85 * lineart_conf
        } else {
            1.0 - 0.55 * lineart_conf
        };
        let adjusted = (f32::from(orig_alpha) * factor).round().clamp(0.0, 255.0) as u8;
        out_raw[idx] = adjusted;
    }

    // Anti-speckle smoothing: clear isolated 1px speckles produced by lineart subtraction while
    // leaving untouched 1px masks intact and keeping smooth 0..=255 transitions.
    let mut cleaned = out_raw.clone();
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            if out_raw[idx] == 0 {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut has_out_neighbor = false;
            let mut had_orig_neighbor = false;
            for ny in y0..=y1 {
                let nrow = ny * w;
                for nx in x0..=x1 {
                    if nx == x && ny == y {
                        continue;
                    }
                    let nidx = nrow + nx;
                    if out_raw[nidx] > 0 {
                        has_out_neighbor = true;
                    }
                    if mask_raw[nidx] > 0 {
                        had_orig_neighbor = true;
                    }
                }
            }
            if !has_out_neighbor && (had_orig_neighbor || out_raw[idx] < mask_raw[idx]) {
                cleaned[idx] = 0;
            }
        }
    }

    GrayImage::from_raw(w_u32, h_u32, cleaned)
        .unwrap_or_else(|| GrayImage::from_pixel(w_u32, h_u32, Luma([0])))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_alpha_in_rect(mask: &GrayImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
        let mut sum = 0u64;
        let mut count = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += u64::from(mask.get_pixel(x, y)[0]);
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum as f32 / count as f32
        }
    }

    #[test]
    fn test_preserve_bubble_border_protects_black_outline_and_keeps_replaced_text() {
        let (w, h) = (120, 120);
        let mut base = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
        let mut top = base.clone();
        let mut mask = GrayImage::new(w, h);

        // 3px black speech-bubble border covering [20..100, 20..100]
        for y in 20..100 {
            for x in 20..100 {
                let on_border = !(23..97).contains(&x) || !(23..97).contains(&y);
                if on_border {
                    base.put_pixel(x, y, Rgb([12, 12, 12]));
                    top.put_pixel(x, y, Rgb([16, 16, 16]));
                }
                // Initial mask covers the entire bubble including its 3px black outline
                mask.put_pixel(x, y, Luma([255]));
            }
        }

        // Old dark text in base erased to white in top: [34..54, 38..58]
        for y in 38..58 {
            for x in 34..54 {
                base.put_pixel(x, y, Rgb([15, 15, 15]));
                top.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }

        // New translated dark text in top on white base: [64..84, 38..58]
        for y in 38..58 {
            for x in 64..84 {
                base.put_pixel(x, y, Rgb([250, 250, 250]));
                top.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }

        // Shared stable interior dark lineart (e.g. hair/background stroke): [40..80, 74..78]
        for y in 74..78 {
            for x in 40..80 {
                base.put_pixel(x, y, Rgb([14, 14, 14]));
                top.put_pixel(x, y, Rgb([18, 18, 18]));
            }
        }

        let change_support = crate::registration::text_change_support(&base, &top);
        let refined =
            preserve_shared_lineart_and_borders(&base, &top, &mask, Some(&change_support));

        // Check top border strip [23..97, 20..23]
        let border_mean = mean_alpha_in_rect(&refined, 23, 20, 97, 23);
        let shared_lineart_mean = mean_alpha_in_rect(&refined, 42, 74, 78, 78);
        let erased_old_text_mean = mean_alpha_in_rect(&refined, 34, 38, 54, 58);
        let new_translated_text_mean = mean_alpha_in_rect(&refined, 64, 38, 84, 58);

        assert!(
            border_mean < 40.0,
            "bubble black border should be protected (mean alpha < 40), got {border_mean}"
        );
        assert!(
            shared_lineart_mean < 55.0,
            "shared stable lineart should be protected (mean alpha < 55), got {shared_lineart_mean}"
        );
        assert!(
            erased_old_text_mean >= 200.0,
            "erased old text region must remain covered (>= 200), got {erased_old_text_mean}"
        );
        assert!(
            new_translated_text_mean >= 200.0,
            "new translated text region must remain covered (>= 200), got {new_translated_text_mean}"
        );
    }
}
