use std::collections::VecDeque;

/// Warning emitted when a dark-to-light cluster inside the candidate text range
/// is not covered by the final overlay mask (source text likely left behind).
pub const WARN_SOURCE_LEFT: &str = "overlay.source_left";

/// Warning emitted when a light-to-dark cluster inside the candidate text range
/// is not covered by the final overlay mask (translated text likely clipped/missing).
pub const WARN_TRANSLATION_MISSING: &str = "overlay.translation_missing";

const TEXT_THRESHOLD: u8 = 128;
const MASK_THRESHOLD: u8 = 128;
const LUMA_DELTA: i16 = 48;
const MIN_CLUSTER_PIXELS: usize = 12;
const FILL_LUMA_DELTA: i16 = 32;
const MIN_FILL_CLUSTER_PIXELS: usize = 4;

const FLAG_DARK_TO_LIGHT: u8 = 0b01;
const FLAG_LIGHT_TO_DARK: u8 = 0b10;

/// Audits an aligned overlay pair (`base` -> `top`) against the final overlay `mask`
/// and candidate `text` region.
///
/// Within pixels where `text` is active and `mask` does not cover, detects clustered
/// significant dark-to-light (`overlay.source_left`) and light-to-dark
/// (`overlay.translation_missing`) transitions while tolerating 1px misalignment
/// between `base` and `top` and rejecting scattered noise.
///
/// Returns an empty vector safely if image dimensions do not match or are empty.
fn compute_issue_flags(
    base: &image::RgbImage,
    top: &image::RgbImage,
    mask: &image::GrayImage,
    text: &image::GrayImage,
    luma_delta: i16,
) -> Option<(Vec<u8>, usize, usize, usize, usize)> {
    let (w, h) = base.dimensions();
    if top.dimensions() != (w, h) || mask.dimensions() != (w, h) || text.dimensions() != (w, h) {
        return None;
    }
    if w == 0 || h == 0 {
        return None;
    }

    let width = w as usize;
    let height = h as usize;
    let base_raw = base.as_raw().as_slice();
    let top_raw = top.as_raw().as_slice();
    let mask_raw = mask.as_raw().as_slice();
    let text_raw = text.as_raw().as_slice();

    let mut flags = vec![0u8; width * height];
    let mut d2l_count = 0usize;
    let mut l2d_count = 0usize;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if text_raw[idx] < TEXT_THRESHOLD || mask_raw[idx] >= MASK_THRESHOLD {
                continue;
            }

            let base_l = rgb_luma_at(base_raw, idx);
            let top_l = rgb_luma_at(top_raw, idx);

            let mut pixel_flags = 0u8;

            // Dark-to-light (source text erased in `top` but uncovered by `mask`):
            // require `top` to remain significantly brighter than `base(x, y)`
            // across the full 3x3 neighborhood to tolerate 1px misalignment.
            if top_l - base_l >= luma_delta {
                let top_min = min_luma_3x3(top_raw, width, height, x, y);
                if top_min - base_l >= luma_delta {
                    pixel_flags |= FLAG_DARK_TO_LIGHT;
                    d2l_count += 1;
                }
            }

            // Light-to-dark (translated text rendered in `top` but uncovered by `mask`):
            // require `base` to remain significantly brighter than `top(x, y)`
            // across the full 3x3 neighborhood to tolerate 1px misalignment.
            if base_l - top_l >= luma_delta {
                let base_min = min_luma_3x3(base_raw, width, height, x, y);
                if base_min - top_l >= luma_delta {
                    pixel_flags |= FLAG_LIGHT_TO_DARK;
                    l2d_count += 1;
                }
            }

            flags[idx] = pixel_flags;
        }
    }

    Some((flags, width, height, d2l_count, l2d_count))
}

fn build_issue_mask(
    base: &image::RgbImage,
    top: &image::RgbImage,
    mask: &image::GrayImage,
    text: &image::GrayImage,
    luma_delta: i16,
    min_cluster_pixels: usize,
) -> image::GrayImage {
    let (w, h) = base.dimensions();
    let Some((flags, width, height, d2l_count, l2d_count)) =
        compute_issue_flags(base, top, mask, text, luma_delta)
    else {
        return image::GrayImage::new(w, h);
    };

    let mut out = vec![0u8; width * height];
    if d2l_count >= min_cluster_pixels {
        mark_clusters(
            &flags,
            &mut out,
            width,
            height,
            FLAG_DARK_TO_LIGHT,
            min_cluster_pixels,
        );
    }
    if l2d_count >= min_cluster_pixels {
        mark_clusters(
            &flags,
            &mut out,
            width,
            height,
            FLAG_LIGHT_TO_DARK,
            min_cluster_pixels,
        );
    }

    image::GrayImage::from_raw(w, h, out).unwrap_or_else(|| image::GrayImage::new(w, h))
}

/// Generates a binary issue mask (`255` = pixel belonging to a clustered issue, `0` = clean)
/// using the exact same luminance-delta, 3x3 neighborhood tolerance, and connected-cluster
/// criteria as [`audit`].
pub fn audit_issue_mask(
    base: &image::RgbImage,
    top: &image::RgbImage,
    mask: &image::GrayImage,
    text: &image::GrayImage,
) -> image::GrayImage {
    build_issue_mask(base, top, mask, text, LUMA_DELTA, MIN_CLUSTER_PIXELS)
}

/// Paints clustered anomaly regions (suspected missed translation or leftover source text)
/// directly into `mask` as white (`255`), with a 2px dilation clipped to `text >= 128`
/// so anti-aliased glyph edges and small leftover particles are cleanly covered without
/// spilling onto artwork.
/// Returns the number of newly painted pixels.
pub fn apply_anomaly_fill(
    base: &image::RgbImage,
    top: &image::RgbImage,
    mask: &mut image::GrayImage,
    text: &image::GrayImage,
) -> usize {
    let issue = build_issue_mask(
        base,
        top,
        mask,
        text,
        FILL_LUMA_DELTA,
        MIN_FILL_CLUSTER_PIXELS,
    );
    let (w, h) = mask.dimensions();
    if issue.dimensions() != (w, h) || text.dimensions() != (w, h) || w == 0 || h == 0 {
        return 0;
    }
    let width = w as usize;
    let height = h as usize;
    let issue_raw = issue.as_raw().as_slice();
    let text_raw = text.as_raw().as_slice();
    let mask_raw = mask.as_mut();
    let mut painted = 0usize;

    for y in 0..height {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(height - 1);
        for x in 0..width {
            let idx = y * width + x;
            if mask_raw[idx] >= MASK_THRESHOLD || text_raw[idx] < TEXT_THRESHOLD {
                continue;
            }
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(width - 1);
            let mut near_issue = false;
            'nbr: for ny in y0..=y1 {
                let nrow = ny * width;
                for nx in x0..=x1 {
                    if issue_raw[nrow + nx] > 0 {
                        near_issue = true;
                        break 'nbr;
                    }
                }
            }
            if near_issue {
                mask_raw[idx] = 255;
                painted += 1;
            }
        }
    }
    painted
}

pub fn audit(
    base: &image::RgbImage,
    top: &image::RgbImage,
    mask: &image::GrayImage,
    text: &image::GrayImage,
) -> Vec<String> {
    let Some((mut flags, width, height, d2l_count, l2d_count)) =
        compute_issue_flags(base, top, mask, text, LUMA_DELTA)
    else {
        return Vec::new();
    };

    let mut warnings = Vec::new();
    if d2l_count >= MIN_CLUSTER_PIXELS
        && has_cluster(
            &mut flags,
            width,
            height,
            FLAG_DARK_TO_LIGHT,
            MIN_CLUSTER_PIXELS,
        )
    {
        warnings.push(WARN_SOURCE_LEFT.to_string());
    }
    if l2d_count >= MIN_CLUSTER_PIXELS
        && has_cluster(
            &mut flags,
            width,
            height,
            FLAG_LIGHT_TO_DARK,
            MIN_CLUSTER_PIXELS,
        )
    {
        warnings.push(WARN_TRANSLATION_MISSING.to_string());
    }

    warnings
}

#[inline]
fn rgb_luma_at(raw: &[u8], pixel_idx: usize) -> i16 {
    let i = pixel_idx * 3;
    ((77 * raw[i] as u32 + 150 * raw[i + 1] as u32 + 29 * raw[i + 2] as u32) >> 8) as i16
}

#[inline]
fn min_luma_3x3(raw: &[u8], width: usize, height: usize, x: usize, y: usize) -> i16 {
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(height - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(width - 1);

    let mut min_val = i16::MAX;
    for ny in y0..=y1 {
        let row = ny * width;
        for nx in x0..=x1 {
            let l = rgb_luma_at(raw, row + nx);
            if l < min_val {
                min_val = l;
            }
        }
    }
    min_val
}

fn mark_clusters(
    flags: &[u8],
    out: &mut [u8],
    width: usize,
    height: usize,
    bit: u8,
    min_pixels: usize,
) {
    let mut visited = vec![false; width * height];
    let mut queue = VecDeque::new();
    let mut component = Vec::new();

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let start_idx = row + x;
            if visited[start_idx] || (flags[start_idx] & bit) == 0 {
                continue;
            }
            visited[start_idx] = true;
            queue.clear();
            component.clear();
            queue.push_back((x, y));

            while let Some((cx, cy)) = queue.pop_front() {
                component.push(cy * width + cx);

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(height - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(width - 1);

                for ny in y0..=y1 {
                    let nrow = ny * width;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if !visited[nidx] && (flags[nidx] & bit) != 0 {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            if component.len() >= min_pixels {
                for &idx in &component {
                    out[idx] = 255;
                }
            }
        }
    }
}

fn has_cluster(flags: &mut [u8], width: usize, height: usize, bit: u8, min_pixels: usize) -> bool {
    let mut queue = VecDeque::new();

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let start_idx = row + x;
            if (flags[start_idx] & bit) == 0 {
                continue;
            }

            flags[start_idx] &= !bit;
            queue.clear();
            queue.push_back((x, y));
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                count += 1;
                if count >= min_pixels {
                    return true;
                }

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(height - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(width - 1);

                for ny in y0..=y1 {
                    let nrow = ny * width;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if (flags[nidx] & bit) != 0 {
                            flags[nidx] &= !bit;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    fn solid_rgb(w: u32, h: u32, color: [u8; 3]) -> RgbImage {
        RgbImage::from_pixel(w, h, Rgb(color))
    }

    fn solid_gray(w: u32, h: u32, val: u8) -> GrayImage {
        GrayImage::from_pixel(w, h, Luma([val]))
    }

    fn fill_rgb_rect(img: &mut RgbImage, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 3]) {
        for y in y0..(y0 + h) {
            for x in x0..(x0 + w) {
                img.put_pixel(x, y, Rgb(color));
            }
        }
    }

    fn fill_gray_rect(img: &mut GrayImage, x0: u32, y0: u32, w: u32, h: u32, val: u8) {
        for y in y0..(y0 + h) {
            for x in x0..(x0 + w) {
                img.put_pixel(x, y, Luma([val]));
            }
        }
    }

    #[test]
    fn clean_when_fully_covered_by_mask() {
        let mut base = solid_rgb(40, 40, [245, 245, 245]);
        let mut top = solid_rgb(40, 40, [245, 245, 245]);
        fill_rgb_rect(&mut base, 6, 6, 6, 6, [20, 20, 20]);
        fill_rgb_rect(&mut top, 20, 20, 6, 6, [20, 20, 20]);

        let text = solid_gray(40, 40, 255);
        let mask = solid_gray(40, 40, 255);

        assert!(audit(&base, &top, &mask, &text).is_empty());
    }

    #[test]
    fn clean_when_outside_text_range() {
        let mut base = solid_rgb(40, 40, [245, 245, 245]);
        let mut top = solid_rgb(40, 40, [245, 245, 245]);
        fill_rgb_rect(&mut base, 6, 6, 6, 6, [20, 20, 20]);
        fill_rgb_rect(&mut top, 20, 20, 6, 6, [20, 20, 20]);

        let text = solid_gray(40, 40, 0);
        let mask = solid_gray(40, 40, 0);

        assert!(audit(&base, &top, &mask, &text).is_empty());
    }

    #[test]
    fn detects_source_left_cluster() {
        let mut base = solid_rgb(40, 40, [245, 245, 245]);
        let top = solid_rgb(40, 40, [245, 245, 245]);
        fill_rgb_rect(&mut base, 10, 10, 5, 5, [15, 15, 15]);

        let mut text = solid_gray(40, 40, 0);
        fill_gray_rect(&mut text, 5, 5, 20, 20, 255);
        let mask = solid_gray(40, 40, 0);

        assert_eq!(
            audit(&base, &top, &mask, &text),
            vec![WARN_SOURCE_LEFT.to_string()]
        );
    }

    #[test]
    fn detects_translation_missing_cluster() {
        let base = solid_rgb(40, 40, [245, 245, 245]);
        let mut top = solid_rgb(40, 40, [245, 245, 245]);
        fill_rgb_rect(&mut top, 12, 12, 5, 5, [15, 15, 15]);

        let mut text = solid_gray(40, 40, 0);
        fill_gray_rect(&mut text, 8, 8, 20, 20, 255);
        let mask = solid_gray(40, 40, 0);

        assert_eq!(
            audit(&base, &top, &mask, &text),
            vec![WARN_TRANSLATION_MISSING.to_string()]
        );
    }

    #[test]
    fn detects_both_warnings_in_deterministic_order() {
        let mut base = solid_rgb(48, 48, [240, 240, 240]);
        let mut top = solid_rgb(48, 48, [240, 240, 240]);
        fill_rgb_rect(&mut base, 6, 6, 4, 4, [10, 10, 10]);
        fill_rgb_rect(&mut top, 26, 26, 4, 4, [10, 10, 10]);

        let text = solid_gray(48, 48, 255);
        let mask = solid_gray(48, 48, 0);

        assert_eq!(
            audit(&base, &top, &mask, &text),
            vec![
                WARN_SOURCE_LEFT.to_string(),
                WARN_TRANSLATION_MISSING.to_string()
            ]
        );
    }

    #[test]
    fn tolerates_1px_misalignment() {
        let mut base = solid_rgb(48, 48, [245, 245, 245]);
        let mut top = solid_rgb(48, 48, [245, 245, 245]);

        // Same dark stroke shifted by (+1, +1) in `top`.
        fill_rgb_rect(&mut base, 10, 10, 12, 3, [10, 10, 10]);
        fill_rgb_rect(&mut top, 11, 11, 12, 3, [10, 10, 10]);

        // Vertical stroke shifted by (-1, 0) in `top`.
        fill_rgb_rect(&mut base, 30, 10, 2, 14, [10, 10, 10]);
        fill_rgb_rect(&mut top, 29, 10, 2, 14, [10, 10, 10]);

        let text = solid_gray(48, 48, 255);
        let mask = solid_gray(48, 48, 0);

        assert!(audit(&base, &top, &mask, &text).is_empty());
    }

    #[test]
    fn ignores_scattered_noise() {
        let mut base = solid_rgb(64, 64, [240, 240, 240]);
        let mut top = solid_rgb(64, 64, [240, 240, 240]);

        // Place 25 isolated 2x2 specks (100 pixels total) for each direction,
        // separated by gaps so no single cluster reaches MIN_CLUSTER_PIXELS.
        for gy in 0..5 {
            for gx in 0..5 {
                let x = 2 + gx * 6;
                let y = 2 + gy * 6;
                fill_rgb_rect(&mut base, x, y, 2, 2, [0, 0, 0]);
                fill_rgb_rect(&mut top, x + 32, y + 32, 2, 2, [0, 0, 0]);
            }
        }

        let text = solid_gray(64, 64, 255);
        let mask = solid_gray(64, 64, 0);

        assert!(audit(&base, &top, &mask, &text).is_empty());
    }

    #[test]
    fn dimension_mismatch_and_empty_return_empty_safely() {
        let base = solid_rgb(20, 20, [240, 240, 240]);
        let top_diff = solid_rgb(20, 21, [10, 10, 10]);
        let top_same = solid_rgb(20, 20, [10, 10, 10]);
        let mask_diff = solid_gray(19, 20, 0);
        let mask_same = solid_gray(20, 20, 0);
        let text_diff = solid_gray(20, 19, 255);
        let text_same = solid_gray(20, 20, 255);

        assert!(audit(&base, &top_diff, &mask_same, &text_same).is_empty());
        assert!(audit(&base, &top_same, &mask_diff, &text_same).is_empty());
        assert!(audit(&base, &top_same, &mask_same, &text_diff).is_empty());

        let empty_rgb = RgbImage::new(0, 0);
        let empty_gray = GrayImage::new(0, 0);
        assert!(audit(&empty_rgb, &empty_rgb, &empty_gray, &empty_gray).is_empty());

        let tiny_base = solid_rgb(1, 1, [0, 0, 0]);
        let tiny_top = solid_rgb(1, 1, [255, 255, 255]);
        let tiny_mask = solid_gray(1, 1, 0);
        let tiny_text = solid_gray(1, 1, 255);
        assert!(audit(&tiny_base, &tiny_top, &tiny_mask, &tiny_text).is_empty());
    }

    #[test]
    fn apply_anomaly_fill_paints_issues_and_clears_audit() {
        let mut base = solid_rgb(48, 48, [245, 245, 245]);
        let mut top = solid_rgb(48, 48, [245, 245, 245]);
        fill_rgb_rect(&mut base, 6, 6, 4, 4, [15, 15, 15]);
        fill_rgb_rect(&mut top, 26, 26, 4, 4, [15, 15, 15]);

        let mut text = solid_gray(48, 48, 0);
        fill_gray_rect(&mut text, 4, 4, 12, 12, 255);
        fill_gray_rect(&mut text, 24, 24, 12, 12, 255);
        let mut mask = solid_gray(48, 48, 0);

        assert_eq!(audit(&base, &top, &mask, &text).len(), 2);
        let painted = apply_anomaly_fill(&base, &top, &mut mask, &text);
        assert!(painted >= 32);
        assert_eq!(mask.get_pixel(0, 0)[0], 0);
        assert!(audit(&base, &top, &mask, &text).is_empty());
    }

    #[test]
    fn apply_anomaly_fill_cleans_small_soft_contrast_specks_inside_text() {
        let mut base = solid_rgb(32, 32, [245, 245, 245]);
        let top = solid_rgb(32, 32, [245, 245, 245]);
        // 5-pixel L-shaped leftover speck with softer contrast (luma delta ~ 36: 245 - 209 = 36).
        for &(x, y) in &[(15, 15), (16, 15), (17, 15), (15, 16), (16, 16)] {
            base.put_pixel(x, y, Rgb([209, 209, 209]));
        }

        let mut text = solid_gray(32, 32, 0);
        fill_gray_rect(&mut text, 10, 10, 12, 12, 255);
        let mut mask = solid_gray(32, 32, 0);

        // Regular audit / audit_issue_mask stay unchanged (require LUMA_DELTA=48 & >=12 px).
        assert!(audit(&base, &top, &mask, &text).is_empty());

        let painted = apply_anomaly_fill(&base, &top, &mut mask, &text);
        assert!(painted > 5);
        for &(x, y) in &[(15, 15), (16, 15), (17, 15), (15, 16), (16, 16)] {
            assert_eq!(mask.get_pixel(x, y)[0], 255);
        }
        // 2px dilation covers (13, 15) and (19, 15), clipped to text region.
        assert_eq!(mask.get_pixel(13, 15)[0], 255);
        assert_eq!(mask.get_pixel(19, 15)[0], 255);
        // Outside text region remains 0.
        assert_eq!(mask.get_pixel(9, 15)[0], 0);
    }
}
