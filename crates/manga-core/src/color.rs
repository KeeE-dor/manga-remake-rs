use image::{Rgb, RgbImage};
use rayon::prelude::*;

/// Matches original utils.py `isGrayMap`: mean variance across (R-G), (G-B), (B-R) <= threshold.
pub fn is_gray_map(img: &RgbImage, threshold: f64) -> bool {
    let pixels = img.as_raw();
    let count = pixels.len() / 3;
    if count == 0 {
        return true;
    }

    let (sum_rg, sum_gb, sum_br) = pixels
        .par_chunks_exact(3)
        .map(|p| {
            let r = f64::from(p[0]);
            let g = f64::from(p[1]);
            let b = f64::from(p[2]);
            (r - g, g - b, b - r)
        })
        .reduce(
            || (0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
        );

    let n = count as f64;
    let mean_rg = sum_rg / n;
    let mean_gb = sum_gb / n;
    let mean_br = sum_br / n;

    let (var_rg, var_gb, var_br) = pixels
        .par_chunks_exact(3)
        .map(|p| {
            let r = f64::from(p[0]);
            let g = f64::from(p[1]);
            let b = f64::from(p[2]);
            let drg = (r - g) - mean_rg;
            let dgb = (g - b) - mean_gb;
            let dbr = (b - r) - mean_br;
            (drg * drg, dgb * dgb, dbr * dbr)
        })
        .reduce(
            || (0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
        );

    let mean_var = ((var_rg / n) + (var_gb / n) + (var_br / n)) / 3.0;
    mean_var <= threshold
}

fn cdf_lut_u8(values: &[u8]) -> [f64; 256] {
    let mut hist = [0usize; 256];
    for &v in values {
        hist[v as usize] += 1;
    }
    let total = values.len().max(1) as f64;
    let mut cdf = [0.0f64; 256];
    let mut acc = 0usize;
    for i in 0..256 {
        acc += hist[i];
        cdf[i] = acc as f64 / total;
    }
    cdf
}

fn build_match_lut(src_cdf: &[f64; 256], ref_cdf: &[f64; 256]) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut ref_idx = 0usize;
    for src_idx in 0..256 {
        let target = src_cdf[src_idx];
        while ref_idx < 255 && ref_cdf[ref_idx] < target {
            ref_idx += 1;
        }
        lut[src_idx] = ref_idx as u8;
    }
    lut
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn rgb_to_lab(rgb: Rgb<u8>) -> [f32; 3] {
    let r = srgb_to_linear(f32::from(rgb[0]) / 255.0);
    let g = srgb_to_linear(f32::from(rgb[1]) / 255.0);
    let b = srgb_to_linear(f32::from(rgb[2]) / 255.0);

    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };

    let fx = f(x);
    let fy = f(y);
    let fz = f(z);

    let l = (116.0 * fy - 16.0).clamp(0.0, 100.0);
    let a = (500.0 * (fx - fy)).clamp(-128.0, 127.0);
    let lab_b = (200.0 * (fy - fz)).clamp(-128.0, 127.0);
    [l, a, lab_b]
}

fn lab_to_rgb(lab: [f32; 3]) -> Rgb<u8> {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = lab[1] / 500.0 + fy;
    let fz = fy - lab[2] / 200.0;

    let f_inv = |t: f32| {
        let t3 = t * t * t;
        if t3 > 0.008856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };

    let x = f_inv(fx) * 0.95047;
    let y = f_inv(fy) * 1.00000;
    let z = f_inv(fz) * 1.08883;

    let r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

    let r = (linear_to_srgb(r_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
    let g = (linear_to_srgb(g_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
    let b = (linear_to_srgb(b_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
    Rgb([r, g, b])
}

pub fn align_image_color(src: &RgbImage, reference: &RgbImage) -> RgbImage {
    let (w, h) = src.dimensions();
    if w == 0 || h == 0 {
        return src.clone();
    }

    let is_gray = is_gray_map(src, 10.0) && is_gray_map(reference, 10.0);
    if is_gray {
        let src_gray: Vec<u8> = src
            .pixels()
            .map(|p| ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3) as u8)
            .collect();
        let ref_gray: Vec<u8> = reference
            .pixels()
            .map(|p| ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3) as u8)
            .collect();

        let lut = build_match_lut(&cdf_lut_u8(&src_gray), &cdf_lut_u8(&ref_gray));
        let out_raw: Vec<u8> = src_gray
            .par_iter()
            .flat_map_iter(|&g| {
                let v = lut[g as usize];
                [v, v, v]
            })
            .collect();
        return RgbImage::from_raw(w, h, out_raw).unwrap_or_else(|| src.clone());
    }

    let src_lab: Vec<[f32; 3]> = src.par_pixels().map(|&p| rgb_to_lab(p)).collect();
    let ref_lab: Vec<[f32; 3]> = reference.par_pixels().map(|&p| rgb_to_lab(p)).collect();

    let quantize = |vals: &[[f32; 3]], ch: usize, min_v: f32, span: f32| -> Vec<u8> {
        vals.iter()
            .map(|lab| {
                let norm = ((lab[ch] - min_v) / span).clamp(0.0, 1.0);
                (norm * 255.0).round() as u8
            })
            .collect()
    };

    let src_l = quantize(&src_lab, 0, 0.0, 100.0);
    let ref_l = quantize(&ref_lab, 0, 0.0, 100.0);
    let lut_l = build_match_lut(&cdf_lut_u8(&src_l), &cdf_lut_u8(&ref_l));

    let src_a = quantize(&src_lab, 1, -128.0, 255.0);
    let ref_a = quantize(&ref_lab, 1, -128.0, 255.0);
    let lut_a = build_match_lut(&cdf_lut_u8(&src_a), &cdf_lut_u8(&ref_a));

    let src_b = quantize(&src_lab, 2, -128.0, 255.0);
    let ref_b = quantize(&ref_lab, 2, -128.0, 255.0);
    let lut_b = build_match_lut(&cdf_lut_u8(&src_b), &cdf_lut_u8(&ref_b));

    let out_raw: Vec<u8> = (0..src_lab.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let l = f32::from(lut_l[src_l[i] as usize]) / 255.0 * 100.0;
            let a = f32::from(lut_a[src_a[i] as usize]) / 255.0 * 255.0 - 128.0;
            let b = f32::from(lut_b[src_b[i] as usize]) / 255.0 * 255.0 - 128.0;
            let rgb = lab_to_rgb([l, a, b]);
            [rgb[0], rgb[1], rgb[2]]
        })
        .collect();

    RgbImage::from_raw(w, h, out_raw).unwrap_or_else(|| src.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_gray_map_classification() {
        let pure_gray = RgbImage::from_pixel(16, 16, Rgb([128, 128, 128]));
        assert!(is_gray_map(&pure_gray, 10.0));

        let slightly_warm_gray = RgbImage::from_pixel(16, 16, Rgb([132, 128, 125]));
        assert!(is_gray_map(&slightly_warm_gray, 25.0));

        let mut colorful = RgbImage::new(32, 16);
        for (x, _y, p) in colorful.enumerate_pixels_mut() {
            if x < 16 {
                *p = Rgb([240, 20, 20]);
            } else {
                *p = Rgb([20, 40, 240]);
            }
        }
        assert!(!is_gray_map(&colorful, 10.0));
    }

    #[test]
    fn test_align_image_color_gray_and_rgb() {
        let mut src_gray = RgbImage::new(32, 16);
        let mut ref_gray = RgbImage::new(32, 16);
        for (x, y, p) in src_gray.enumerate_pixels_mut() {
            let v = ((x * 2 + y) % 80) as u8;
            *p = Rgb([v, v, v]);
        }
        for (x, y, p) in ref_gray.enumerate_pixels_mut() {
            let v = (150 + ((x * 3 + y) % 100)) as u8;
            *p = Rgb([v, v, v]);
        }
        let aligned_gray = align_image_color(&src_gray, &ref_gray);
        let mean_src: f64 = src_gray.pixels().map(|p| f64::from(p[0])).sum::<f64>() / 512.0;
        let mean_aligned: f64 =
            aligned_gray.pixels().map(|p| f64::from(p[0])).sum::<f64>() / 512.0;
        assert!(mean_aligned > mean_src + 80.0);

        let src_rgb = RgbImage::from_pixel(16, 16, Rgb([60, 80, 90]));
        let ref_rgb = RgbImage::from_pixel(16, 16, Rgb([210, 120, 70]));
        let aligned_rgb = align_image_color(&src_rgb, &ref_rgb);
        assert_eq!(aligned_rgb.dimensions(), (16, 16));
        assert!(aligned_rgb.get_pixel(0, 0)[0] > src_rgb.get_pixel(0, 0)[0]);
    }
}
