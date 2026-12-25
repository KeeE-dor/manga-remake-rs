use image::{GrayImage, RgbImage};
use rayon::prelude::*;

pub fn surface_blur(img: &RgbImage, radius: u32, threshold: u8) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || radius == 0 {
        return img.clone();
    }

    let r = radius as i32;
    let thresh = f32::from(threshold);
    let raw = img.as_raw();

    let out_raw: Vec<u8> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = Vec::with_capacity((w * 3) as usize);
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let center_idx = ((y * w + x) * 3) as usize;
                let cr = f32::from(raw[center_idx]);
                let cg = f32::from(raw[center_idx + 1]);
                let cb = f32::from(raw[center_idx + 2]);

                let mut sum_r = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                let mut sum_w = 0.0f32;

                for dy in -r..=r {
                    let ny = (yi + dy).clamp(0, h as i32 - 1) as u32;
                    for dx in -r..=r {
                        let nx = (xi + dx).clamp(0, w as i32 - 1) as u32;
                        let n_idx = ((ny * w + nx) * 3) as usize;
                        let nr = f32::from(raw[n_idx]);
                        let ng = f32::from(raw[n_idx + 1]);
                        let nb = f32::from(raw[n_idx + 2]);

                        let diff = ((nr - cr).abs() + (ng - cg).abs() + (nb - cb).abs()) / 3.0;
                        let weight = if thresh <= 0.0 {
                            if diff == 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        } else {
                            (1.0 - diff / thresh).max(0.0)
                        };

                        sum_r += nr * weight;
                        sum_g += ng * weight;
                        sum_b += nb * weight;
                        sum_w += weight;
                    }
                }

                if sum_w > 0.0 {
                    row.push((sum_r / sum_w).round().clamp(0.0, 255.0) as u8);
                    row.push((sum_g / sum_w).round().clamp(0.0, 255.0) as u8);
                    row.push((sum_b / sum_w).round().clamp(0.0, 255.0) as u8);
                } else {
                    row.push(raw[center_idx]);
                    row.push(raw[center_idx + 1]);
                    row.push(raw[center_idx + 2]);
                }
            }
            row
        })
        .collect();

    RgbImage::from_raw(w, h, out_raw).unwrap_or_else(|| img.clone())
}

pub fn apply_levels(img: &RgbImage, black: u8, white: u8, gamma: f32) -> RgbImage {
    let span = (white.saturating_sub(black)).max(1) as f32;
    let inv_gamma = if gamma <= 0.0 { 1.0 } else { 1.0 / gamma };

    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = i as u8;
        if v <= black {
            *slot = 0;
        } else if v >= white {
            *slot = 255;
        } else {
            let norm = (f32::from(v - black) / span).clamp(0.0, 1.0);
            *slot = (norm.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    let (w, h) = img.dimensions();
    let out_raw: Vec<u8> = img
        .as_raw()
        .par_iter()
        .map(|&v| lut[v as usize])
        .collect();
    RgbImage::from_raw(w, h, out_raw).unwrap_or_else(|| img.clone())
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 {
        return vec![1.0];
    }
    let radius = (sigma * 3.0).ceil() as i32;
    let mut kernel = Vec::with_capacity((radius * 2 + 1) as usize);
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let x = i as f32;
        let val = (-x * x / denom).exp();
        kernel.push(val);
        sum += val;
    }
    for v in &mut kernel {
        *v /= sum;
    }
    kernel
}

fn separable_gaussian_f32(data: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if w == 0 || h == 0 || sigma <= 0.0 {
        return data.to_vec();
    }
    let kernel = gaussian_kernel_1d(sigma);
    let radius = (kernel.len() / 2) as isize;

    let horiz: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![0.0f32; w];
            for (x, slot) in row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k_idx, &kv) in kernel.iter().enumerate() {
                    let offset = k_idx as isize - radius;
                    let nx = (x as isize + offset).clamp(0, w as isize - 1) as usize;
                    acc += data[y * w + nx] * kv;
                }
                *slot = acc;
            }
            row
        })
        .collect();

    let vert: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![0.0f32; w];
            for x in 0..w {
                let mut acc = 0.0f32;
                for (k_idx, &kv) in kernel.iter().enumerate() {
                    let offset = k_idx as isize - radius;
                    let ny = (y as isize + offset).clamp(0, h as isize - 1) as usize;
                    acc += horiz[ny * w + x] * kv;
                }
                row[x] = acc;
            }
            row
        })
        .collect();

    vert
}

pub fn usm_sharpen(img: &RgbImage, amount_pct: f32, radius: f32, threshold: u8) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || amount_pct <= 0.0 {
        return img.clone();
    }

    let wu = w as usize;
    let hu = h as usize;
    let amount = amount_pct / 100.0;
    let thresh = f32::from(threshold);

    let mut channels = [
        Vec::with_capacity(wu * hu),
        Vec::with_capacity(wu * hu),
        Vec::with_capacity(wu * hu),
    ];
    for p in img.pixels() {
        channels[0].push(f32::from(p[0]));
        channels[1].push(f32::from(p[1]));
        channels[2].push(f32::from(p[2]));
    }

    let blurred_r = separable_gaussian_f32(&channels[0], wu, hu, radius);
    let blurred_g = separable_gaussian_f32(&channels[1], wu, hu, radius);
    let blurred_b = separable_gaussian_f32(&channels[2], wu, hu, radius);

    let out_raw: Vec<u8> = (0..(wu * hu))
        .into_par_iter()
        .flat_map_iter(|i| {
            let sharpen_ch = |orig: f32, blur: f32| -> u8 {
                let diff = orig - blur;
                let res = if diff.abs() >= thresh {
                    orig + amount * diff
                } else {
                    orig
                };
                res.round().clamp(0.0, 255.0) as u8
            };
            [
                sharpen_ch(channels[0][i], blurred_r[i]),
                sharpen_ch(channels[1][i], blurred_g[i]),
                sharpen_ch(channels[2][i], blurred_b[i]),
            ]
        })
        .collect();

    RgbImage::from_raw(w, h, out_raw).unwrap_or_else(|| img.clone())
}

pub fn contract_and_feather_mask(
    mask: &GrayImage,
    contract_px: u32,
    feather_px: f32,
) -> Vec<f32> {
    let (w, h) = mask.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 {
        return Vec::new();
    }

    let mut current: Vec<f32> = mask.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();

    if contract_px > 0 {
        let r = contract_px as i32;
        let eroded: Vec<f32> = (0..hu)
            .into_par_iter()
            .flat_map_iter(|y| {
                let yi = y as i32;
                let mut row = vec![0.0f32; wu];
                for (x, slot) in row.iter_mut().enumerate() {
                    let xi = x as i32;
                    let mut min_val = 1.0f32;
                    for dy in -r..=r {
                        let ny = (yi + dy).clamp(0, hu as i32 - 1) as usize;
                        for dx in -r..=r {
                            let nx = (xi + dx).clamp(0, wu as i32 - 1) as usize;
                            let v = current[ny * wu + nx];
                            if v < min_val {
                                min_val = v;
                            }
                        }
                    }
                    *slot = min_val;
                }
                row
            })
            .collect();
        current = eroded;
    }

    if feather_px > 0.0 {
        current = separable_gaussian_f32(&current, wu, hu, feather_px);
    }

    for v in &mut current {
        *v = v.clamp(0.0, 1.0);
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_filters_dimensions_and_ranges() {
        let mut img = RgbImage::new(24, 24);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let v = ((x * 9 + y * 5) % 256) as u8;
            *p = Rgb([v, v.saturating_sub(10), v.saturating_add(10)]);
        }

        let blurred = surface_blur(&img, 2, 20);
        assert_eq!(blurred.dimensions(), (24, 24));

        let leveled = apply_levels(&img, 20, 230, 1.2);
        assert_eq!(leveled.dimensions(), (24, 24));

        let sharpened = usm_sharpen(&img, 80.0, 1.0, 4);
        assert_eq!(sharpened.dimensions(), (24, 24));

        let mut mask = GrayImage::new(24, 24);
        for y in 4..20 {
            for x in 4..20 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let alpha = contract_and_feather_mask(&mask, 2, 1.5);
        assert_eq!(alpha.len(), 24 * 24);
        assert!(alpha.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!((alpha[12 * 24 + 12] - 1.0).abs() < 1e-5);
        assert!(alpha[0] < 0.05);
    }
}
