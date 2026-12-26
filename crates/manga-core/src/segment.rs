use crate::config::RemakeConfig;
use crate::ort_session::CoreError;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, Luma, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

fn resize_rgb(img: &RgbImage, dst_w: u32, dst_h: u32, alg: ResizeAlg) -> Result<RgbImage, CoreError> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(CoreError::InvalidInput(
            "Image dimensions must be > 0 for resize".to_string(),
        ));
    }
    let src = Image::from_vec_u8(w, h, img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("resize src error: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(alg);
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("resize error: {e}")))?;
    RgbImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build resized RgbImage".to_string()))
}

#[derive(Debug, Clone)]
pub struct DualTextMasks {
    pub base_text: GrayImage,
    pub top_text: GrayImage,
}

pub struct ComicTextDetectorOnnx {
    pub session: Arc<Mutex<Session>>,
    pub threshold: f32,
}

impl ComicTextDetectorOnnx {
    pub fn new(session: Arc<Mutex<Session>>) -> Self {
        Self {
            session,
            threshold: 0.5,
        }
    }
}

impl ComicTextDetectorOnnx {
    /// Runs ComicTextDetector on a single image and returns a probability map (`0..=255`).
    pub fn predict_prob_map(
        &mut self,
        img: &RgbImage,
        config: &RemakeConfig,
    ) -> Result<GrayImage, CoreError> {
        let mut session = self
            .session
            .lock()
            .map_err(|e| CoreError::Ort(format!("Failed to lock detector session: {e}")))?;
        if img.width().max(img.height()) > 1024 {
            let global = detect_text_prob_map(&mut session,img)?;
            let local=tiled_inference_prob(img,1024,192,|tile|detect_text_prob_map(&mut session,tile))?;
            Ok(union_gray_masks(&global,&local))
        } else if config.tiled_inference {
            tiled_inference_prob(img, config.tile_size, config.tile_overlap, |tile| {
                detect_text_prob_map(&mut session, tile)
            })
        } else {
            detect_text_prob_map(&mut session, img)
        }
    }

    /// Runs ComicTextDetector on both `base` and `aligned_top`, returning individual probability
    /// maps.
    pub fn predict_dual(
        &mut self,
        base: &RgbImage,
        aligned_top: &RgbImage,
        config: &RemakeConfig,
    ) -> Result<DualTextMasks, CoreError> {
        let base_text = self.predict_prob_map(base, config)?;
        let top_text = self.predict_prob_map(aligned_top, config)?;
        Ok(DualTextMasks {
            base_text,
            top_text,
        })
    }
}

pub fn union_gray_masks(a: &GrayImage, b: &GrayImage) -> GrayImage {
    let (w, h) = a.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let av = a.get_pixel(x, y)[0];
            let bv = if x < b.width() && y < b.height() {
                b.get_pixel(x, y)[0]
            } else {
                0
            };
            out.put_pixel(x, y, Luma([av.max(bv)]));
        }
    }
    out
}

fn resize_gray_bilinear(img: &GrayImage, dst_w: u32, dst_h: u32) -> Result<GrayImage, CoreError> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(CoreError::InvalidInput(
            "Gray image dimensions must be > 0".to_string(),
        ));
    }
    let src = Image::from_vec_u8(w, h, img.as_raw().clone(), PixelType::U8)
        .map_err(|e| CoreError::InvalidInput(format!("gray resize src error: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("gray resize error: {e}")))?;
    GrayImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build resized GrayImage".to_string()))
}

// ComicTextDetector uses RGB /255 and its `seg` output [1,1,1024,1024], clamped to [0, 1] -> 0..=255.
fn detect_text_prob_map(session: &mut Session, img: &RgbImage) -> Result<GrayImage, CoreError> {
    let (w, h) = img.dimensions();
    let side = 1024u32;
    let scale = side as f32 / w.max(h) as f32;
    let (rw, rh) = (
        ((w as f32 * scale).round() as u32).clamp(1, side),
        ((h as f32 * scale).round() as u32).clamp(1, side),
    );
    let resized = resize_rgb(img, rw, rh, ResizeAlg::Convolution(FilterType::Bilinear))?;
    let mut x = Array4::<f32>::zeros((1, 3, 1024, 1024));
    for (u, v, p) in resized.enumerate_pixels() {
        for c in 0..3 {
            x[[0, c, v as usize, u as usize]] = p[c] as f32 / 255.0;
        }
    }
    let input = Tensor::from_array(x).map_err(|e| CoreError::Ort(e.to_string()))?;
    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| CoreError::Ort(e.to_string()))?;
    let (shape, data) = outputs
        .get("seg")
        .ok_or_else(|| CoreError::Ort("CTD missing seg".into()))?
        .try_extract_tensor::<f32>()
        .map_err(|e| CoreError::Ort(e.to_string()))?;
    if shape.as_ref() != [1, 1, 1024, 1024] || data.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::Ort("CTD invalid segmentation output".into()));
    }
    let mask = GrayImage::from_fn(rw, rh, |px, py| {
        let p = data[(py * side + px) as usize].clamp(0.0, 1.0);
        Luma([(p * 255.0).round() as u8])
    });
    resize_gray_bilinear(&mask, w, h)
}

fn tiled_inference_prob<F>(
    img: &RgbImage,
    tile_size: u32,
    tile_overlap: u32,
    mut predict_tile: F,
) -> Result<GrayImage, CoreError>
where
    F: FnMut(&RgbImage) -> Result<GrayImage, CoreError>,
{
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Ok(GrayImage::new(w, h));
    }
    let tile_w = tile_size.max(64).min(w);
    let tile_h = tile_size.max(64).min(h);
    let overlap = tile_overlap.min(tile_w / 2).min(tile_h / 2);
    let stride_x = (tile_w.saturating_sub(overlap)).max(1);
    let stride_y = (tile_h.saturating_sub(overlap)).max(1);

    let mut xs = Vec::new();
    let mut x = 0u32;
    loop {
        let start = if x + tile_w >= w { w.saturating_sub(tile_w) } else { x };
        if xs.last().copied() != Some(start) {
            xs.push(start);
        }
        if start + tile_w >= w {
            break;
        }
        x += stride_x;
    }
    let mut ys = Vec::new();
    let mut y = 0u32;
    loop {
        let start = if y + tile_h >= h { h.saturating_sub(tile_h) } else { y };
        if ys.last().copied() != Some(start) {
            ys.push(start);
        }
        if start + tile_h >= h {
            break;
        }
        y += stride_y;
    }

    let total_pixels = (w * h) as usize;
    let mut accum_val = vec![0.0f64; total_pixels];
    let mut accum_weight = vec![0.0f64; total_pixels];
    for &ty in &ys {
        for &tx in &xs {
            let cw = tile_w.min(w - tx);
            let ch = tile_h.min(h - ty);
            let tile = image::imageops::crop_imm(img, tx, ty, cw, ch).to_image();
            let pred = predict_tile(&tile)?;
            let has_left = tx > 0;
            let has_right = tx + cw < w;
            let has_top = ty > 0;
            let has_bottom = ty + ch < h;
            for py in 0..ch {
                let wy = if ch > 1 && overlap > 0 {
                    let top_w = if has_top { ((py as f64 + 1.0) / overlap as f64).min(1.0) } else { 1.0 };
                    let bot_w = if has_bottom { (((ch - 1 - py) as f64 + 1.0) / overlap as f64).min(1.0) } else { 1.0 };
                    top_w.min(bot_w)
                } else {
                    1.0
                };
                for px in 0..cw {
                    let wx = if cw > 1 && overlap > 0 {
                        let left_w = if has_left { ((px as f64 + 1.0) / overlap as f64).min(1.0) } else { 1.0 };
                        let right_w = if has_right { (((cw - 1 - px) as f64 + 1.0) / overlap as f64).min(1.0) } else { 1.0 };
                        left_w.min(right_w)
                    } else {
                        1.0
                    };
                    let weight = (wx * wy).max(1e-3);
                    let val = f64::from(pred.get_pixel(px, py)[0]);
                    let idx = ((ty + py) * w + (tx + px)) as usize;
                    accum_val[idx] += val * weight;
                    accum_weight[idx] += weight;
                }
            }
        }
    }
    let out_raw: Vec<u8> = (0..total_pixels)
        .into_par_iter()
        .map(|i| {
            if accum_weight[i] > 0.0 {
                (accum_val[i] / accum_weight[i]).round().clamp(0.0, 255.0) as u8
            } else {
                0u8
            }
        })
        .collect();
    GrayImage::from_raw(w, h, out_raw)
        .ok_or_else(|| CoreError::InvalidInput("failed to assemble tiled prob mask".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_live_ctd_onnx_dual_text_detection() {
        let Some(model_path) = crate::adapters::onnx::resolve_model_path("ctd.onnx", None) else {
            return;
        };
        let session = crate::ort_session::build_session(&model_path, false)
            .expect("load local ctd.onnx on CPU");
        let mut detector = ComicTextDetectorOnnx::new(Arc::new(Mutex::new(session)));

        let mut base = RgbImage::from_pixel(256, 256, Rgb([250, 250, 250]));
        let mut top = base.clone();
        for y in 80..140 {
            for x in 60..190 {
                if (x / 10 + y / 12) % 2 == 0 {
                    base.put_pixel(x, y, Rgb([15, 15, 15]));
                } else if y > 95 && y < 125 {
                    top.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }

        let cfg = RemakeConfig {
            tiled_inference: false,
            ..Default::default()
        };
        let dual = detector
            .predict_dual(&base, &top, &cfg)
            .expect("CTD dual text inference should succeed");

        assert_eq!(dual.base_text.dimensions(), (256, 256));
        assert_eq!(dual.top_text.dimensions(), (256, 256));
    }
}
