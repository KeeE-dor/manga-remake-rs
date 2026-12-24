use crate::config::RemakeConfig;
use crate::ort_session::CoreError;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, Luma, RgbImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

const NET_SIZE: u32 = 512;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub trait MaskPredictor {
    fn predict_mask(&mut self, img: &RgbImage, config: &RemakeConfig) -> Result<GrayImage, CoreError>;
}

pub struct ResNetUNetOnnx {
    pub session: Arc<Mutex<Session>>,
    pub threshold: f32,
}

impl ResNetUNetOnnx {
    pub fn new(session: Arc<Mutex<Session>>) -> Self {
        Self {
            session,
            threshold: 0.5,
        }
    }

    pub fn with_threshold(session: Arc<Mutex<Session>>, threshold: f32) -> Self {
        Self { session, threshold }
    }
}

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

fn resize_gray_nearest(img: &GrayImage, dst_w: u32, dst_h: u32) -> Result<GrayImage, CoreError> {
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
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Nearest);
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("gray resize error: {e}")))?;
    GrayImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build resized GrayImage".to_string()))
}

fn resize_with_pad_512(img: &RgbImage) -> Result<(RgbImage, u32, u32, u32, u32), CoreError> {
    let (w, h) = img.dimensions();
    let scale = (NET_SIZE as f32 / w.max(1) as f32).min(NET_SIZE as f32 / h.max(1) as f32);
    let new_w = ((w as f32 * scale).round() as u32).clamp(1, NET_SIZE);
    let new_h = ((h as f32 * scale).round() as u32).clamp(1, NET_SIZE);
    let resized = resize_rgb(img, new_w, new_h, ResizeAlg::Convolution(FilterType::Bilinear))?;

    let mut canvas = RgbImage::new(NET_SIZE, NET_SIZE);
    let pad_x = (NET_SIZE - new_w) / 2;
    let pad_y = (NET_SIZE - new_h) / 2;
    for y in 0..new_h {
        for x in 0..new_w {
            canvas.put_pixel(x + pad_x, y + pad_y, *resized.get_pixel(x, y));
        }
    }
    Ok((canvas, new_w, new_h, pad_x, pad_y))
}

fn run_unet_tile(
    session: &mut Session,
    tile: &RgbImage,
    threshold: f32,
) -> Result<GrayImage, CoreError> {
    let (padded, new_w, new_h, pad_x, pad_y) = resize_with_pad_512(tile)?;
    let plane = (NET_SIZE * NET_SIZE) as usize;
    let mut tensor_data = vec![0.0f32; 3 * plane];
    let raw = padded.as_raw();
    for i in 0..plane {
        let r = f32::from(raw[i * 3]) / 255.0;
        let g = f32::from(raw[i * 3 + 1]) / 255.0;
        let b = f32::from(raw[i * 3 + 2]) / 255.0;
        tensor_data[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        tensor_data[plane + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        tensor_data[2 * plane + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }

    let input_arr = Array4::from_shape_vec((1, 3, NET_SIZE as usize, NET_SIZE as usize), tensor_data)
        .map_err(|e| CoreError::Ort(format!("Failed to build UNet input: {e}")))?;
    let input_tensor = Tensor::from_array(input_arr)
        .map_err(|e| CoreError::Ort(format!("Failed to create UNet tensor: {e}")))?;

    let outputs = session
        .run(ort::inputs![input_tensor])
        .map_err(|e| CoreError::Ort(format!("UNet inference failed: {e}")))?;
    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| CoreError::Ort(format!("Failed to extract UNet mask: {e}")))?;

    let out_h = shape.iter().rev().nth(1).copied().unwrap_or(NET_SIZE as i64).max(1) as u32;
    let out_w = shape.iter().last().copied().unwrap_or(NET_SIZE as i64).max(1) as u32;
    let mut mask_net = GrayImage::new(out_w, out_h);
    for y in 0..out_h {
        for x in 0..out_w {
            let idx = (y * out_w + x) as usize;
            let prob = if idx < data.len() { data[idx] } else { 0.0 };
            let val = if prob >= threshold { 255u8 } else { 0u8 };
            mask_net.put_pixel(x, y, Luma([val]));
        }
    }

    let mask_512 = if (out_w, out_h) != (NET_SIZE, NET_SIZE) {
        resize_gray_nearest(&mask_net, NET_SIZE, NET_SIZE)?
    } else {
        mask_net
    };

    let crop_x = pad_x.min(NET_SIZE.saturating_sub(1));
    let crop_y = pad_y.min(NET_SIZE.saturating_sub(1));
    let crop_w = new_w.min(NET_SIZE - crop_x).max(1);
    let crop_h = new_h.min(NET_SIZE - crop_y).max(1);
    let cropped = image::imageops::crop_imm(&mask_512, crop_x, crop_y, crop_w, crop_h).to_image();

    let (orig_w, orig_h) = tile.dimensions();
    resize_gray_nearest(&cropped, orig_w, orig_h)
}

impl MaskPredictor for ResNetUNetOnnx {
    fn predict_mask(&mut self, img: &RgbImage, config: &RemakeConfig) -> Result<GrayImage, CoreError> {
        let mut session = self
            .session
            .lock()
            .map_err(|e| CoreError::Ort(format!("Failed to lock UNet session: {e}")))?;
        if config.tiled_inference {
            tiled_inference(img, config.tile_size, config.tile_overlap, |tile| {
                run_unet_tile(&mut session, tile, self.threshold)
            })
        } else {
            run_unet_tile(&mut session, img, self.threshold)
        }
    }
}

#[derive(Debug, Clone)]
pub struct DualTextMasks {
    pub base_text: GrayImage,
    pub top_text: GrayImage,
    pub union_text: GrayImage,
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
        if config.koharu_layout && img.width().max(img.height()) > 1024 {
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
    /// maps and their pixel-wise union (`max(base_text, top_text)`).
    pub fn predict_dual(
        &mut self,
        base: &RgbImage,
        aligned_top: &RgbImage,
        config: &RemakeConfig,
    ) -> Result<DualTextMasks, CoreError> {
        let base_text = self.predict_prob_map(base, config)?;
        let top_text = self.predict_prob_map(aligned_top, config)?;
        let union_text = union_gray_masks(&base_text, &top_text);
        Ok(DualTextMasks {
            base_text,
            top_text,
            union_text,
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

// ComicTextDetector uses RGB /255 and its second output (seg), not the YOLO block tensor.
fn detect_text(session:&mut Session,img:&RgbImage,threshold:f32)->Result<GrayImage,CoreError>{
    let (w,h)=img.dimensions();
    let side=1024u32;
    let scale=side as f32/w.max(h) as f32;
    let (rw,rh)=(((w as f32*scale).round() as u32).clamp(1,side),((h as f32*scale).round() as u32).clamp(1,side));
    let resized=resize_rgb(img,rw,rh,ResizeAlg::Convolution(FilterType::Bilinear))?;
    let mut x=Array4::<f32>::zeros((1,3,1024,1024));
    for (u,v,p) in resized.enumerate_pixels(){
        for c in 0..3{x[[0,c,v as usize,u as usize]]=p[c] as f32/255.;}
    }
    let input=Tensor::from_array(x).map_err(|e|CoreError::Ort(e.to_string()))?;
    let outputs=session.run(ort::inputs![input]).map_err(|e|CoreError::Ort(e.to_string()))?;
    let (shape,data)=outputs.get("seg").ok_or_else(||CoreError::Ort("CTD missing seg".into()))?
        .try_extract_tensor::<f32>().map_err(|e|CoreError::Ort(e.to_string()))?;
    if shape.as_ref()!=[1,1,1024,1024] || data.iter().any(|v| !v.is_finite()){
        return Err(CoreError::Ort("CTD invalid segmentation output".into()));
    }
    let mask=GrayImage::from_fn(rw,rh,|x,y|Luma([if data[(y*side+x) as usize].clamp(0.0,1.0)>=threshold{255}else{0}]));
    resize_gray_nearest(&mask,w,h)
}

impl MaskPredictor for ComicTextDetectorOnnx {
    fn predict_mask(&mut self, img: &RgbImage, config: &RemakeConfig) -> Result<GrayImage, CoreError> {
        let mut session = self
            .session
            .lock()
            .map_err(|e| CoreError::Ort(format!("Failed to lock detector session: {e}")))?;
        if config.tiled_inference {
            tiled_inference(img, config.tile_size, config.tile_overlap, |tile| {
                detect_text(&mut session, tile, self.threshold)
            })
        } else {
            detect_text(&mut session, img, self.threshold)
        }
    }
}

/// Sliding-window tiled inference with linear feathering weights for seamless stitching.
pub fn tiled_inference<F>(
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
        let start = if x + tile_w >= w {
            w.saturating_sub(tile_w)
        } else {
            x
        };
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
        let start = if y + tile_h >= h {
            h.saturating_sub(tile_h)
        } else {
            y
        };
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

            let has_left_neighbor = tx > 0;
            let has_right_neighbor = tx + cw < w;
            let has_top_neighbor = ty > 0;
            let has_bottom_neighbor = ty + ch < h;

            for py in 0..ch {
                let wy = if ch > 1 && overlap > 0 {
                    let top_w = if has_top_neighbor {
                        ((py as f64 + 1.0) / overlap as f64).min(1.0)
                    } else {
                        1.0
                    };
                    let bot_w = if has_bottom_neighbor {
                        (((ch - 1 - py) as f64 + 1.0) / overlap as f64).min(1.0)
                    } else {
                        1.0
                    };
                    top_w.min(bot_w)
                } else {
                    1.0
                };
                for px in 0..cw {
                    let wx = if cw > 1 && overlap > 0 {
                        let left_w = if has_left_neighbor {
                            ((px as f64 + 1.0) / overlap as f64).min(1.0)
                        } else {
                            1.0
                        };
                        let right_w = if has_right_neighbor {
                            (((cw - 1 - px) as f64 + 1.0) / overlap as f64).min(1.0)
                        } else {
                            1.0
                        };
                        left_w.min(right_w)
                    } else {
                        1.0
                    };
                    let weight = (wx * wy).max(1e-3);
                    let val = f64::from(pred.get_pixel(px, py)[0]) / 255.0;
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
            let norm = if accum_weight[i] > 0.0 {
                accum_val[i] / accum_weight[i]
            } else {
                0.0
            };
            if norm >= 0.5 {
                255u8
            } else {
                0u8
            }
        })
        .collect();

    GrayImage::from_raw(w, h, out_raw)
        .ok_or_else(|| CoreError::InvalidInput("failed to assemble tiled mask".to_string()))
}

fn luma_f32(p: &image::Rgb<u8>) -> f32 {
    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
}

fn classify_white_bubble_components(
    raw: &RgbImage,
    raw_mask: &GrayImage,
) -> (image::ImageBuffer<Luma<u32>, Vec<u32>>, Vec<bool>) {
    let (w, h) = raw_mask.dimensions();
    let labels = connected_components(raw_mask, Connectivity::Eight, image::Luma([0u8]));
    let mut max_label = 0u32;
    for &lbl in labels.iter() {
        if lbl > max_label {
            max_label = lbl;
        }
    }

    let mut bounds: Vec<(u32, u32, u32, u32)> = vec![(w, h, 0, 0); (max_label + 1) as usize];
    for y in 0..h {
        for x in 0..w {
            let lbl = labels.get_pixel(x, y)[0];
            if lbl == 0 {
                continue;
            }
            let b = &mut bounds[lbl as usize];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
        }
    }

    let mut component_is_white_bubble = vec![true; (max_label + 1) as usize];
    for lbl in 1..=max_label {
        let (x0, y0, x1, y1) = bounds[lbl as usize];
        if x0 > x1 || y0 > y1 {
            continue;
        }
        let bx0 = x0.saturating_sub(2);
        let by0 = y0.saturating_sub(2);
        let bx1 = (x1 + 2).min(w.saturating_sub(1));
        let by1 = (y1 + 2).min(h.saturating_sub(1));

        let mut ring_lumas = Vec::new();
        for y in by0..=by1 {
            for x in bx0..=bx1 {
                let in_ring = x < x0 || x > x1 || y < y0 || y > y1;
                if in_ring && x < raw.width() && y < raw.height() {
                    ring_lumas.push(luma_f32(raw.get_pixel(x, y)));
                }
            }
        }

        if ring_lumas.is_empty() {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if labels.get_pixel(x, y)[0] == lbl && x < raw.width() && y < raw.height() {
                        ring_lumas.push(luma_f32(raw.get_pixel(x, y)));
                    }
                }
            }
        }

        if !ring_lumas.is_empty() {
            let mean = ring_lumas.iter().sum::<f32>() / ring_lumas.len() as f32;
            let var = ring_lumas
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f32>()
                / ring_lumas.len() as f32;
            component_is_white_bubble[lbl as usize] = mean > 230.0 && var < 400.0;
        }
    }

    (labels, component_is_white_bubble)
}

/// Fuses dual CTD text probability maps, UNet bubble prior mask, fine-grained change support,
/// and optional `extra_ink` into a unified text-replacement mask (`0..=255`).
pub fn fuse_hybrid_text_bubble_mask(
    base: &RgbImage,
    _top: &RgbImage,
    base_text: Option<&GrayImage>,
    top_text: Option<&GrayImage>,
    bubble_mask: Option<&GrayImage>,
    change_support: &GrayImage,
    extra_ink: Option<&GrayImage>,
) -> GrayImage {
    let (w, h) = base.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }

    let text_union: Option<GrayImage> = match (base_text, top_text) {
        (Some(bt), Some(tt)) => Some(union_gray_masks(bt, tt)),
        (Some(bt), None) => Some(bt.clone()),
        (None, Some(tt)) => Some(tt.clone()),
        (None, None) => None,
    };

    let dilated_text = text_union.as_ref().map(|tu| {
        let bin=GrayImage::from_fn(w,h,|x,y|Luma([if tu.get_pixel_checked(x,y).is_some_and(|p|p[0]>=80){255}else{0}]));
        imageproc::morphology::dilate(&bin, imageproc::distance_transform::Norm::LInf, 3)
    });

    let white_bubble_info = bubble_mask.map(|bm| classify_white_bubble_components(base, bm));

    let mut out = GrayImage::new(w, h);
    let text_thresh: u8 = 80;
    let change_thresh_outside: u8 = 45;
    let change_thresh_inside_white: u8 = 90;

    for y in 0..h {
        for x in 0..w {
            let cs = if x < change_support.width() && y < change_support.height() {
                change_support.get_pixel(x, y)[0]
            } else {
                0
            };

            let in_white_bubble = if let Some((ref labels, ref is_white)) = white_bubble_info {
                let lbl = if x < labels.width() && y < labels.height() {
                    labels.get_pixel(x, y)[0]
                } else {
                    0
                };
                lbl > 0 && is_white[lbl as usize]
            } else {
                false
            };

            let mut keep = false;
            if in_white_bubble {
                if let Some(ref dt) = dilated_text {
                    let dt_val = if x < dt.width() && y < dt.height() {
                        dt.get_pixel(x, y)[0]
                    } else {
                        0
                    };
                    if dt_val >= text_thresh || cs >= change_thresh_inside_white {
                        keep = true;
                    }
                } else {
                    keep = true;
                }
            } else if let Some(ref tu) = text_union {
                let t_val = if x < tu.width() && y < tu.height() {
                    tu.get_pixel(x, y)[0]
                } else {
                    0
                };
                if t_val >= text_thresh && change_support.width() > 0 && change_support.height() > 0 {
                    let y0 = y.saturating_sub(3);
                    let y1 = (y + 3).min(change_support.height().saturating_sub(1));
                    let x0 = x.saturating_sub(3);
                    let x1 = (x + 3).min(change_support.width().saturating_sub(1));
                    let mut supported = false;
                    'win: for ny in y0..=y1 {
                        for nx in x0..=x1 {
                            if change_support.get_pixel(nx, ny)[0] >= change_thresh_outside {
                                supported = true;
                                break 'win;
                            }
                        }
                    }
                    if supported {
                        keep = true;
                    }
                }
            }

            if keep {
                out.put_pixel(x, y, Luma([255]));
            }
        }
    }

    if let Some(extra) = extra_ink {
        for y in 0..h.min(extra.height()) {
            for x in 0..w.min(extra.width()) {
                let ev = extra.get_pixel(x, y)[0];
                if ev > 0 {
                    let cur = out.get_pixel(x, y)[0];
                    out.put_pixel(x, y, Luma([cur.max(ev)]));
                }
            }
        }
    }

    let mut cleaned = out.clone();
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if out.get_pixel(x, y)[0] == 0 {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut has_neighbor = false;
            'nb: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if nx == x && ny == y {
                        continue;
                    }
                    if out.get_pixel(nx, ny)[0] > 0 {
                        has_neighbor = true;
                        break 'nb;
                    }
                }
            }
            if !has_neighbor {
                cleaned.put_pixel(x, y, Luma([0]));
            }
        }
    }

    cleaned
}

/// Extracts foreground text alpha for non-white / complex backgrounds while keeping white
/// speech bubbles at full 1.0 weight.
pub fn extract_non_white_text_alpha(
    raw: &RgbImage,
    aligned_top: &RgbImage,
    raw_mask: &GrayImage,
) -> Vec<f32> {
    let (w, h) = raw_mask.dimensions();
    let total = (w * h) as usize;
    if total == 0 {
        return Vec::new();
    }

    let labels = connected_components(raw_mask, Connectivity::Eight, image::Luma([0u8]));
    let mut max_label = 0u32;
    for &lbl in labels.iter() {
        if lbl > max_label {
            max_label = lbl;
        }
    }

    let mut bounds: Vec<(u32, u32, u32, u32)> = vec![(w, h, 0, 0); (max_label + 1) as usize];
    for y in 0..h {
        for x in 0..w {
            let lbl = labels.get_pixel(x, y)[0];
            if lbl == 0 {
                continue;
            }
            let b = &mut bounds[lbl as usize];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
        }
    }

    let mut component_is_white_bubble = vec![true; (max_label + 1) as usize];
    for lbl in 1..=max_label {
        let (x0, y0, x1, y1) = bounds[lbl as usize];
        if x0 > x1 || y0 > y1 {
            continue;
        }
        let bx0 = x0.saturating_sub(2);
        let by0 = y0.saturating_sub(2);
        let bx1 = (x1 + 2).min(w.saturating_sub(1));
        let by1 = (y1 + 2).min(h.saturating_sub(1));

        let mut ring_lumas = Vec::new();
        for y in by0..=by1 {
            for x in bx0..=bx1 {
                let in_ring = x < x0 || x > x1 || y < y0 || y > y1;
                if in_ring && x < raw.width() && y < raw.height() {
                    ring_lumas.push(luma_f32(raw.get_pixel(x, y)));
                }
            }
        }

        if ring_lumas.is_empty() {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if labels.get_pixel(x, y)[0] == lbl && x < raw.width() && y < raw.height() {
                        ring_lumas.push(luma_f32(raw.get_pixel(x, y)));
                    }
                }
            }
        }

        if !ring_lumas.is_empty() {
            let mean = ring_lumas.iter().sum::<f32>() / ring_lumas.len() as f32;
            let var = ring_lumas
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f32>()
                / ring_lumas.len() as f32;
            component_is_white_bubble[lbl as usize] = mean > 230.0 && var < 400.0;
        }
    }

    let mut alpha = vec![0.0f32; total];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let lbl = labels.get_pixel(x, y)[0];
            if lbl == 0 {
                continue;
            }
            if component_is_white_bubble[lbl as usize] {
                alpha[idx] = 1.0;
                continue;
            }

            let raw_l = if x < raw.width() && y < raw.height() {
                luma_f32(raw.get_pixel(x, y))
            } else {
                255.0
            };
            let top_l = if x < aligned_top.width() && y < aligned_top.height() {
                luma_f32(aligned_top.get_pixel(x, y))
            } else {
                raw_l
            };

            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -3i32..=3 {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -3i32..=3 {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    if nx < raw.width() as i32 && ny < raw.height() as i32 {
                        sum += luma_f32(raw.get_pixel(nx as u32, ny as u32));
                        cnt += 1.0;
                    }
                }
            }
            let local_mean = if cnt > 0.0 { sum / cnt } else { raw_l };
            let adaptive_diff = (local_mean - raw_l).max(0.0) / 80.0;
            let cross_diff = (raw_l - top_l).abs() / 100.0;
            // Suppress low-contrast screentone background noise while keeping high-contrast text strokes.
            let combined = if adaptive_diff < 0.25 && cross_diff < 0.25 {
                0.0
            } else {
                (adaptive_diff * 0.65 + cross_diff * 0.55).clamp(0.0, 1.0)
            };
            alpha[idx] = if combined > 0.35 { combined } else { 0.0 };
        }
    }

    alpha
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_tiled_inference_seamless_stitching() {
        let mut img = RgbImage::from_pixel(128, 96, Rgb([20, 20, 20]));
        for y in 24..72 {
            for x in 32..96 {
                img.put_pixel(x, y, Rgb([240, 240, 240]));
            }
        }
        let mask = tiled_inference(&img, 64, 16, |tile| {
            let (tw, th) = tile.dimensions();
            let mut m = GrayImage::new(tw, th);
            for y in 0..th {
                for x in 0..tw {
                    let px = tile.get_pixel(x, y);
                    let lum = (px[0] as u16 + px[1] as u16 + px[2] as u16) / 3;
                    m.put_pixel(x, y, Luma([if lum > 128 { 255 } else { 0 }]));
                }
            }
            Ok(m)
        })
        .expect("tiled inference ok");

        assert_eq!(mask.dimensions(), (128, 96));
        assert_eq!(mask.get_pixel(64, 48)[0], 255);
        assert_eq!(mask.get_pixel(2, 2)[0], 0);
    }

    #[test]
    fn test_extract_non_white_text_alpha_white_vs_screentone() {
        let (w, h) = (128, 64);
        let mut raw = RgbImage::from_pixel(w, h, Rgb([245, 245, 245]));
        let mut aligned_top = RgbImage::from_pixel(w, h, Rgb([245, 245, 245]));
        let mut mask = GrayImage::new(w, h);

        for y in 14..46 {
            for x in 10..46 {
                mask.put_pixel(x, y, Luma([255]));
                raw.put_pixel(x, y, Rgb([250, 250, 250]));
                aligned_top.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        for y in 24..36 {
            for x in 20..36 {
                raw.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }

        for y in 10..50 {
            for x in 68..120 {
                let tone = if (x + y) % 2 == 0 { 130 } else { 190 };
                raw.put_pixel(x, y, Rgb([tone, tone, tone]));
                aligned_top.put_pixel(x, y, Rgb([tone, tone, tone]));
            }
        }
        for y in 14..46 {
            for x in 72..116 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        for y in 22..38 {
            for x in 84..104 {
                raw.put_pixel(x, y, Rgb([10, 10, 10]));
                aligned_top.put_pixel(x, y, Rgb([220, 220, 220]));
            }
        }

        let alpha = extract_non_white_text_alpha(&raw, &aligned_top, &mask);
        assert_eq!(alpha.len(), (w * h) as usize);

        assert!((alpha[(16 * w + 12) as usize] - 1.0).abs() < 1e-6);

        let tone_bg_alpha = alpha[(16 * w + 74) as usize];
        let text_alpha = alpha[(28 * w + 92) as usize];
        assert!(tone_bg_alpha < 0.2, "tone_bg_alpha={tone_bg_alpha}");
        assert!(text_alpha > 0.6, "text_alpha={text_alpha}");
    }

    #[test]
    fn test_hybrid_mask_covers_bubble_and_outside_text_while_skipping_unchanged_sfx() {
        let (w, h) = (180, 100);
        let mut base = RgbImage::from_pixel(w, h, Rgb([245, 245, 245]));
        let mut top = base.clone();
        let mut bubble_mask = GrayImage::new(w, h);
        let mut base_text = GrayImage::new(w, h);
        let mut top_text = GrayImage::new(w, h);

        // (a) White bubble with changed text
        for y in 12..56 {
            for x in 10..60 {
                bubble_mask.put_pixel(x, y, Luma([255]));
                base.put_pixel(x, y, Rgb([252, 252, 252]));
                top.put_pixel(x, y, Rgb([252, 252, 252]));
            }
        }
        for y in 26..42 {
            for x in 22..44 {
                base.put_pixel(x, y, Rgb([15, 15, 15]));
                base_text.put_pixel(x, y, Luma([220]));
            }
            for x in 28..48 {
                top.put_pixel(x, y, Rgb([15, 15, 15]));
                top_text.put_pixel(x, y, Luma([220]));
            }
        }

        // (b) Outside narration text with actual change
        for y in 20..50 {
            for x in 78..112 {
                base.put_pixel(x, y, Rgb([150, 150, 150]));
                top.put_pixel(x, y, Rgb([150, 150, 150]));
            }
        }
        for y in 28..42 {
            for x in 86..102 {
                base.put_pixel(x, y, Rgb([10, 10, 10]));
                top.put_pixel(x, y, Rgb([240, 240, 240]));
                base_text.put_pixel(x, y, Luma([230]));
                top_text.put_pixel(x, y, Luma([200]));
            }
        }

        // (c) Outside unchanged SFX: CTD flags text, but base and top are identical
        for y in 20..50 {
            for x in 128..166 {
                base.put_pixel(x, y, Rgb([180, 180, 180]));
                top.put_pixel(x, y, Rgb([180, 180, 180]));
            }
        }
        for y in 28..42 {
            for x in 138..156 {
                base.put_pixel(x, y, Rgb([10, 10, 10]));
                top.put_pixel(x, y, Rgb([10, 10, 10]));
                base_text.put_pixel(x, y, Luma([240]));
            }
        }

        let change_support = crate::registration::text_change_support(&base, &top);
        let fused = fuse_hybrid_text_bubble_mask(
            &base,
            &top,
            Some(&base_text),
            Some(&top_text),
            Some(&bubble_mask),
            &change_support,
            None,
        );

        let coverage = |x0: u32, y0: u32, x1: u32, y1: u32| -> f32 {
            let mut hit = 0u32;
            let mut total = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    total += 1;
                    if fused.get_pixel(x, y)[0] > 128 {
                        hit += 1;
                    }
                }
            }
            hit as f32 / total.max(1) as f32
        };

        let bubble_cov = coverage(22, 26, 48, 42);
        let narration_cov = coverage(86, 28, 102, 42);
        let unchanged_sfx_cov = coverage(138, 28, 156, 42);

        assert!(bubble_cov > 0.85, "bubble_cov={bubble_cov}");
        assert!(narration_cov > 0.85, "narration_cov={narration_cov}");
        assert!(unchanged_sfx_cov < 0.05, "unchanged_sfx_cov={unchanged_sfx_cov}");
    }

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

        let mut cfg = RemakeConfig::default();
        cfg.tiled_inference = false;
        let dual = detector
            .predict_dual(&base, &top, &cfg)
            .expect("CTD dual text inference should succeed");

        assert_eq!(dual.base_text.dimensions(), (256, 256));
        assert_eq!(dual.top_text.dimensions(), (256, 256));
        assert_eq!(dual.union_text.dimensions(), (256, 256));
        assert!(dual
            .union_text
            .pixels()
            .zip(dual.base_text.pixels().zip(dual.top_text.pixels()))
            .all(|(u, (b, t))| u[0] == b[0].max(t[0])));
    }
}
