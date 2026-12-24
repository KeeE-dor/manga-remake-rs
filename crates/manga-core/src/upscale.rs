use crate::ort_session::CoreError;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, RgbImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

const MAX_ROI_TILE: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoiRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl RoiRect {
    fn overlaps_or_near(&self, other: &Self, gap: u32) -> bool {
        let ax0 = self.x0.saturating_sub(gap);
        let ay0 = self.y0.saturating_sub(gap);
        let ax1 = self.x1.saturating_add(gap);
        let ay1 = self.y1.saturating_add(gap);
        !(other.x1 < ax0 || other.x0 > ax1 || other.y1 < ay0 || other.y0 > ay1)
    }

    fn merge(&mut self, other: &Self) {
        self.x0 = self.x0.min(other.x0);
        self.y0 = self.y0.min(other.y0);
        self.x1 = self.x1.max(other.x1);
        self.y1 = self.y1.max(other.y1);
    }
}

pub fn collect_merged_rois(
    mask: &GrayImage,
    width: u32,
    height: u32,
    padding: u32,
) -> Vec<RoiRect> {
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

    let (mw, mh) = mask.dimensions();
    let mut boxes: Vec<Option<RoiRect>> = vec![None; (max_label + 1) as usize];
    for y in 0..mh.min(height) {
        for x in 0..mw.min(width) {
            let lbl = labels.get_pixel(x, y)[0];
            if lbl == 0 {
                continue;
            }
            let x0 = x.saturating_sub(padding);
            let y0 = y.saturating_sub(padding);
            let x1 = (x + padding).min(width.saturating_sub(1));
            let y1 = (y + padding).min(height.saturating_sub(1));
            match &mut boxes[lbl as usize] {
                Some(rect) => {
                    rect.x0 = rect.x0.min(x0);
                    rect.y0 = rect.y0.min(y0);
                    rect.x1 = rect.x1.max(x1);
                    rect.y1 = rect.y1.max(y1);
                }
                None => {
                    boxes[lbl as usize] = Some(RoiRect { x0, y0, x1, y1 });
                }
            }
        }
    }

    let mut rects: Vec<RoiRect> = boxes.into_iter().flatten().collect();
    let mut merged = true;
    while merged {
        merged = false;
        let mut out: Vec<RoiRect> = Vec::new();
        for rect in rects {
            if let Some(existing) = out.iter_mut().find(|r| r.overlaps_or_near(&rect, 4)) {
                existing.merge(&rect);
                merged = true;
            } else {
                out.push(rect);
            }
        }
        rects = out;
    }
    rects
}

fn resize_rgb_lanczos(img: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, CoreError> {
    let (w, h) = img.dimensions();
    if w == dst_w && h == dst_h {
        return Ok(img.clone());
    }
    let src = Image::from_vec_u8(w, h, img.as_raw().clone(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("lanczos src error: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("lanczos resize error: {e}")))?;
    RgbImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build lanczos RgbImage".to_string()))
}

fn run_mangajanai_roi(
    crop: &RgbImage,
    upscale_session: &mut Session,
) -> Result<RgbImage, CoreError> {
    let (cw, ch) = crop.dimensions();
    let plane = (cw * ch) as usize;
    let mut tensor_data = vec![0.0f32; 3 * plane];
    let raw = crop.as_raw();
    for i in 0..plane {
        tensor_data[i] = f32::from(raw[i * 3]) / 255.0;
        tensor_data[plane + i] = f32::from(raw[i * 3 + 1]) / 255.0;
        tensor_data[2 * plane + i] = f32::from(raw[i * 3 + 2]) / 255.0;
    }

    let input_arr = Array4::from_shape_vec((1, 3, ch as usize, cw as usize), tensor_data)
        .map_err(|e| CoreError::Ort(format!("Failed to build MangaJaNai input: {e}")))?;
    let input_tensor = Tensor::from_array(input_arr)
        .map_err(|e| CoreError::Ort(format!("Failed to create MangaJaNai tensor: {e}")))?;

    let outputs = upscale_session
        .run(ort::inputs![input_tensor])
        .map_err(|e| CoreError::Ort(format!("MangaJaNai inference failed: {e}")))?;
    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| CoreError::Ort(format!("Failed to extract MangaJaNai output: {e}")))?;

    if shape.as_ref() != [1, 3, 2 * ch as i64, 2 * cw as i64] || data.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::Ort(format!("MangaJaNai 输出无效 {shape:?}")));
    }
    let out_h = shape
        .iter()
        .rev()
        .nth(1)
        .copied()
        .unwrap_or(ch as i64)
        .max(1) as u32;
    let out_w = shape.iter().last().copied().unwrap_or(cw as i64).max(1) as u32;
    let out_plane = (out_w * out_h) as usize;
    let mut out_raw = vec![0u8; out_plane * 3];
    for i in 0..out_plane {
        let r = data.get(i).copied().unwrap_or(0.0);
        let g = data.get(out_plane + i).copied().unwrap_or(0.0);
        let b = data.get(2 * out_plane + i).copied().unwrap_or(0.0);
        out_raw[i * 3] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
        out_raw[i * 3 + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
        out_raw[i * 3 + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    RgbImage::from_raw(out_w, out_h, out_raw)
        .ok_or_else(|| CoreError::InvalidInput("failed to build upscaled ROI image".to_string()))
}

pub fn upscale_bubble_rois(
    aligned_top: &RgbImage,
    mask: &GrayImage,
    upscale_session: &mut Session,
    padding: u32,
) -> Result<RgbImage, CoreError> {
    let (w, h) = aligned_top.dimensions();
    if w == 0 || h == 0 {
        return Ok(aligned_top.clone());
    }

    let rois = collect_merged_rois(mask, w, h, padding);
    if rois.is_empty() {
        return Ok(aligned_top.clone());
    }

    let mut out = aligned_top.clone();
    for region in rois {
        for y0 in (region.y0..=region.y1).step_by(MAX_ROI_TILE as usize) {
            for x0 in (region.x0..=region.x1).step_by(MAX_ROI_TILE as usize) {
                let roi = RoiRect {
                    x0,
                    y0,
                    x1: (x0 + MAX_ROI_TILE - 1).min(region.x1),
                    y1: (y0 + MAX_ROI_TILE - 1).min(region.y1),
                };
                if !(roi.y0..=roi.y1).any(|v| (roi.x0..=roi.x1).any(|u| mask[(u, v)][0] > 0)) {
                    continue;
                }

                // Use context across tile boundaries. Write only the masked core back.
                let x0 = roi.x0.saturating_sub(12);
                let y0 = roi.y0.saturating_sub(12);
                let cw = (roi.x1 + 13).min(w) - x0;
                let ch = (roi.y1 + 13).min(h) - y0;
                let (iw, ih) = (cw.next_multiple_of(2).max(8), ch.next_multiple_of(2).max(8));
                let padded = RgbImage::from_fn(iw, ih, |x, y| {
                    aligned_top[(x0 + x.min(cw - 1), y0 + y.min(ch - 1))]
                });
                let upscaled = run_mangajanai_roi(&padded, upscale_session)?;
                let fitted = resize_rgb_lanczos(&upscaled, iw, ih)?;
                for y in roi.y0..=roi.y1 {
                    for x in roi.x0..=roi.x1 {
                        if mask[(x, y)][0] > 0 {
                            out[(x, y)] = fitted[(x - x0, y - y0)];
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}
