use crate::color::{align_image_color, is_gray_map};
use crate::domain::{ConfigV2, EngineError, ErrorCode, PageId, PipelineStage, StageReport};
use crate::filters::{apply_levels, surface_blur, usm_sharpen};
use crate::ports::RunContext;
use image::{GrayImage, Rgb, RgbImage};
use std::time::Instant;

pub(super) struct EnhanceStageOutput {
    pub processed_top: RgbImage,
    pub report: StageReport,
}

fn to_uniform_gray_rgb(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels() {
        let g = ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3) as u8;
        out.put_pixel(x, y, Rgb([g, g, g]));
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enhance_top_stage(
    upscale: &mut Option<ort::session::Session>,
    base: &RgbImage,
    mut processed_top: RgbImage,
    raw_mask_opt: Option<&GrayImage>,
    effective_highres: bool,
    page_id: &PageId,
    config: &ConfigV2,
    ctx: &RunContext,
) -> Result<EnhanceStageOutput, EngineError> {
    ctx.check_cancelled(PipelineStage::Enhance)?;
    let enhance_start = Instant::now();
    let mut enhance_warnings = Vec::new();
    let mut enhance_ops = Vec::new();

    if !effective_highres {
        if config.enhance.auto_gray && is_gray_map(base, 10.0) {
            processed_top = to_uniform_gray_rgb(&processed_top);
            enhance_ops.push("auto_gray");
            enhance_warnings.push("auto_gray_applied".to_string());
        }
        if config.enhance.auto_color {
            processed_top = align_image_color(&processed_top, base);
            enhance_ops.push("auto_color");
        }
        if config.enhance.blur_filter.radius > 0 {
            processed_top = surface_blur(
                &processed_top,
                config.enhance.blur_filter.radius,
                config.enhance.blur_filter.threshold,
            );
            enhance_ops.push("surface_blur");
        }
        if config.enhance.color_level.black > 0
            || config.enhance.color_level.white < 255
            || (config.enhance.color_level.gray - 1.0).abs() > 1e-4
        {
            processed_top = apply_levels(
                &processed_top,
                config.enhance.color_level.black,
                config.enhance.color_level.white,
                config.enhance.color_level.gray,
            );
            enhance_ops.push("levels");
        }
        if config.enhance.usm_filter.quantity > 0.0 {
            processed_top = usm_sharpen(
                &processed_top,
                config.enhance.usm_filter.quantity,
                config.enhance.usm_filter.radius,
                config.enhance.usm_filter.threshold,
            );
            enhance_ops.push("usm_sharpen");
        }
        if let (Some(session), Some(mask)) = (upscale.as_mut(), raw_mask_opt) {
            ctx.check_cancelled(PipelineStage::Enhance)?;
            processed_top = crate::upscale::upscale_bubble_rois(&processed_top, mask, session, 8)
                .map_err(|e| {
                    EngineError::new(PipelineStage::Enhance, ErrorCode::Other, e.to_string())
                })?;
            enhance_ops.push("mangajanai_2x");
        }
    }

    let enhance_alg = if enhance_ops.is_empty() {
        "none".to_string()
    } else {
        enhance_ops.join("+")
    };
    let report = StageReport {
        page_id: page_id.clone(),
        stage: PipelineStage::Enhance,
        requested_algorithm: enhance_alg.clone(),
        actual_algorithm: enhance_alg,
        device: "cpu".to_string(),
        elapsed_ms: enhance_start.elapsed().as_millis(),
        warning_codes: enhance_warnings,
        fallback_reason: None,
        align_metrics: None,
        alignment_metrics: None,
        details: None,
    };

    Ok(EnhanceStageOutput {
        processed_top,
        report,
    })
}
