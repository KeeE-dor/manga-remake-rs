use crate::domain::{ids, ConfigV2, PipelineStage, StageReport};
use image::{GrayImage, RgbImage};

use super::append_detail;

pub(super) fn postprocess_mask_stage(
    base: &RgbImage,
    processed_top: &RgbImage,
    raw_mask_opt: Option<GrayImage>,
    review_text: Option<&GrayImage>,
    effective_mask_mode: &str,
    config: &ConfigV2,
    reports: &mut [StageReport],
) -> Option<GrayImage> {
    let mut final_mask = match effective_mask_mode {
        ids::MASK_BLANK_PROJECT => raw_mask_opt,
        ids::MASK_FULL_TOP => None,
        _ => raw_mask_opt,
    };

    if let Some(mask) = final_mask.as_mut() {
        if !matches!(
            effective_mask_mode,
            ids::MASK_BLANK_PROJECT | ids::MASK_FULL_TOP
        ) {
            for a in mask.iter_mut() {
                *a = if *a >= 128 { 255 } else { 0 };
            }
        }
        if let Some(text) = review_text {
            if config.mask.fill_anomaly_mask {
                let filled =
                    crate::overlay_quality::apply_anomaly_fill(base, processed_top, mask, text);
                if filled > 0 {
                    if let Some(report) = reports
                        .iter_mut()
                        .find(|r| r.stage == PipelineStage::Segment)
                    {
                        append_detail(&mut report.details, "anomaly_fill");
                    }
                }
            }
            if let Some(report) = reports
                .iter_mut()
                .find(|r| r.stage == PipelineStage::Segment)
            {
                report.warning_codes.extend(crate::overlay_quality::audit(
                    base,
                    processed_top,
                    mask,
                    text,
                ));
            }
        }
    }

    final_mask
}
