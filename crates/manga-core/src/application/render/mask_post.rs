use crate::domain::{ids, ConfigV2, PipelineStage, StageReport};
use crate::filters::contract_and_feather_mask;
use crate::segment::extract_non_white_text_alpha;
use image::{GrayImage, RgbImage};

use super::{alpha_vec_to_gray, append_detail};

#[allow(clippy::too_many_arguments)]
pub(super) fn postprocess_mask_stage(
    base: &RgbImage,
    processed_top: &RgbImage,
    raw_mask_opt: Option<GrayImage>,
    extra_ink: Option<GrayImage>,
    cached_change_support: Option<GrayImage>,
    review_text: Option<&GrayImage>,
    effective_mask_mode: &str,
    effective_highres: bool,
    poor_alignment: bool,
    config: &ConfigV2,
    reports: &mut [StageReport],
) -> Option<GrayImage> {
    let mut final_mask: Option<GrayImage> = match effective_mask_mode {
        ids::MASK_BLANK_PROJECT => raw_mask_opt,
        ids::MASK_FULL_TOP => None,
        _ => match raw_mask_opt {
            Some(raw_mask) => {
                if effective_mask_mode == ids::MASK_COMIC_TEXT_DETECTOR
                    || effective_mask_mode == ids::MASK_HYBRID_TEXT_BUBBLE
                {
                    Some(raw_mask)
                } else if config.mask.extract_non_white_text_alpha {
                    let alpha = extract_non_white_text_alpha(base, processed_top, &raw_mask);
                    // Keep detected bubbles if contrast filtering erased every stroke.
                    if alpha.iter().all(|&a| a == 0.0) {
                        Some(raw_mask)
                    } else {
                        Some(alpha_vec_to_gray(
                            &alpha,
                            raw_mask.width(),
                            raw_mask.height(),
                        ))
                    }
                } else {
                    Some(raw_mask)
                }
            }
            None => None,
        },
    };

    if effective_mask_mode != ids::MASK_HYBRID_TEXT_BUBBLE {
        if let (Some(mask), Some(extra)) = (&mut final_mask, extra_ink) {
            for (dst, src) in mask.iter_mut().zip(extra.iter()) {
                *dst = (*dst).max(*src);
            }
        }
    }

    if matches!(
        effective_mask_mode,
        ids::MASK_BUBBLE_UNET | ids::MASK_COMIC_TEXT_DETECTOR | ids::MASK_HYBRID_TEXT_BUBBLE
    ) && config.mask.preserve_bubble_border
        && !poor_alignment
        && review_text.is_none()
    {
        if let Some(mask) = final_mask.as_mut() {
            let had_foreground = mask.as_raw().iter().any(|&v| v > 0);
            if had_foreground {
                let computed_cs;
                let cs_ref = match cached_change_support.as_ref() {
                    Some(cs) => cs,
                    None => {
                        computed_cs = crate::registration::text_change_support(base, processed_top);
                        &computed_cs
                    }
                };
                let refined = crate::mask_refine::preserve_shared_lineart_and_borders(
                    base,
                    processed_top,
                    mask,
                    Some(cs_ref),
                );
                let refined_non_empty = refined.as_raw().iter().any(|&v| v > 0);
                let seg_report = reports
                    .iter_mut()
                    .rev()
                    .find(|r| r.stage == PipelineStage::Segment);
                if refined_non_empty {
                    *mask = refined;
                    if let Some(report) = seg_report {
                        append_detail(&mut report.details, "border_lineart_protected");
                    }
                } else if let Some(report) = seg_report {
                    report
                        .warning_codes
                        .push("mask.border_protect_empty_fallback".to_string());
                    append_detail(&mut report.details, "border_lineart_fallback");
                }
            }
        }
    }

    if let Some(mask) = final_mask {
        if effective_mask_mode != ids::MASK_BLANK_PROJECT
            && !effective_highres
            && (config.mask.selection_contract > 0 || config.mask.selection_feather > 0.0)
        {
            let alpha = contract_and_feather_mask(
                &mask,
                config.mask.selection_contract,
                config.mask.selection_feather,
            );
            final_mask = Some(alpha_vec_to_gray(&alpha, mask.width(), mask.height()));
        } else {
            final_mask = Some(mask);
        }
    }

    if let Some(mask) = final_mask.as_mut() {
        if effective_highres || review_text.is_some() {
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
