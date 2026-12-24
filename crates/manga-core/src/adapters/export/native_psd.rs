use super::*;

fn verify_psd_structure_and_pixels(
    path: &Path,
    expected_base: &RgbImage,
    expected_top: &RgbImage,
    expected_mask: Option<&GrayImage>,
    review: bool,
    page_id: &PageId,
) -> Result<(), EngineError> {
    let bytes = fs::read(path).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("读回校验 PSD 失败 {}: {e}", path.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;

    let info = inspect_psd_bytes(&bytes).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!("PSD 结构自检失败: {e}"),
        )
        .with_page_id(page_id.clone())
    })?;

    let expected_dim = expected_base.dimensions();
    if (info.width, info.height) != expected_dim {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 尺寸不匹配: 实际 {}x{}, 期望 {}x{}",
                info.width, info.height, expected_dim.0, expected_dim.1
            ),
        )
        .with_page_id(page_id.clone()));
    }

    let expected_layers = if review { 5 } else { 2 };
    if info.layer_count != expected_layers as i16 || info.layers.len() != expected_layers {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 图层数不匹配: layer_count={}, parsed={}, 期望={expected_layers}",
                info.layer_count,
                info.layers.len()
            ),
        )
        .with_page_id(page_id.clone()));
    }

    // Layer 0: OriginalHD / Background
    let bg_layer = &info.layers[0];
    if !bg_layer.visible || bg_layer.channel_ids != [0, 1, 2] || bg_layer.rgb_image != *expected_base
    {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::Other,
            "PSD 底图（Layer 0）可见性、通道或像素校验失败",
        )
        .with_page_id(page_id.clone()));
    }

    if let Some(expected_m) = expected_mask {
        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        if names != ["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"] {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                format!("PSD 五层名称校验失败: {names:?}"),
            )
            .with_page_id(page_id.clone()));
        }

        // Layer 1: 汉化覆盖蒙版 (visible, opacity=0, grayscale RGB + -2 mask)
        let mask_layer = &info.layers[1];
        if !mask_layer.visible
            || mask_layer.opacity != 0
            || mask_layer.channel_ids != [0, 1, 2, -2]
            || !mask_layer.has_mask_data
            || mask_layer.mask_image.as_ref() != Some(expected_m)
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 汉化覆盖蒙版（Layer 1）可见性、不透明度或 -2 通道校验失败",
            )
            .with_page_id(page_id.clone()));
        }

        // Layer 2: 汉化覆盖层 (visible, opacity=255, full top RGB + -2 mask)
        let top_layer = &info.layers[2];
        if !top_layer.visible
            || top_layer.opacity != 255
            || top_layer.channel_ids != [0, 1, 2, -2]
            || !top_layer.has_mask_data
            || top_layer.rgb_image != *expected_top
            || top_layer.mask_image.as_ref() != Some(expected_m)
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 汉化覆盖层（Layer 2）可见性、通道、原始 RGB 或 -2 蒙版校验失败",
            )
            .with_page_id(page_id.clone()));
        }

        // Layers 3 & 4: hidden RGBA overlays (检测参考, 异常标记)
        if info.layers[3..].iter().any(|l| l.visible || l.flags != 0x02 || l.channel_ids != [-1, 0, 1, 2]) {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 复核辅助图层（检测参考/异常标记）可见性或通道校验失败",
            )
            .with_page_id(page_id.clone()));
        }
    } else {
        let top_layer = &info.layers[1];
        if !top_layer.visible
            || top_layer.channel_ids != [0, 1, 2]
            || top_layer.rgb_image != *expected_top
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 上层（Layer 1）可见性、通道或原始 RGB 像素校验失败",
            )
            .with_page_id(page_id.clone()));
        }
    }

    Ok(())
}

/// Exporter 3: writes unblended layers via `psd_writer::write_layered_psd` to a same-volume
/// temp `.psd`, verifies full PSD structure, mask channel, and pixel integrity via
/// `psd_writer::inspect_psd_bytes`, and commits according to `ConflictPolicy`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativePsdExporter;

impl NativePsdExporter {
    pub fn new() -> Self {
        Self
    }
}

impl Exporter for NativePsdExporter {
    fn id(&self) -> &str {
        ids::EXPORT_NATIVE_PSD
    }

    fn export(
        &self,
        layers: &PageLayers,
        target: &OutputPlan,
        ctx: &RunContext,
    ) -> Result<OutputManifest, EngineError> {
        ctx.check_cancelled(PipelineStage::Export)?;
        layers.validate_geometry().map_err(|mut e| {
            e.page_id = Some(target.page_id.clone());
            e
        })?;

        let stem = relative_output_stem(target);
        let desired = append_extension(&stem, "psd");
        let final_path =
            resolve_target_path(&desired, target.conflict_policy, false, &target.page_id)?;
        let parent = ensure_parent_dir(&final_path, &target.page_id)?;
        let final_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.psd");
        let tmp_path = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), final_name);
        let mut guard = TempPathGuard::file(tmp_path.clone());

        let has_mask = layers.mask.is_some();
        if let Some(mask) = layers.mask.as_ref() {
            let zero_ref;
            let (reference, issues) = if let Some(ref_mask) = layers.review_text.as_ref() {
                let issues = crate::overlay_quality::audit_issue_mask(
                    &layers.base,
                    &layers.top,
                    mask,
                    ref_mask,
                );
                (ref_mask, issues)
            } else {
                zero_ref = GrayImage::new(mask.width(), mask.height());
                let issues = GrayImage::new(mask.width(), mask.height());
                (&zero_ref, issues)
            };
            crate::psd_writer::write_review_psd(
                &tmp_path,
                &layers.base,
                &layers.top,
                mask,
                &layers.flattened,
                reference,
                &issues,
            )
        } else {
            write_layered_psd(&tmp_path, &layers.base, &layers.top, None)
        }
        .map_err(|e| EngineError::from(e).with_page_id(target.page_id.clone()))?;

        ctx.check_cancelled(PipelineStage::Export)?;
        verify_psd_structure_and_pixels(
            &tmp_path,
            &layers.base,
            &layers.top,
            layers.mask.as_ref(),
            has_mask,
            &target.page_id,
        )?;

        commit_temp_path(&mut guard, &final_path, target.conflict_policy, &target.page_id)?;

        Ok(OutputManifest {
            page_id: target.page_id.clone(),
            exporter_id: self.id().to_string(),
            written_files: vec![final_path],
            warnings: collect_report_warnings(layers),
        })
    }
}

