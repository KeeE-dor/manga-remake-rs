use super::*;

/// Exporter 2: writes unblended raw layers (`base.png`, `top.png`, optional `mask.png`),
/// `preview.png`, and `manifest.json` into a task-owned temp directory and commits atomically.
#[derive(Debug, Default, Clone, Copy)]
pub struct LayeredDirExporter;

impl LayeredDirExporter {
    pub fn new() -> Self {
        Self
    }
}

impl Exporter for LayeredDirExporter {
    fn id(&self) -> &str {
        ids::EXPORT_LAYERED_DIR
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

        let desired_dir = relative_output_stem(target);
        let final_dir =
            resolve_target_path(&desired_dir, target.conflict_policy, true, &target.page_id)?;
        let parent = ensure_parent_dir(&final_dir, &target.page_id)?;
        let dir_name = final_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("layers");
        let tmp_dir = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), dir_name);
        fs::create_dir_all(&tmp_dir).map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("创建临时分层目录失败: {e}"),
            )
            .with_page_id(target.page_id.clone())
            .with_source(e.to_string())
        })?;
        let mut guard = TempPathGuard::dir(tmp_dir.clone());

        let base_tmp = tmp_dir.join("base.png");
        let top_tmp = tmp_dir.join("top.png");
        let preview_tmp = tmp_dir.join("preview.png");
        let mask_tmp = tmp_dir.join("mask.png");
        let manifest_tmp = tmp_dir.join("manifest.json");

        layers
            .base
            .save_with_format(&base_tmp, ImageFormat::Png)
            .map_err(|e| {
                EngineError::new(PipelineStage::Export, ErrorCode::Io, format!("写入 base.png 失败: {e}"))
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
            })?;
        layers
            .top
            .save_with_format(&top_tmp, ImageFormat::Png)
            .map_err(|e| {
                EngineError::new(PipelineStage::Export, ErrorCode::Io, format!("写入 top.png 失败: {e}"))
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
            })?;
        layers
            .flattened
            .save_with_format(&preview_tmp, ImageFormat::Png)
            .map_err(|e| {
                EngineError::new(
                    PipelineStage::Export,
                    ErrorCode::Io,
                    format!("写入 preview.png 失败: {e}"),
                )
                .with_page_id(target.page_id.clone())
                .with_source(e.to_string())
            })?;

        let mut output_files = vec!["base.png", "top.png"];
        if let Some(ref mask) = layers.mask {
            mask.save_with_format(&mask_tmp, ImageFormat::Png)
                .map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("写入 mask.png 失败: {e}"),
                    )
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
                })?;
            output_files.push("mask.png");
        }
        output_files.push("preview.png");
        output_files.push("manifest.json");

        let poisson_note = has_poisson_blend(layers);
        let manifest_json =
            build_layered_manifest_json(target, self.id(), &output_files, layers, poisson_note);
        fs::write(&manifest_tmp, manifest_json.as_bytes()).map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("写入 manifest.json 失败: {e}"),
            )
            .with_page_id(target.page_id.clone())
            .with_source(e.to_string())
        })?;

        ctx.check_cancelled(PipelineStage::Export)?;

        // Read back and verify key PNG dimensions & pixel integrity.
        let _ = verify_decoded_image(&base_tmp, ImageFormat::Png, layers.base.dimensions(), &target.page_id)?;
        verify_png_rgb_exact(&top_tmp, &layers.top, &target.page_id)?;
        let _ = verify_decoded_image(
            &preview_tmp,
            ImageFormat::Png,
            layers.flattened.dimensions(),
            &target.page_id,
        )?;
        if let Some(ref mask) = layers.mask {
            verify_png_gray_exact(&mask_tmp, mask, &target.page_id)?;
        }

        commit_temp_path(&mut guard, &final_dir, target.conflict_policy, &target.page_id)?;

        let written_files = output_files.into_iter().map(|f| final_dir.join(f)).collect();
        let mut warnings = collect_report_warnings(layers);
        if poisson_note
            && !warnings
                .iter()
                .any(|w| w == "poisson_non_reconstructible_by_alpha")
        {
            warnings.push("poisson_non_reconstructible_by_alpha".to_string());
        }

        Ok(OutputManifest {
            page_id: target.page_id.clone(),
            exporter_id: self.id().to_string(),
            written_files,
            warnings,
        })
    }
}

