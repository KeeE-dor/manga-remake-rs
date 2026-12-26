use super::*;
use image::codecs::jpeg::JpegEncoder;
use std::fs::File;
use std::io::{BufWriter, Write};

#[derive(Debug, Default, Clone, Copy)]
pub struct ImageExporter {
    allow_blank_project: bool,
}

impl ImageExporter {
    pub fn new() -> Self {
        Self {
            allow_blank_project: false,
        }
    }

    pub fn allow_blank_project(mut self, allow: bool) -> Self {
        self.allow_blank_project = allow;
        self
    }
}

impl Exporter for ImageExporter {
    fn id(&self) -> &str {
        ids::EXPORT_IMAGE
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

        if !self.allow_blank_project && is_blank_project(layers) {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::InvalidConfig,
                "检测到空白蒙版工程（mask.blank_project / 全黑蒙版），默认阻止导出纯底图；请改用分层目录/PSD 或显式允许",
            )
            .with_page_id(target.page_id.clone()));
        }

        let ext_lower = target.format_ext.trim().trim_start_matches('.').to_ascii_lowercase();
        let (canonical_ext, img_fmt) = match ext_lower.as_str() {
            "png" => ("png", ImageFormat::Png),
            "jpg" | "jpeg" => ("jpg", ImageFormat::Jpeg),
            "webp" => ("webp", ImageFormat::WebP),
            other => {
                return Err(EngineError::new(
                    PipelineStage::Export,
                    ErrorCode::InvalidConfig,
                    format!("不支持的图片导出格式: {other}"),
                )
                .with_page_id(target.page_id.clone()));
            }
        };

        let stem = relative_output_stem(target);
        let desired = append_extension(&stem, canonical_ext);
        let final_path =
            resolve_target_path(&desired, target.conflict_policy, false, &target.page_id)?;
        let parent = ensure_parent_dir(&final_path, &target.page_id)?;
        let final_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.png");
        let tmp_path = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), final_name);
        let mut guard = TempPathGuard::file(tmp_path.clone());

        let img = &layers.flattened;
        match img_fmt {
            ImageFormat::Png | ImageFormat::WebP => {
                img.save_with_format(&tmp_path, img_fmt).map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("编码 {canonical_ext} 失败: {e}"),
                    )
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
                })?;
            }
            ImageFormat::Jpeg => {
                let file = File::create(&tmp_path).map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("创建临时 JPEG 文件失败: {e}"),
                    )
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
                })?;
                let mut writer = BufWriter::new(file);
                let mut encoder =
                    JpegEncoder::new_with_quality(&mut writer, target.jpeg_quality.clamp(1, 100));
                encoder
                    .encode(
                        img.as_raw(),
                        img.width(),
                        img.height(),
                        image::ExtendedColorType::Rgb8,
                    )
                    .map_err(|e| {
                        EngineError::new(
                            PipelineStage::Export,
                            ErrorCode::Io,
                            format!("编码 JPEG 失败: {e}"),
                        )
                        .with_page_id(target.page_id.clone())
                        .with_source(e.to_string())
                    })?;
                writer.flush().map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("刷新 JPEG 缓冲失败: {e}"),
                    )
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
                })?;
            }
            _ => unreachable!(),
        }

        ctx.check_cancelled(PipelineStage::Export)?;

        match img_fmt {
            ImageFormat::Png => verify_png_rgb_exact(&tmp_path, img, &target.page_id)?,
            ImageFormat::Jpeg | ImageFormat::WebP => {
                let _ = verify_decoded_image(&tmp_path, img_fmt, img.dimensions(), &target.page_id)?;
            }
            _ => unreachable!(),
        }

        commit_temp_path(&mut guard, &final_path, target.conflict_policy, &target.page_id)?;

        Ok(OutputManifest {
            page_id: target.page_id.clone(),
            exporter_id: self.id().to_string(),
            written_files: vec![final_path],
            warnings: collect_report_warnings(layers),
        })
    }
}
