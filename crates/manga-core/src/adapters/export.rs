use crate::config::RemakeConfig;
use crate::domain::{
    ids, ConflictPolicy, EngineError, ErrorCode, PageId, PageLayers, PipelineStage,
};
use crate::ort_session::CoreError;
use crate::ports::{Exporter, OutputManifest, OutputPlan, RunContext};
use crate::ps_bridge::export_via_photoshop;
use crate::psd_writer::{inspect_psd_bytes, write_layered_psd};
use crate::split::CropRegion;
use image::codecs::jpeg::JpegEncoder;
use image::{GrayImage, ImageFormat, ImageReader, RgbImage};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);
static PS_COM_LOCK: Mutex<()> = Mutex::new(());

fn next_nonce() -> String {
    let seq = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}_{}_{}", std::process::id(), nanos, seq)
}

fn sanitize_token(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0' => '_',
            _ => c,
        })
        .collect()
}

fn append_extension(base: &Path, ext: &str) -> PathBuf {
    let ext = ext.trim_start_matches('.');
    let mut name = base
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("page"));
    name.push(".");
    name.push(ext);
    match base.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

fn append_suffix(base: &Path, suffix: &str) -> PathBuf {
    let mut name = base
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("page"));
    name.push(suffix);
    match base.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

fn versioned_path(path: &Path, version: u32, is_dir: bool) -> PathBuf {
    let suffix = format!("_v{version}");
    if is_dir {
        return append_suffix(path, &suffix);
    }
    match (path.file_stem(), path.extension()) {
        (Some(stem), Some(ext)) => {
            let mut name = OsString::from(stem);
            name.push(suffix);
            name.push(".");
            name.push(ext);
            match path.parent() {
                Some(parent) => parent.join(name),
                None => PathBuf::from(name),
            }
        }
        _ => append_suffix(path, &suffix),
    }
}

fn make_same_volume_temp_path(parent: &Path, job_id: &str, label: &str) -> PathBuf {
    let job_tok = sanitize_token(job_id);
    let label_tok = sanitize_token(label);
    parent.join(format!(".tmp_{job_tok}_{}_{label_tok}", next_nonce()))
}

fn ensure_parent_dir(path: &Path, page_id: &PageId) -> Result<PathBuf, EngineError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("创建输出目录失败 {}: {e}", parent.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    Ok(parent.to_path_buf())
}

/// RAII cleanup guard for task-owned temporary files or directories.
/// Never touches existing final outputs or external files.
pub struct TempPathGuard {
    path: PathBuf,
    is_dir: bool,
    active: bool,
}

impl TempPathGuard {
    pub fn file(path: PathBuf) -> Self {
        Self {
            path,
            is_dir: false,
            active: true,
        }
    }

    pub fn dir(path: PathBuf) -> Self {
        Self {
            path,
            is_dir: true,
            active: true,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if self.is_dir {
            let _ = fs::remove_dir_all(&self.path);
        } else {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn resolve_target_path(
    desired: &Path,
    policy: ConflictPolicy,
    is_dir: bool,
    page_id: &PageId,
) -> Result<PathBuf, EngineError> {
    if !desired.exists() {
        return Ok(desired.to_path_buf());
    }
    match policy {
        ConflictPolicy::FailOnConflict => Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::OutputConflict,
            format!("输出目标已存在，拒绝覆盖: {}", desired.display()),
        )
        .with_page_id(page_id.clone())),
        ConflictPolicy::SaveNewVersion => {
            for v in 2u32..100_000 {
                let candidate = versioned_path(desired, v, is_dir);
                if !candidate.exists() {
                    return Ok(candidate);
                }
            }
            Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::OutputConflict,
                format!("无法为 {} 生成不冲突的新版本名", desired.display()),
            )
            .with_page_id(page_id.clone()))
        }
        ConflictPolicy::Overwrite => Ok(desired.to_path_buf()),
    }
}

fn commit_temp_path(
    guard: &mut TempPathGuard,
    target: &Path,
    policy: ConflictPolicy,
    page_id: &PageId,
) -> Result<(), EngineError> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    if target.exists() {
        match policy {
            ConflictPolicy::FailOnConflict | ConflictPolicy::SaveNewVersion => {
                return Err(EngineError::new(
                    PipelineStage::Export,
                    ErrorCode::OutputConflict,
                    format!("提交时目标已存在，拒绝覆盖: {}", target.display()),
                )
                .with_page_id(page_id.clone()));
            }
            ConflictPolicy::Overwrite => {
                let target_name = target
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("target");
                let backup = make_same_volume_temp_path(parent, "bak", target_name);
                fs::rename(target, &backup).map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("备份旧目标失败 {}: {e}", target.display()),
                    )
                    .with_page_id(page_id.clone())
                    .with_source(e.to_string())
                })?;

                if let Err(e) = fs::rename(guard.path(), target) {
                    let _ = fs::rename(&backup, target);
                    return Err(EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("原子替换目标失败 {}: {e}", target.display()),
                    )
                    .with_page_id(page_id.clone())
                    .with_source(e.to_string()));
                }
                guard.disarm();
                if guard.is_dir {
                    let _ = fs::remove_dir_all(&backup);
                } else {
                    let _ = fs::remove_file(&backup);
                }
                return Ok(());
            }
        }
    }

    fs::rename(guard.path(), target).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("提交输出失败 {}: {e}", target.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    guard.disarm();
    Ok(())
}

fn relative_output_stem(target: &OutputPlan) -> PathBuf {
    let rel = if target.relative_path.as_os_str().is_empty() {
        PathBuf::from("page")
    } else {
        target.relative_path.clone()
    };
    let stem = rel
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "page".to_string());
    let region_suffix = match target.page_id.region {
        CropRegion::Full => "",
        CropRegion::LeftHalf => {
            if stem.ends_with("_L") {
                ""
            } else {
                "_L"
            }
        }
        CropRegion::RightHalf => {
            if stem.ends_with("_R") {
                ""
            } else {
                "_R"
            }
        }
    };
    let full_stem = format!("{stem}{region_suffix}");
    let rel_dir = rel.parent().unwrap_or_else(|| Path::new(""));
    target.output_root.join(rel_dir).join(full_stem)
}

fn collect_report_warnings(layers: &PageLayers) -> Vec<String> {
    let mut warnings = Vec::new();
    for r in &layers.reports {
        for w in &r.warning_codes {
            if !warnings.contains(w) {
                warnings.push(w.clone());
            }
        }
        if let Some(ref reason) = r.fallback_reason {
            if !warnings.contains(reason) {
                warnings.push(reason.clone());
            }
        }
    }
    warnings
}

fn is_blank_project(layers: &PageLayers) -> bool {
    if layers.reports.iter().any(|r| {
        r.stage == PipelineStage::Segment && r.actual_algorithm == ids::MASK_BLANK_PROJECT
    }) {
        return true;
    }
    // Only a completed prediction may legitimately yield an empty mask.
    if layers.reports.iter().any(|r| r.stage == PipelineStage::Segment
        && matches!(r.actual_algorithm.as_str(), ids::MASK_BUBBLE_UNET | ids::MASK_COMIC_TEXT_DETECTOR | ids::MASK_HYBRID_TEXT_BUBBLE)
        && r.fallback_reason.is_none()) {
        return false;
    }
    layers
        .mask
        .as_ref()
        .is_some_and(|m| !m.is_empty() && m.pixels().all(|p| p[0] == 0))
}

fn has_poisson_blend(layers: &PageLayers) -> bool {
    layers.reports.iter().any(|r| {
        (r.stage == PipelineStage::Blend && r.actual_algorithm == ids::BLEND_POISSON)
            || r.warning_codes
                .iter()
                .any(|w| w == "poisson_non_reconstructible_by_alpha")
    })
}

fn job_tag(page_id: &PageId) -> String {
    if page_id.source_root_id.is_empty() {
        "job".to_string()
    } else {
        page_id.source_root_id.clone()
    }
}

fn verify_decoded_image(
    path: &Path,
    expected_format: ImageFormat,
    expected_dim: (u32, u32),
    page_id: &PageId,
) -> Result<image::DynamicImage, EngineError> {
    let reader = ImageReader::open(path)
        .map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("读回校验打开失败 {}: {e}", path.display()),
            )
            .with_page_id(page_id.clone())
            .with_source(e.to_string())
        })?
        .with_guessed_format()
        .map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("读回校验格式识别失败 {}: {e}", path.display()),
            )
            .with_page_id(page_id.clone())
            .with_source(e.to_string())
        })?;

    if let Some(actual_fmt) = reader.format() {
        if actual_fmt != expected_format {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::InvalidShape,
                format!(
                    "读回图像格式不匹配：期望 {:?}，实际 {:?}",
                    expected_format, actual_fmt
                ),
            )
            .with_page_id(page_id.clone()));
        }
    }

    let decoded = reader.decode().map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("读回图像解码失败 {}: {e}", path.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;

    let actual_dim = (decoded.width(), decoded.height());
    if actual_dim != expected_dim {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "读回图像尺寸不匹配：期望 {:?}，实际 {:?}",
                expected_dim, actual_dim
            ),
        )
        .with_page_id(page_id.clone()));
    }

    Ok(decoded)
}

fn verify_png_rgb_exact(
    path: &Path,
    expected: &RgbImage,
    page_id: &PageId,
) -> Result<(), EngineError> {
    let decoded = verify_decoded_image(path, ImageFormat::Png, expected.dimensions(), page_id)?;
    if decoded.to_rgb8() != *expected {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::Other,
            format!("PNG 读回像素一致性校验失败: {}", path.display()),
        )
        .with_page_id(page_id.clone()));
    }
    Ok(())
}

fn verify_png_gray_exact(
    path: &Path,
    expected: &GrayImage,
    page_id: &PageId,
) -> Result<(), EngineError> {
    let decoded = verify_decoded_image(path, ImageFormat::Png, expected.dimensions(), page_id)?;
    if decoded.to_luma8() != *expected {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::Other,
            format!("蒙版 PNG 读回像素一致性校验失败: {}", path.display()),
        )
        .with_page_id(page_id.clone()));
    }
    Ok(())
}

fn verify_psd_header(
    path: &Path,
    expected_dim: (u32, u32),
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

    if bytes.len() < 26 {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!("PSD 文件头不完整：仅 {} 字节", bytes.len()),
        )
        .with_page_id(page_id.clone()));
    }
    if &bytes[0..4] != b"8BPS" {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            "PSD 魔数校验失败（期望 8BPS）",
        )
        .with_page_id(page_id.clone()));
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    let channels = u16::from_be_bytes([bytes[12], bytes[13]]);
    let height = u32::from_be_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let width = u32::from_be_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let depth = u16::from_be_bytes([bytes[22], bytes[23]]);
    let mode = u16::from_be_bytes([bytes[24], bytes[25]]);

    if version != 1 || channels != 3 || depth != 8 || mode != 3 || (width, height) != expected_dim {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 文件头参数异常: version={version}, channels={channels}, size={}x{}, depth={depth}, mode={mode} (期望 {}x{})",
                width, height, expected_dim.0, expected_dim.1
            ),
        )
        .with_page_id(page_id.clone()));
    }
    Ok(())
}

/// Pure standard-library JSON string escaper (no `serde_json` dependency).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn format_region(region: CropRegion) -> &'static str {
    match region {
        CropRegion::Full => "Full",
        CropRegion::LeftHalf => "LeftHalf",
        CropRegion::RightHalf => "RightHalf",
    }
}

fn build_layered_manifest_json(
    target: &OutputPlan,
    exporter_id: &str,
    output_files: &[&str],
    layers: &PageLayers,
    poisson_note: bool,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"page_id\": {\n");
    out.push_str(&format!(
        "    \"source_root_id\": \"{}\",\n",
        json_escape(&target.page_id.source_root_id)
    ));
    out.push_str(&format!(
        "    \"relative_path\": \"{}\",\n",
        json_escape(&target.page_id.relative_path.to_string_lossy())
    ));
    out.push_str(&format!(
        "    \"region\": \"{}\"\n",
        format_region(target.page_id.region)
    ));
    out.push_str("  },\n");
    out.push_str(&format!(
        "  \"exporter_id\": \"{}\",\n",
        json_escape(exporter_id)
    ));
    out.push_str("  \"output_files\": [");
    for (i, f) in output_files.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(&json_escape(f));
        out.push('"');
    }
    out.push_str("],\n");
    out.push_str(&format!(
        "  \"poisson_non_reconstructible_by_alpha\": {},\n",
        poisson_note
    ));
    out.push_str("  \"notes\": [");
    if poisson_note {
        out.push('"');
        out.push_str(&json_escape(
            "Poisson 融合无法仅靠普通透明度蒙版精确重建，top.png 保留未融合原始上层，preview.png 为融合成品",
        ));
        out.push('"');
    }
    out.push_str("],\n");
    out.push_str("  \"stage_reports\": [");
    if !layers.reports.is_empty() {
        out.push('\n');
    }
    for (i, r) in layers.reports.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str(&format!("      \"stage\": \"{}\",\n", r.stage));
        out.push_str(&format!(
            "      \"requested_algorithm\": \"{}\",\n",
            json_escape(&r.requested_algorithm)
        ));
        out.push_str(&format!(
            "      \"actual_algorithm\": \"{}\",\n",
            json_escape(&r.actual_algorithm)
        ));
        out.push_str(&format!(
            "      \"device\": \"{}\",\n",
            json_escape(&r.device)
        ));
        out.push_str(&format!("      \"elapsed_ms\": {},\n", r.elapsed_ms));
        out.push_str("      \"warning_codes\": [");
        for (wi, w) in r.warning_codes.iter().enumerate() {
            if wi > 0 {
                out.push_str(", ");
            }
            out.push('"');
            out.push_str(&json_escape(w));
            out.push('"');
        }
        out.push_str("],\n");
        match &r.fallback_reason {
            Some(reason) => out.push_str(&format!(
                "      \"fallback_reason\": \"{}\"\n",
                json_escape(reason)
            )),
            None => out.push_str("      \"fallback_reason\": null\n"),
        }
        out.push_str(if i + 1 < layers.reports.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    out.push_str(if layers.reports.is_empty() {
        "]\n"
    } else {
        "  ]\n"
    });
    out.push_str("}\n");
    out
}

/// Resolves the base image inside a layered export directory.
/// Prefers `base.png`, falling back to legacy `bg.png` for backward compatibility.
pub fn resolve_layered_dir_base_image(dir: &Path) -> Option<PathBuf> {
    let primary = dir.join("base.png");
    if primary.is_file() {
        return Some(primary);
    }
    let legacy = dir.join("bg.png");
    if legacy.is_file() {
        return Some(legacy);
    }
    None
}

/// Exporter 1: writes only `layers.flattened` as PNG, JPEG, or WebP via a same-volume temp file.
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

pub type PsBridgeFn =
    Arc<dyn Fn(&Path, &Path, Option<&Path>, &Path, &RemakeConfig) -> Result<(), CoreError> + Send + Sync>;

/// Exporter 4: serializes calls to external Photoshop COM via a process-level mutex,
/// stages unblended PNGs inside a task-owned temp directory, cleans up only that temp dir,
/// and commits the resulting `.psd` according to `ConflictPolicy`.
#[derive(Clone)]
pub struct PhotoshopExporter {
    config: RemakeConfig,
    bridge: PsBridgeFn,
}

impl PhotoshopExporter {
    pub fn new(config: RemakeConfig) -> Self {
        Self {
            config,
            bridge: Arc::new(export_via_photoshop),
        }
    }

    pub fn with_bridge(config: RemakeConfig, bridge: PsBridgeFn) -> Self {
        Self { config, bridge }
    }
}

impl Exporter for PhotoshopExporter {
    fn id(&self) -> &str {
        ids::EXPORT_PHOTOSHOP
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

        // Force serial access to external Photoshop COM across threads.
        let _ps_guard = PS_COM_LOCK.lock().map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::ExternalToolFailed,
                format!("Photoshop 串行互斥锁异常: {e}"),
            )
            .with_page_id(target.page_id.clone())
        })?;

        let tmp_dir = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), "ps_stage");
        fs::create_dir_all(&tmp_dir).map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("创建 Photoshop 临时目录失败: {e}"),
            )
            .with_page_id(target.page_id.clone())
            .with_source(e.to_string())
        })?;
        let dir_guard = TempPathGuard::dir(tmp_dir.clone());

        let base_tmp = tmp_dir.join("base.png");
        let top_tmp = tmp_dir.join("top.png");
        let mask_tmp = tmp_dir.join("mask.png");
        layers
            .base
            .save_with_format(&base_tmp, ImageFormat::Png)
            .map_err(|e| {
                EngineError::new(PipelineStage::Export, ErrorCode::Io, format!("写入 PS 临时底图失败: {e}"))
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
            })?;
        layers
            .top
            .save_with_format(&top_tmp, ImageFormat::Png)
            .map_err(|e| {
                EngineError::new(PipelineStage::Export, ErrorCode::Io, format!("写入 PS 临时上层失败: {e}"))
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
            })?;
        let mask_arg = if let Some(ref mask) = layers.mask {
            mask.save_with_format(&mask_tmp, ImageFormat::Png)
                .map_err(|e| {
                    EngineError::new(
                        PipelineStage::Export,
                        ErrorCode::Io,
                        format!("写入 PS 临时蒙版失败: {e}"),
                    )
                    .with_page_id(target.page_id.clone())
                    .with_source(e.to_string())
                })?;
            Some(mask_tmp.as_path())
        } else {
            None
        };

        let tmp_psd = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), final_name);
        let mut psd_guard = TempPathGuard::file(tmp_psd.clone());

        (self.bridge)(&base_tmp, &top_tmp, mask_arg, &tmp_psd, &self.config).map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::ExternalToolFailed,
                format!("Photoshop 导出失败: {e}"),
            )
            .with_page_id(target.page_id.clone())
            .with_source(e.to_string())
        })?;

        ctx.check_cancelled(PipelineStage::Export)?;
        verify_psd_header(&tmp_psd, layers.base.dimensions(), &target.page_id)?;

        commit_temp_path(&mut psd_guard, &final_path, target.conflict_policy, &target.page_id)?;
        // Explicit drop cleans only this task's staging temp dir.
        drop(dir_guard);

        Ok(OutputManifest {
            page_id: target.page_id.clone(),
            exporter_id: self.id().to_string(),
            written_files: vec![final_path],
            warnings: collect_report_warnings(layers),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::StageReport;
    use image::{Luma, Rgb};

    fn make_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("manga_t08_export_{name}_{}", next_nonce()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_page_id(name: &str) -> PageId {
        PageId {
            source_root_id: "t08".to_string(),
            relative_path: PathBuf::from(name),
            region: CropRegion::Full,
        }
    }

    fn make_sample_layers() -> PageLayers {
        let (w, h) = (16u32, 16u32);
        let mut base = RgbImage::new(w, h);
        let mut top = RgbImage::new(w, h);
        let mut mask = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                base.put_pixel(x, y, Rgb([(x * 10) as u8, (y * 10) as u8, 40]));
                top.put_pixel(x, y, Rgb([240, (255 - x * 8) as u8, (y * 12) as u8]));
                let m = if x >= 4 && x < 12 && y >= 4 && y < 12 {
                    255
                } else if x < 4 {
                    128
                } else {
                    0
                };
                mask.put_pixel(x, y, Luma([m]));
            }
        }
        let flattened = crate::application::blend_soft_alpha_exact(&base, &top, &mask);
        PageLayers {
            review_text: None,
            base,
            top,
            mask: Some(mask),
            flattened,
            reports: vec![StageReport {
                page_id: make_page_id("01.png"),
                stage: PipelineStage::Blend,
                requested_algorithm: ids::BLEND_SOFT_ALPHA.to_string(),
                actual_algorithm: ids::BLEND_SOFT_ALPHA.to_string(),
                device: "cpu".to_string(),
                elapsed_ms: 1,
                warning_codes: Vec::new(),
                fallback_reason: None,
                align_metrics: None,
            alignment_metrics: None,
            details: None,
            }],
        }
    }

    fn has_temp_entries(dir: &Path) -> bool {
        fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().starts_with(".tmp_"))
    }

    #[test]
    fn test_image_exporter_png_exact_jpeg_webp_and_blank_block() {
        let dir = make_temp_dir("image");
        let layers = make_sample_layers();
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();

        // PNG pixel-exact
        let plan_png = OutputPlan {
            page_id: make_page_id("ch01/01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("ch01/01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let m_png = exporter.export(&layers, &plan_png, &ctx).expect("png export");
        assert_eq!(m_png.written_files.len(), 1);
        let decoded_png = image::open(&m_png.written_files[0]).expect("open png").to_rgb8();
        assert_eq!(decoded_png, layers.flattened);
        assert!(!has_temp_entries(m_png.written_files[0].parent().unwrap()));

        // JPEG size, format & bounded lossy error
        let plan_jpg = OutputPlan {
            format_ext: "jpg".to_string(),
            jpeg_quality: 95,
            ..plan_png.clone()
        };
        let m_jpg = exporter.export(&layers, &plan_jpg, &ctx).expect("jpg export");
        let decoded_jpg = image::open(&m_jpg.written_files[0]).expect("open jpg").to_rgb8();
        assert_eq!(decoded_jpg.dimensions(), layers.flattened.dimensions());
        let max_abs_diff = decoded_jpg
            .as_raw()
            .iter()
            .zip(layers.flattened.as_raw().iter())
            .map(|(a, b)| (*a as i16 - *b as i16).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(max_abs_diff <= 40, "unexpected JPEG max diff: {max_abs_diff}");

        // WebP size, format & decodable
        let plan_webp = OutputPlan {
            format_ext: "webp".to_string(),
            ..plan_png.clone()
        };
        let m_webp = exporter.export(&layers, &plan_webp, &ctx).expect("webp export");
        let decoded_webp = image::open(&m_webp.written_files[0]).expect("open webp").to_rgb8();
        assert_eq!(decoded_webp.dimensions(), layers.flattened.dimensions());

        // Blank project blocked by default
        let mut blank_layers = layers.clone();
        blank_layers.mask = Some(GrayImage::new(16, 16));
        blank_layers.reports.push(StageReport {
            page_id: make_page_id("02.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            actual_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            device: "cpu".to_string(),
            elapsed_ms: 0,
            warning_codes: Vec::new(),
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        });
        let mut auto = blank_layers.clone();
        let report = auto.reports.last_mut().unwrap();
        report.actual_algorithm = ids::MASK_BUBBLE_UNET.to_string();
        report.requested_algorithm = ids::MASK_BUBBLE_UNET.to_string();
        assert!(!is_blank_project(&auto));
        assert!(is_blank_project(&blank_layers));
        let err = exporter
            .export(
                &blank_layers,
                &OutputPlan {
                    relative_path: PathBuf::from("02.png"),
                    ..plan_png
                },
                &ctx,
            )
            .expect_err("blank project must be blocked");
        assert_eq!(err.code, ErrorCode::InvalidConfig);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_layered_dir_exporter_preserves_unblended_top_and_legacy_bg_compat() {
        let dir = make_temp_dir("layered");
        let mut layers = make_sample_layers();
        layers.reports.push(StageReport {
            page_id: make_page_id("01.png"),
            stage: PipelineStage::Blend,
            requested_algorithm: ids::BLEND_POISSON.to_string(),
            actual_algorithm: ids::BLEND_POISSON.to_string(),
            device: "cpu".to_string(),
            elapsed_ms: 2,
            warning_codes: vec!["poisson_non_reconstructible_by_alpha".to_string()],
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        });

        let exporter = LayeredDirExporter::new();
        let plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter.export(&layers, &plan, &RunContext::new()).expect("layered export");
        let out_dir = dir.join("01");
        assert!(out_dir.join("base.png").is_file());
        assert!(out_dir.join("top.png").is_file());
        assert!(out_dir.join("mask.png").is_file());
        assert!(out_dir.join("preview.png").is_file());
        assert!(out_dir.join("manifest.json").is_file());
        assert_eq!(resolve_layered_dir_base_image(&out_dir), Some(out_dir.join("base.png")));

        let top_decoded = image::open(out_dir.join("top.png")).expect("open top").to_rgb8();
        let preview_decoded = image::open(out_dir.join("preview.png")).expect("open preview").to_rgb8();
        assert_eq!(top_decoded, layers.top);
        assert_eq!(preview_decoded, layers.flattened);
        assert_ne!(top_decoded, preview_decoded, "top.png must stay unblended");

        let json = fs::read_to_string(out_dir.join("manifest.json")).expect("read manifest");
        assert!(json.contains("\"poisson_non_reconstructible_by_alpha\": true"));
        assert!(manifest
            .warnings
            .iter()
            .any(|w| w == "poisson_non_reconstructible_by_alpha"));

        // Legacy bg.png compatibility
        let legacy_dir = dir.join("legacy_dir");
        fs::create_dir_all(&legacy_dir).expect("mkdir legacy");
        let legacy_bg = legacy_dir.join("bg.png");
        layers.base.save(&legacy_bg).expect("save legacy bg");
        assert_eq!(resolve_layered_dir_base_image(&legacy_dir), Some(legacy_bg));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_conflict_policy_fail_preserves_old_file_and_save_new_version() {
        let dir = make_temp_dir("conflict");
        let target_file = dir.join("01.png");
        let sentinel = b"EXISTING_GOOD_ARTIFACT_DO_NOT_TOUCH".to_vec();
        fs::write(&target_file, &sentinel).expect("write sentinel");

        let layers = make_sample_layers();
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();

        // FailOnConflict refuses overwrite, keeps original bytes verbatim, leaves no temp files
        let fail_plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let err = exporter
            .export(&layers, &fail_plan, &ctx)
            .expect_err("must reject conflict");
        assert_eq!(err.code, ErrorCode::OutputConflict);
        assert_eq!(fs::read(&target_file).expect("read sentinel"), sentinel);
        assert!(!has_temp_entries(&dir));

        // SaveNewVersion creates 01_v2.png without touching 01.png
        let v2_plan = OutputPlan {
            conflict_policy: ConflictPolicy::SaveNewVersion,
            ..fail_plan.clone()
        };
        let m_v2 = exporter.export(&layers, &v2_plan, &ctx).expect("v2 export");
        assert_eq!(m_v2.written_files, vec![dir.join("01_v2.png")]);
        assert_eq!(fs::read(&target_file).expect("sentinel intact"), sentinel);
        assert!(!has_temp_entries(&dir));

        // Retry with FailOnConflict still fails cleanly with no extra files
        let _ = exporter.export(&layers, &fail_plan, &ctx).expect_err("retry fail");
        assert!(!has_temp_entries(&dir));
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("readdir")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_photoshop_exporter_temp_isolation_and_cleanup_on_failure() {
        let dir = make_temp_dir("ps_fail");
        let existing_file = dir.join("user_existing.psd");
        let sentinel = b"USER_EXISTING_FILE".to_vec();
        fs::write(&existing_file, &sentinel).expect("write existing");

        let layers = make_sample_layers();
        let captured_temp_dirs = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
        let cap_clone = Arc::clone(&captured_temp_dirs);
        let failing_bridge: PsBridgeFn = Arc::new(move |bg, top, mask, _psd, _cfg| {
            assert!(bg.is_file());
            assert!(top.is_file());
            assert!(mask.is_some_and(|m| m.is_file()));
            if let Some(parent) = bg.parent() {
                cap_clone.lock().expect("lock").push(parent.to_path_buf());
            }
            Err(CoreError::Ort("simulated Photoshop COM failure".to_string()))
        });

        let exporter = PhotoshopExporter::with_bridge(RemakeConfig::default(), failing_bridge);
        let plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "psd".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let err = exporter
            .export(&layers, &plan, &RunContext::new())
            .expect_err("ps failure must propagate");
        assert_eq!(err.code, ErrorCode::ExternalToolFailed);

        // Only this task's staging temp dir was removed; existing files remain intact
        let dirs = captured_temp_dirs.lock().expect("lock");
        assert_eq!(dirs.len(), 1);
        assert!(!dirs[0].exists(), "staging temp dir must be cleaned up");
        assert_eq!(fs::read(&existing_file).expect("read existing"), sentinel);
        assert!(!has_temp_entries(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_native_psd_exporter_five_layers_without_models() {
        let dir = make_temp_dir("native_psd_5layers");
        let layers = make_sample_layers(); // review_text = None, mask = Some(...)
        let exporter = NativePsdExporter::new();
        let plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "psd".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter
            .export(&layers, &plan, &RunContext::new())
            .expect("NativePsdExporter must export 5-layer PSD without any model");
        assert_eq!(manifest.written_files.len(), 1);
        let bytes = fs::read(&manifest.written_files[0]).expect("read psd");
        let info = inspect_psd_bytes(&bytes).expect("inspect 5-layer psd");

        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"]
        );
        assert!(info.layers[0].visible && info.layers[0].opacity == 255);
        assert!(info.layers[1].visible && info.layers[1].opacity == 0);
        assert!(info.layers[2].visible && info.layers[2].opacity == 255);
        assert!(!info.layers[3].visible && info.layers[3].flags == 0x02);
        assert!(!info.layers[4].visible && info.layers[4].flags == 0x02);

        // Both -2 mask channels contain valid 0 and 255 values
        for idx in [1, 2] {
            let m = info.layers[idx].mask_image.as_ref().expect("mask channel");
            assert_eq!(m, layers.mask.as_ref().unwrap());
            assert!(m.as_raw().iter().any(|&v| v == 0));
            assert!(m.as_raw().iter().any(|&v| v == 255));
        }

        // Preview image equals flattened pixel-for-pixel
        assert_eq!(info.preview_image, layers.flattened);
        assert!(!has_temp_entries(&dir));

        let _ = fs::remove_dir_all(&dir);
    }
}
