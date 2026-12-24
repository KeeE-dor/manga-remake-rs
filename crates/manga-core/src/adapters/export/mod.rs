use crate::domain::{
    ids, ConflictPolicy, EngineError, ErrorCode, PageId, PageLayers, PipelineStage,
};
use crate::ports::{Exporter, OutputManifest, OutputPlan, RunContext};
use crate::psd_writer::{inspect_psd_bytes, write_layered_psd};
use crate::split::CropRegion;
use image::{GrayImage, ImageFormat, ImageReader, RgbImage};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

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
mod direct_image;
mod layered_dir;
mod native_psd;
#[cfg(test)]
mod tests;

pub use direct_image::ImageExporter;
pub use layered_dir::LayeredDirExporter;
pub use native_psd::NativePsdExporter;
