use crate::ort_session::CoreError;
use crate::split::{load_page_rgb, CropRegion, PageRef};
use image::{ColorType, GrayImage, ImageEncoder, RgbImage};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Cursor, Read, Seek, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use std::path::{Component, Path, PathBuf};

pub const REMAKE_WORKSPACE_DIR: &str = "remake";
pub const MATCH_STATE_FILENAME: &str = "match_state.json";
const MRP_MAGIC: &[u8; 4] = b"MRP1";
const MAX_MRP_CHUNK_BYTES: usize = 256 * 1024 * 1024;
static MRP_TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistedMatchEntry {
    pub raw_relative_path: PathBuf,
    pub raw_region: CropRegion,
    pub matched_relative_path: Option<PathBuf>,
    pub matched_region: Option<CropRegion>,
    pub similarity: Option<f32>,
    pub source: crate::domain::types::MatchSource,
    #[serde(default)]
    pub locked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedExcludedKey {
    pub relative_path: PathBuf,
    pub region: CropRegion,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistedMatchState {
    pub version: u32,
    pub candidate_dir: PathBuf,
    pub items: Vec<PersistedMatchEntry>,
    #[serde(default)]
    pub excluded: Vec<PersistedExcludedKey>,
}

pub fn match_state_path(raw_root: &Path) -> PathBuf {
    raw_root
        .join(REMAKE_WORKSPACE_DIR)
        .join(MATCH_STATE_FILENAME)
}

fn swap_temp_file(tmp_path: &Path, dest: &Path) -> Result<(), CoreError> {
    if !dest.exists() {
        if let Err(err) = fs::rename(tmp_path, dest) {
            let _ = fs::remove_file(tmp_path);
            return Err(err.into());
        }
        return Ok(());
    }
    let nonce = MRP_TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    let backup = dest.with_file_name(format!(".bak_{name}_{}_{nonce}", std::process::id()));
    if let Err(err) = fs::rename(dest, &backup) {
        let _ = fs::remove_file(tmp_path);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(tmp_path, dest) {
        let _ = fs::rename(&backup, dest);
        let _ = fs::remove_file(tmp_path);
        return Err(err.into());
    }
    let _ = fs::remove_file(&backup);
    Ok(())
}

pub fn save_match_state(raw_root: &Path, state: &PersistedMatchState) -> Result<PathBuf, CoreError> {
    let path = match_state_path(raw_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| CoreError::InvalidInput(format!("匹配状态序列化失败: {e}")))?;
    let nonce = MRP_TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(
        ".tmp_{MATCH_STATE_FILENAME}_{}_{}",
        std::process::id(),
        nonce
    ));
    {
        let mut f = fs::File::create(&tmp_path)?;
        if let Err(err) = f.write_all(json.as_bytes()).and_then(|_| f.sync_all()) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
    }
    swap_temp_file(&tmp_path, &path)?;
    Ok(path)
}

pub fn load_match_state(raw_root: &Path) -> Result<Option<PersistedMatchState>, CoreError> {
    let path = match_state_path(raw_root);
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path)?;
    let parsed = serde_json::from_str::<PersistedMatchState>(&text)
        .map_err(|e| CoreError::InvalidInput(format!("匹配状态反序列化失败: {e}")))?;
    Ok(Some(parsed))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProjectMeta {
    pub version: u32,
    pub raw_path: PathBuf,
    pub raw_region: CropRegion,
    pub top_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub saved_png_path: Option<PathBuf>,
    pub edited: bool,
    #[serde(default)]
    pub issue_pixel_count: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct LoadedProjectLayers {
    pub meta: ProjectMeta,
    pub base: RgbImage,
    pub top: RgbImage,
    pub mask: GrayImage,
    pub review_text: Option<GrayImage>,
}

#[derive(Debug, Clone)]
pub struct LoadedProject {
    pub meta: ProjectMeta,
    pub base: RgbImage,
    pub top: RgbImage,
    pub mask: GrayImage,
    pub review_text: Option<GrayImage>,
    pub flattened: RgbImage,
}

fn page_stem(raw_page: &PageRef) -> String {
    if !raw_page.display_name.is_empty() {
        return raw_page.display_name.clone();
    }
    let stem = raw_page
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("page");
    match raw_page.region {
        CropRegion::Full => stem.to_string(),
        CropRegion::RightHalf => format!("{stem}_1"),
        CropRegion::LeftHalf => format!("{stem}_2"),
    }
}

fn rel_parent(raw_page: &PageRef) -> PathBuf {
    let mut out = PathBuf::new();
    if let Some(parent) = raw_page.relative_path.parent() {
        for comp in parent.components() {
            if let Component::Normal(part) = comp {
                out.push(part);
            }
        }
    }
    out
}

pub fn project_path_for_page(raw_root: &Path, raw_page: &PageRef) -> PathBuf {
    raw_root
        .join(REMAKE_WORKSPACE_DIR)
        .join("remake_projects")
        .join(rel_parent(raw_page))
        .join(format!("{}.mrp", page_stem(raw_page)))
}

pub fn legacy_project_path_for_page(raw_root: &Path, raw_page: &PageRef) -> PathBuf {
    raw_root
        .join("remake_projects")
        .join(rel_parent(raw_page))
        .join(format!("{}.mrp", page_stem(raw_page)))
}

pub fn resolve_existing_project_path(raw_root: &Path, raw_page: &PageRef) -> PathBuf {
    let new_path = project_path_for_page(raw_root, raw_page);
    if new_path.is_file() {
        return new_path;
    }
    let legacy = legacy_project_path_for_page(raw_root, raw_page);
    if legacy.is_file() {
        return legacy;
    }
    new_path
}

pub fn output_png_path_for_page(raw_root: &Path, raw_page: &PageRef) -> PathBuf {
    raw_root
        .join(REMAKE_WORKSPACE_DIR)
        .join("remake_output")
        .join(rel_parent(raw_page))
        .join(format!("{}.png", page_stem(raw_page)))
}

fn encode_gray_png(img: &GrayImage) -> Result<Vec<u8>, CoreError> {
    let mut buf = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut buf);
    encoder.write_image(img.as_raw(), img.width(), img.height(), ColorType::L8.into())?;
    Ok(buf)
}

fn encode_rgb_png(img: &RgbImage) -> Result<Vec<u8>, CoreError> {
    let mut buf = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new_with_quality(
        &mut buf,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    );
    encoder.write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        ColorType::Rgb8.into(),
    )?;
    Ok(buf)
}

fn decode_gray_png(bytes: &[u8]) -> Result<GrayImage, CoreError> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)?;
    Ok(img.to_luma8())
}

fn decode_rgb_png(bytes: &[u8]) -> Result<RgbImage, CoreError> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)?;
    Ok(img.to_rgb8())
}

pub fn composite_direct_overlay(base: &RgbImage, top: &RgbImage, mask: &GrayImage) -> RgbImage {
    if top.dimensions() != base.dimensions() || mask.dimensions() != base.dimensions() {
        return base.clone();
    }
    let (w, h) = base.dimensions();
    let mut out = base.clone();
    let b_raw = base.as_raw();
    let t_raw = top.as_raw();
    let m_raw = mask.as_raw();
    let o_raw = out.as_mut();
    let px_count = (w as usize) * (h as usize);
    for (i, &m) in m_raw.iter().take(px_count).enumerate() {

        let off = i * 3;
        if m == 255 {
            o_raw[off] = t_raw[off];
            o_raw[off + 1] = t_raw[off + 1];
            o_raw[off + 2] = t_raw[off + 2];
        } else if m == 0 {
            o_raw[off] = b_raw[off];
            o_raw[off + 1] = b_raw[off + 1];
            o_raw[off + 2] = b_raw[off + 2];
        } else {
            let a = m as u32;
            let inv = 255 - a;
            o_raw[off] = ((b_raw[off] as u32 * inv + t_raw[off] as u32 * a + 127) / 255) as u8;
            o_raw[off + 1] =
                ((b_raw[off + 1] as u32 * inv + t_raw[off + 1] as u32 * a + 127) / 255) as u8;
            o_raw[off + 2] =
                ((b_raw[off + 2] as u32 * inv + t_raw[off + 2] as u32 * a + 127) / 255) as u8;
        }
    }
    out
}

fn region_to_str(r: CropRegion) -> &'static str {
    match r {
        CropRegion::Full => "full",
        CropRegion::LeftHalf => "left",
        CropRegion::RightHalf => "right",
    }
}

fn str_to_region(s: &str) -> CropRegion {
    match s {
        "left" => CropRegion::LeftHalf,
        "right" => CropRegion::RightHalf,
        _ => CropRegion::Full,
    }
}

fn sanitize_meta_path_str(path: &Path) -> std::borrow::Cow<'_, str> {
    let s = path.to_string_lossy();
    if !s.contains(['\r', '\n']) {
        return s;
    }
    std::borrow::Cow::Owned(s.chars().filter(|&c| c != '\r' && c != '\n').collect())
}

fn parse_meta_path(val: &str) -> PathBuf {
    if !val.contains(['\r', '\n']) {
        return PathBuf::from(val);
    }
    let clean: String = val.chars().filter(|&c| c != '\r' && c != '\n').collect();
    PathBuf::from(clean)
}

fn encode_meta(meta: &ProjectMeta) -> Vec<u8> {
    let mut out = String::new();
    out.push_str(&format!("version={}\n", meta.version));
    out.push_str(&format!("raw_path={}\n", sanitize_meta_path_str(&meta.raw_path)));
    out.push_str(&format!("raw_region={}\n", region_to_str(meta.raw_region)));
    if let Some(p) = &meta.top_path {
        out.push_str(&format!("top_path={}\n", sanitize_meta_path_str(p)));
    }
    out.push_str(&format!("width={}\n", meta.width));
    out.push_str(&format!("height={}\n", meta.height));
    if let Some(p) = &meta.saved_png_path {
        out.push_str(&format!("saved_png_path={}\n", sanitize_meta_path_str(p)));
    }
    out.push_str(&format!("edited={}\n", if meta.edited { 1 } else { 0 }));
    if let Some(cnt) = meta.issue_pixel_count {
        out.push_str(&format!("issue_pixels={cnt}\n"));
    }
    out.into_bytes()
}

fn decode_meta(bytes: &[u8]) -> Result<ProjectMeta, CoreError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CoreError::InvalidInput(format!("工程元数据 UTF-8 损坏: {e}")))?;
    let mut version = 1u32;
    let mut raw_path = PathBuf::new();
    let mut raw_region = CropRegion::Full;
    let mut top_path = None;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut saved_png_path = None;
    let mut edited = false;
    let mut issue_pixel_count = None;
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "version" => version = v.parse().unwrap_or(1),
                "raw_path" => raw_path = parse_meta_path(v),
                "raw_region" => raw_region = str_to_region(v),
                "top_path" if !v.is_empty() => top_path = Some(parse_meta_path(v)),
                "width" => width = v.parse().unwrap_or(0),
                "height" => height = v.parse().unwrap_or(0),
                "saved_png_path" if !v.is_empty() => saved_png_path = Some(parse_meta_path(v)),
                "edited" => edited = v == "1" || v == "true",
                "issue_pixels" => issue_pixel_count = v.parse().ok(),
                _ => {}
            }
        }
    }
    if raw_path.as_os_str().is_empty() || width == 0 || height == 0 {
        return Err(CoreError::InvalidInput("工程元数据缺少必要字段".to_string()));
    }
    Ok(ProjectMeta {
        version,
        raw_path,
        raw_region,
        top_path,
        width,
        height,
        saved_png_path,
        edited,
        issue_pixel_count,
    })
}

pub fn save_lightweight_project(
    path: &Path,
    meta: &ProjectMeta,
    top: &RgbImage,
    mask: &GrayImage,
    review_text: Option<&GrayImage>,
) -> Result<(), CoreError> {
    if top.dimensions() != (meta.width, meta.height)
        || mask.dimensions() != (meta.width, meta.height)
        || review_text.is_some_and(|rt| rt.dimensions() != (meta.width, meta.height))
    {
        return Err(CoreError::InvalidInput(
            "轻量化工程保存失败：图层尺寸与元数据不一致".to_string(),
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let meta_bytes = encode_meta(meta);
    let mask_bytes = encode_gray_png(mask)?;
    let review_bytes = match review_text {
        Some(rt) => encode_gray_png(rt)?,
        None => Vec::new(),
    };
    let top_bytes = encode_rgb_png(top)?;

    let nonce = MRP_TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "project.mrp".to_string());
    let tmp_path = path.with_file_name(format!(".tmp_{file_name}_{ts}_{nonce}"));
    struct TempGuard<'a>(&'a Path, bool);
    impl Drop for TempGuard<'_> {
        fn drop(&mut self) {
            if !self.1 {
                let _ = fs::remove_file(self.0);
            }
        }
    }
    let mut tmp_guard = TempGuard(&tmp_path, false);
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(MRP_MAGIC)?;
        for chunk in [&meta_bytes, &mask_bytes, &review_bytes, &top_bytes] {
            let len = u32::try_from(chunk.len())
                .map_err(|_| CoreError::InvalidInput("工程块体积超过 4GB 上限".to_string()))?;
            f.write_all(&len.to_le_bytes())?;
            if !chunk.is_empty() {
                f.write_all(chunk)?;
            }
        }
        f.sync_all()?;
    }
    swap_temp_file(&tmp_path, path)?;
    tmp_guard.1 = true;
    Ok(())
}

fn read_chunk_bounded<R: Read>(reader: &mut R, max_remaining: Option<u64>) -> Result<Vec<u8>, CoreError> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len_u64 = u32::from_le_bytes(len_buf) as u64;
    if len_u64 > MAX_MRP_CHUNK_BYTES as u64 {
        return Err(CoreError::InvalidInput(format!(
            "工程块长度异常（{} 字节），超过安全上限 {} 字节",
            len_u64, MAX_MRP_CHUNK_BYTES
        )));
    }
    if let Some(remaining) = max_remaining {
        let payload_limit = remaining.saturating_sub(4);
        if len_u64 > payload_limit {
            return Err(CoreError::InvalidInput(format!(
                "工程块长度异常（{} 字节），超过文件剩余长度 {} 字节",
                len_u64, payload_limit
            )));
        }
    }
    let len = len_u64 as usize;
    let mut data = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut data)?;
    }
    Ok(data)
}

pub fn read_project_meta(path: &Path) -> Result<ProjectMeta, CoreError> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|_| {
        CoreError::InvalidInput(format!("无效的轻量化工程文件头: {}", path.display()))
    })?;
    if &magic != MRP_MAGIC {
        return Err(CoreError::InvalidInput(format!(
            "无效的轻量化工程文件头: {}",
            path.display()
        )));
    }
    let total_len = file.metadata().ok().map(|m| m.len());
    let rem = total_len.and_then(|t| file.stream_position().ok().map(|p| t.saturating_sub(p)));
    let meta_bytes = read_chunk_bounded(&mut file, rem)?;
    decode_meta(&meta_bytes)
}

pub fn compute_project_issue_pixels(path: &Path) -> Result<usize, CoreError> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|_| {
        CoreError::InvalidInput(format!("无效的轻量化工程文件头: {}", path.display()))
    })?;
    if &magic != MRP_MAGIC {
        return Err(CoreError::InvalidInput(format!(
            "无效的轻量化工程文件头: {}",
            path.display()
        )));
    }
    let total_len = file.metadata().ok().map(|m| m.len());
    let rem = total_len.and_then(|t| file.stream_position().ok().map(|p| t.saturating_sub(p)));
    let meta_bytes = read_chunk_bounded(&mut file, rem)?;
    let meta = decode_meta(&meta_bytes)?;
    if let Some(cnt) = meta.issue_pixel_count {
        return Ok(cnt);
    }

    let rem = file.metadata().ok().map(|m| m.len()).and_then(|t| file.stream_position().ok().map(|p| t.saturating_sub(p)));
    let mask_bytes = read_chunk_bounded(&mut file, rem)?;
    let rem = file.metadata().ok().map(|m| m.len()).and_then(|t| file.stream_position().ok().map(|p| t.saturating_sub(p)));
    let review_bytes = read_chunk_bounded(&mut file, rem)?;
    let rem = file.metadata().ok().map(|m| m.len()).and_then(|t| file.stream_position().ok().map(|p| t.saturating_sub(p)));
    let top_bytes = read_chunk_bounded(&mut file, rem)?;
    if review_bytes.is_empty() {
        return Ok(0);
    }





    let raw_ref = PageRef {
        path: meta.raw_path.clone(),
        region: meta.raw_region,
        display_name: String::new(),
        source_root_id: String::new(),
        relative_path: PathBuf::new(),
        content_fingerprint: None,
    };
    let ((base_res, top_res), (mask_res, review_res)) = rayon::join(
        || rayon::join(|| load_page_rgb(&raw_ref), || decode_rgb_png(&top_bytes)),
        || {
            rayon::join(
                || decode_gray_png(&mask_bytes),
                || {
                    if review_bytes.is_empty() {
                        Ok(None)
                    } else {
                        decode_gray_png(&review_bytes).map(Some)
                    }
                },
            )
        },
    );
    let base = base_res?;
    let top = top_res?;
    let mask = mask_res?;
    let review_text = review_res?;
    if base.dimensions() != (meta.width, meta.height)
        || top.dimensions() != (meta.width, meta.height)
        || mask.dimensions() != (meta.width, meta.height)
        || review_text
            .as_ref()
            .is_none_or(|rt| rt.dimensions() != (meta.width, meta.height))
    {
        return Err(CoreError::InvalidInput(
            "轻量化工程与底图尺寸不一致（原图可能已被替换）".to_string(),
        ));
    }

    let Some(review_text) = review_text else {
        return Ok(0);
    };
    let issue_mask = crate::overlay_quality::audit_issue_mask(&base, &top, &mask, &review_text);
    Ok(issue_mask.as_raw().iter().filter(|&&v| v > 0).count())
}

pub fn load_lightweight_project_layers(path: &Path) -> Result<LoadedProjectLayers, CoreError> {
    let bytes = fs::read(path)?;
    if bytes.len() < 4 || &bytes[..4] != MRP_MAGIC {
        return Err(CoreError::InvalidInput(format!(
            "无效的轻量化工程文件头: {}",
            path.display()
        )));
    }
    let mut cursor = Cursor::new(&bytes[4..]);
    let rem = (cursor.get_ref().len() as u64).saturating_sub(cursor.position());
    let meta_bytes = read_chunk_bounded(&mut cursor, Some(rem))?;
    let rem = (cursor.get_ref().len() as u64).saturating_sub(cursor.position());
    let mask_bytes = read_chunk_bounded(&mut cursor, Some(rem))?;
    let rem = (cursor.get_ref().len() as u64).saturating_sub(cursor.position());
    let review_bytes = read_chunk_bounded(&mut cursor, Some(rem))?;
    let rem = (cursor.get_ref().len() as u64).saturating_sub(cursor.position());
    let top_bytes = read_chunk_bounded(&mut cursor, Some(rem))?;

    let meta = decode_meta(&meta_bytes)?;

    let _has_review: Option<usize> = if review_bytes.is_empty() {
        None
    } else {
        Some(review_bytes.len())
    };


    let raw_ref = PageRef {
        path: meta.raw_path.clone(),
        region: meta.raw_region,
        display_name: String::new(),
        source_root_id: String::new(),
        relative_path: PathBuf::new(),
        content_fingerprint: None,
    };
    let ((base_res, top_res), (mask_res, review_res)) = rayon::join(
        || rayon::join(|| load_page_rgb(&raw_ref), || decode_rgb_png(&top_bytes)),
        || {
            rayon::join(
                || decode_gray_png(&mask_bytes),
                || {
                    if review_bytes.is_empty() {
                        Ok(None)
                    } else {
                        decode_gray_png(&review_bytes).map(Some)
                    }
                },
            )
        },
    );
    let base = base_res?;
    let top = top_res?;
    let mask = mask_res?;
    let review_text = review_res?;
    if base.dimensions() != (meta.width, meta.height)
        || top.dimensions() != (meta.width, meta.height)
        || mask.dimensions() != (meta.width, meta.height)
        || review_text
            .as_ref()
            .is_some_and(|rt| rt.dimensions() != (meta.width, meta.height))
    {
        return Err(CoreError::InvalidInput(
            "轻量化工程与底图尺寸不一致（原图可能已被替换）".to_string(),
        ));
    }


    Ok(LoadedProjectLayers {
        meta,
        base,
        top,
        mask,
        review_text,

    })
}

pub fn load_lightweight_project(path: &Path) -> Result<LoadedProject, CoreError> {
    let layers = load_lightweight_project_layers(path)?;
    let flattened = composite_direct_overlay(&layers.base, &layers.top, &layers.mask);

    Ok(LoadedProject {
        meta: layers.meta,
        base: layers.base,
        top: layers.top,
        mask: layers.mask,
        review_text: layers.review_text,
        flattened,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn read_chunk_rejects_oversized_and_truncated_lengths() {
        let oversized = (MAX_MRP_CHUNK_BYTES as u32 + 1).to_le_bytes();
        let mut cursor = Cursor::new(oversized.as_slice());
        assert!(read_chunk_bounded(&mut cursor, None).is_err());

        let max_u32 = u32::MAX.to_le_bytes();
        let mut cursor_max = Cursor::new(max_u32.as_slice());
        assert!(read_chunk_bounded(&mut cursor_max, None).is_err());

        let tmp = std::env::temp_dir().join(format!(
            "mrp_corrupt_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let bad_mrp = tmp.join("bad.mrp");
        let mut bad_bytes = Vec::from(*MRP_MAGIC);
        bad_bytes.extend_from_slice(&1024u32.to_le_bytes());
        bad_bytes.extend_from_slice(b"short");
        fs::write(&bad_mrp, &bad_bytes).unwrap();
        assert!(read_project_meta(&bad_mrp).is_err());
        assert!(load_lightweight_project_layers(&bad_mrp).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn roundtrip_lightweight_mrp_project_is_pixel_exact() {
        let tmp = std::env::temp_dir().join(format!(
            "mrp_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let raw_path = tmp.join("page_001.png");
        let base = RgbImage::from_fn(32, 24, |x, y| Rgb([x as u8 * 4, y as u8 * 8, 200]));
        base.save(&raw_path).unwrap();

        let top = RgbImage::from_fn(32, 24, |x, y| Rgb([250 - x as u8 * 3, 20, y as u8 * 5]));
        let mut mask = GrayImage::from_pixel(32, 24, Luma([0]));
        for y in 4..16 {
            for x in 6..22 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let review = GrayImage::from_fn(32, 24, |x, _| Luma([if x > 16 { 255 } else { 0 }]));

        let mrp_path = tmp.join("remake_projects").join("page_001.mrp");
        let meta = ProjectMeta {
            version: 1,
            raw_path: raw_path.clone(),
            raw_region: CropRegion::Full,
            top_path: Some(tmp.join("top_001.png")),
            width: 32,
            height: 24,
            saved_png_path: Some(tmp.join("remake_output").join("page_001.png")),
            edited: true,
            issue_pixel_count: None,
        };
        save_lightweight_project(&mrp_path, &meta, &top, &mask, Some(&review)).unwrap();
        let loaded = load_lightweight_project(&mrp_path).unwrap();
        assert_eq!(loaded.meta, meta);
        assert_eq!(loaded.base.as_raw(), base.as_raw());
        assert_eq!(loaded.top.as_raw(), top.as_raw());
        assert_eq!(loaded.mask.as_raw(), mask.as_raw());
        assert_eq!(loaded.review_text.unwrap().as_raw(), review.as_raw());
        // Spot check pixel provenance in flattened
        assert_eq!(loaded.flattened.get_pixel(10, 10), top.get_pixel(10, 10));
        assert_eq!(loaded.flattened.get_pixel(1, 1), base.get_pixel(1, 1));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue_pixel_count_roundtrip_and_legacy_compat() {
        let tmp = std::env::temp_dir().join(format!(
            "mrp_issue_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let raw_path = tmp.join("page_002.png");
        let base = RgbImage::from_pixel(32, 24, Rgb([240, 240, 240]));
        base.save(&raw_path).unwrap();

        let top = RgbImage::from_pixel(32, 24, Rgb([20, 20, 20]));
        let mask = GrayImage::from_pixel(32, 24, Luma([0]));
        let review = GrayImage::from_pixel(32, 24, Luma([255]));

        let mrp_with_count = tmp.join("with_count.mrp");
        let meta = ProjectMeta {
            version: 1,
            raw_path: raw_path.clone(),
            raw_region: CropRegion::Full,
            top_path: None,
            width: 32,
            height: 24,
            saved_png_path: None,
            edited: false,
            issue_pixel_count: Some(42),
        };
        save_lightweight_project(&mrp_with_count, &meta, &top, &mask, Some(&review)).unwrap();
        let read_meta = read_project_meta(&mrp_with_count).unwrap();
        assert_eq!(read_meta, meta);
        assert_eq!(read_meta.issue_pixel_count, Some(42));
        assert_eq!(compute_project_issue_pixels(&mrp_with_count).unwrap(), 42);

        let legacy_bytes = format!(
            "version=1\nraw_path={}\nraw_region=full\nwidth=32\nheight=24\nedited=0\n",
            raw_path.display()
        );
        let decoded_legacy = decode_meta(legacy_bytes.as_bytes()).unwrap();
        assert_eq!(decoded_legacy.issue_pixel_count, None);

        let mrp_legacy = tmp.join("legacy.mrp");
        let legacy_meta = ProjectMeta {
            issue_pixel_count: None,
            ..meta
        };
        save_lightweight_project(&mrp_legacy, &legacy_meta, &top, &mask, Some(&review)).unwrap();
        assert_eq!(
            read_project_meta(&mrp_legacy).unwrap().issue_pixel_count,
            None
        );
        let expected = crate::overlay_quality::audit_issue_mask(&base, &top, &mask, &review)
            .as_raw()
            .iter()
            .filter(|&&v| v > 0)
            .count();
        assert_eq!(compute_project_issue_pixels(&mrp_legacy).unwrap(), expected);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn project_and_output_paths_live_under_remake_workspace() {
        let raw_root = PathBuf::from("raw_manga");
        let page = PageRef {
            path: raw_root.join("ch1/001.png"),
            region: CropRegion::Full,
            display_name: "001".to_string(),
            source_root_id: "default".to_string(),
            relative_path: PathBuf::from("ch1/001.png"),
            content_fingerprint: None,
        };

        assert_eq!(
            project_path_for_page(&raw_root, &page),
            raw_root
                .join(REMAKE_WORKSPACE_DIR)
                .join("remake_projects")
                .join("ch1")
                .join("001.mrp")
        );
        assert_eq!(
            output_png_path_for_page(&raw_root, &page),
            raw_root
                .join(REMAKE_WORKSPACE_DIR)
                .join("remake_output")
                .join("ch1")
                .join("001.png")
        );
        assert_eq!(
            legacy_project_path_for_page(&raw_root, &page),
            raw_root.join("remake_projects").join("ch1").join("001.mrp")
        );
    }

    #[test]
    fn resolve_existing_project_path_supports_legacy_and_prefers_new() {
        let tmp = std::env::temp_dir().join(format!(
            "mrp_resolve_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let page = PageRef {
            path: tmp.join("001.png"),
            region: CropRegion::Full,
            display_name: "001".to_string(),
            source_root_id: "default".to_string(),
            relative_path: PathBuf::from("001.png"),
            content_fingerprint: None,
        };

        let new_path = project_path_for_page(&tmp, &page);
        let legacy_path = legacy_project_path_for_page(&tmp, &page);

        assert_eq!(resolve_existing_project_path(&tmp, &page), new_path);

        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        fs::write(&legacy_path, b"legacy").unwrap();
        assert_eq!(resolve_existing_project_path(&tmp, &page), legacy_path);

        fs::create_dir_all(new_path.parent().unwrap()).unwrap();
        fs::write(&new_path, b"new").unwrap();
        assert_eq!(resolve_existing_project_path(&tmp, &page), new_path);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn match_state_roundtrip_and_absent_returns_none() {
        let tmp = std::env::temp_dir().join(format!(
            "match_state_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        assert_eq!(load_match_state(&tmp).unwrap(), None);

        let state = PersistedMatchState {
            version: 1,
            candidate_dir: tmp.join("cand"),
            items: vec![
                PersistedMatchEntry {
                    raw_relative_path: PathBuf::from("ch1/001.png"),
                    raw_region: CropRegion::Full,
                    matched_relative_path: Some(PathBuf::from("ch1/001_cn.png")),
                    matched_region: Some(CropRegion::RightHalf),
                    similarity: Some(0.9375),
                    source: crate::domain::types::MatchSource::Manual,
                    locked: true,
                },
                PersistedMatchEntry {
                    raw_relative_path: PathBuf::from("ch1/002.png"),
                    raw_region: CropRegion::LeftHalf,
                    matched_relative_path: None,
                    matched_region: None,
                    similarity: None,
                    source: crate::domain::types::MatchSource::Auto,
                    locked: false,
                },
            ],
            excluded: vec![PersistedExcludedKey {
                relative_path: PathBuf::from("ch1/002.png"),
                region: CropRegion::LeftHalf,
            }],
        };

        let saved_path = save_match_state(&tmp, &state).unwrap();
        assert_eq!(
            saved_path,
            tmp.join(REMAKE_WORKSPACE_DIR).join(MATCH_STATE_FILENAME)
        );
        assert!(saved_path.is_file());
        assert!(!saved_path.with_extension("json.tmp").exists());

        let loaded = load_match_state(&tmp).unwrap();
        assert_eq!(loaded, Some(state));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rel_parent_sanitizes_traversal_and_absolute_paths() {
        let raw_root = PathBuf::from("raw_manga");
        let traversal_page = PageRef {
            path: raw_root.join("001.png"),
            region: CropRegion::Full,
            display_name: "001".to_string(),
            source_root_id: "default".to_string(),
            relative_path: PathBuf::from("../../outside/ch1/001.png"),
            content_fingerprint: None,
        };
        let proj = project_path_for_page(&raw_root, &traversal_page);
        let out_png = output_png_path_for_page(&raw_root, &traversal_page);
        assert!(proj.starts_with(raw_root.join(REMAKE_WORKSPACE_DIR).join("remake_projects")));
        assert!(out_png.starts_with(raw_root.join(REMAKE_WORKSPACE_DIR).join("remake_output")));
        assert!(!proj.components().any(|c| matches!(c, Component::ParentDir)));
        assert!(!out_png.components().any(|c| matches!(c, Component::ParentDir)));

        let abs_page = PageRef {
            relative_path: PathBuf::from("/abs/dir/001.png"),
            ..traversal_page
        };
        let abs_proj = project_path_for_page(&raw_root, &abs_page);
        assert!(abs_proj.starts_with(raw_root.join(REMAKE_WORKSPACE_DIR).join("remake_projects")));
    }

    #[test]
    fn review_text_dimension_mismatch_rejected_and_overlay_safe() {
        let base = RgbImage::from_pixel(16, 16, Rgb([10, 20, 30]));
        let top_small = RgbImage::from_pixel(8, 8, Rgb([200, 210, 220]));
        let mask_large = GrayImage::from_pixel(32, 32, Luma([255]));
        // Dimension mismatch must return base.clone() safely without panicking
        assert_eq!(composite_direct_overlay(&base, &top_small, &mask_large), base);

        let tmp = std::env::temp_dir().join(format!(
            "mrp_review_dim_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let raw_path = tmp.join("raw.png");
        base.save(&raw_path).unwrap();

        let top = RgbImage::from_pixel(16, 16, Rgb([100, 110, 120]));
        let mask = GrayImage::from_pixel(16, 16, Luma([128]));
        let bad_review = GrayImage::from_pixel(8, 8, Luma([255]));
        let meta = ProjectMeta {
            version: 1,
            raw_path: raw_path.clone(),
            raw_region: CropRegion::Full,
            top_path: None,
            width: 16,
            height: 16,
            saved_png_path: None,
            edited: false,
            issue_pixel_count: None,
        };
        let mrp_path = tmp.join("bad_review.mrp");
        assert!(save_lightweight_project(&mrp_path, &meta, &top, &mask, Some(&bad_review)).is_err());

        // Also verify PageLayers::validate_geometry catches review_text dimension mismatch
        let layers = crate::domain::types::PageLayers {
            base: base.clone(),
            top: top.clone(),
            mask: Some(mask.clone()),
            review_text: Some(bad_review.clone()),
            flattened: base.clone(),
            reports: Vec::new(),
        };
        assert!(layers.validate_geometry().is_err());

        // And verify load_lightweight_project_layers catches a mismatched review_text inside an .mrp
        let mut raw_mrp = Vec::from(*MRP_MAGIC);
        for chunk in [
            encode_meta(&meta),
            encode_gray_png(&mask).unwrap(),
            encode_gray_png(&bad_review).unwrap(),
            encode_rgb_png(&top).unwrap(),
        ] {
            raw_mrp.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            raw_mrp.extend_from_slice(&chunk);
        }
        fs::write(&mrp_path, &raw_mrp).unwrap();
        assert!(load_lightweight_project_layers(&mrp_path).is_err());

        // Verify encode_meta strips injected newlines without altering plain paths
        let injected_meta = ProjectMeta {
            raw_path: PathBuf::from("foo\nwidth=999"),
            ..meta
        };
        let decoded = decode_meta(&encode_meta(&injected_meta)).unwrap();
        assert_eq!(decoded.width, 16);

        let _ = fs::remove_dir_all(&tmp);
    }
}
