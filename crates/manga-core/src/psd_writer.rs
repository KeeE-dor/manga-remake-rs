use crate::ort_session::CoreError;
use image::{GrayImage, RgbImage};
#[cfg(test)]
use image::Rgb;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Parsed metadata and reconstructed pixel buffers for a single layer inside a PSD file.
#[derive(Debug, Clone)]
pub struct PsdInspectedLayer {
    pub ascii_name: String,
    pub unicode_name: Option<String>,
    pub visible: bool,
    pub opacity: u8,
    pub flags: u8,
    pub has_mask_data: bool,
    pub mask_data_len: u32,
    pub channel_ids: Vec<i16>,
    pub rgb_image: RgbImage,
    pub mask_image: Option<GrayImage>,
}

/// Full structural and pixel-level inspection result produced by [`inspect_psd_bytes`].
#[derive(Debug, Clone)]
pub struct PsdInspection {
    pub version: u16,
    pub channels: u16,
    pub height: u32,
    pub width: u32,
    pub depth: u16,
    pub color_mode: u16,
    pub color_mode_offset: usize,
    pub image_resources_offset: usize,
    pub layer_and_mask_offset: usize,
    pub layer_and_mask_len: u32,
    pub layer_info_offset: usize,
    pub layer_info_len: u32,
    pub global_mask_offset: usize,
    pub global_mask_len: u32,
    pub image_data_offset: usize,
    pub layer_count: i16,
    pub layers: Vec<PsdInspectedLayer>,
    pub preview_image: RgbImage,
}

fn write_u16_be<W: Write>(w: &mut W, v: u16) -> Result<(), CoreError> {
    w.write_all(&v.to_be_bytes())?;
    Ok(())
}

fn write_u32_be<W: Write>(w: &mut W, v: u32) -> Result<(), CoreError> {
    w.write_all(&v.to_be_bytes())?;
    Ok(())
}

fn write_i32_be<W: Write>(w: &mut W, v: i32) -> Result<(), CoreError> {
    w.write_all(&v.to_be_bytes())?;
    Ok(())
}

fn encode_pascal_string_padded(name: &str, align: usize) -> Vec<u8> {
    let raw_bytes = name.as_bytes();
    let len = raw_bytes.len().min(255) as u8;
    let mut out = Vec::with_capacity(1 + len as usize + align);
    out.push(len);
    out.extend_from_slice(&raw_bytes[..len as usize]);
    let total = 1 + len as usize;
    let rem = total % align;
    if rem != 0 {
        out.resize(total + (align - rem), 0);
    }
    out
}

fn build_luni_block(unicode_name: &str) -> Result<Vec<u8>, CoreError> {
    let utf16: Vec<u16> = unicode_name.encode_utf16().collect();
    let mut data = Vec::with_capacity(4 + utf16.len() * 2);
    write_u32_be(&mut data, utf16.len() as u32)?;
    for unit in utf16 {
        write_u16_be(&mut data, unit)?;
    }
    if data.len() % 2 != 0 {
        data.push(0);
    }
    let mut block = Vec::with_capacity(12 + data.len());
    block.extend_from_slice(b"8BIM");
    block.extend_from_slice(b"luni");
    write_u32_be(&mut block, data.len() as u32)?;
    block.extend_from_slice(&data);
    Ok(block)
}

fn build_layer_record(
    ascii_name: &str,
    unicode_name: &str,
    width: u32,
    height: u32,
    visible: bool,
    has_alpha: bool,
    has_mask: bool,
) -> Result<Vec<u8>, CoreError> {
    build_layer_record_with_opacity(ascii_name, unicode_name, width, height, visible, 255, has_alpha, has_mask)
}

#[allow(clippy::too_many_arguments)]
fn build_layer_record_with_opacity(
    ascii_name: &str,
    unicode_name: &str,
    width: u32,
    height: u32,
    visible: bool,
    opacity: u8,
    has_alpha: bool,
    has_mask: bool,
) -> Result<Vec<u8>, CoreError> {
    let mut rec = Vec::new();
    // Bounding rect: top, left, bottom, right
    let height_i32 = i32::try_from(height).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("PSD layer height {height} exceeds i32::MAX"),
        )
    })?;
    let width_i32 = i32::try_from(width).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("PSD layer width {width} exceeds i32::MAX"),
        )
    })?;
    write_i32_be(&mut rec, 0)?;
    write_i32_be(&mut rec, 0)?;
    write_i32_be(&mut rec, height_i32)?;
    write_i32_be(&mut rec, width_i32)?;

    let plane_len = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "PSD plane size overflow")
        })?;
    let channel_len_u64 = 2u64.checked_add(plane_len).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "PSD channel length overflow")
    })?;
    let channel_len = u32::try_from(channel_len_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("PSD channel length {channel_len_u64} exceeds u32::MAX"),
        )
    })?;
    let channel_count: u16 = 3 + u16::from(has_alpha) + u16::from(has_mask);
    write_u16_be(&mut rec, channel_count)?;

    if has_alpha {
        let alpha_id: i16 = -1;
        rec.extend_from_slice(&alpha_id.to_be_bytes());
        write_u32_be(&mut rec, channel_len)?;
    }
    for ch_id in [0i16, 1i16, 2i16] {
        rec.extend_from_slice(&ch_id.to_be_bytes());
        write_u32_be(&mut rec, channel_len)?;
    }
    if has_mask {
        let mask_id: i16 = -2;
        rec.extend_from_slice(&mask_id.to_be_bytes());
        write_u32_be(&mut rec, channel_len)?;
    }

    rec.extend_from_slice(b"8BIM");
    rec.extend_from_slice(b"norm");
    rec.push(opacity); // opacity
    rec.push(0); // clipping
    let flags: u8 = if visible { 0x00 } else { 0x02 }; // bit 1 set = hidden
    rec.push(flags);
    rec.push(0); // filler

    let mut extra = Vec::new();
    if has_mask {
        // Standard 20-byte Layer Mask Data
        let mut mask_data = Vec::with_capacity(20);
        write_i32_be(&mut mask_data, 0)?; // top
        write_i32_be(&mut mask_data, 0)?; // left
        write_i32_be(&mut mask_data, height_i32)?; // bottom
        write_i32_be(&mut mask_data, width_i32)?; // right
        mask_data.push(0); // default_color
        mask_data.push(0); // flags
        write_u16_be(&mut mask_data, 0)?; // padding (total = 20 bytes)
        debug_assert_eq!(mask_data.len(), 20);
        let mask_data_len = u32::try_from(mask_data.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "PSD mask_data_len exceeds u32::MAX")
        })?;
        write_u32_be(&mut extra, mask_data_len)?;
        extra.extend_from_slice(&mask_data);
    } else {
        write_u32_be(&mut extra, 0)?;
    }

    // Layer Blending Ranges Data (empty)
    write_u32_be(&mut extra, 0)?;
    // Pascal ASCII layer name padded to 4-byte boundary
    let name_bytes = encode_pascal_string_padded(ascii_name, 4);
    extra.extend_from_slice(&name_bytes);
    // Additional Layer Information: Unicode layer name (`luni`)
    let luni_block = build_luni_block(unicode_name)?;
    extra.extend_from_slice(&luni_block);

    let extra_len = u32::try_from(extra.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("PSD layer extra_len {} exceeds u32::MAX", extra.len()),
        )
    })?;
    write_u32_be(&mut rec, extra_len)?;
    rec.extend_from_slice(&extra);

    Ok(rec)
}

fn write_channel_raw<W: Write>(w: &mut W, data: &[u8]) -> Result<(), CoreError> {
    write_u16_be(w, 0)?; // compression = 0 (Raw)
    w.write_all(data)?;
    Ok(())
}

fn resize_rgb_if_needed(img: &RgbImage, width: u32, height: u32) -> RgbImage {
    if img.dimensions() == (width, height) {
        img.clone()
    } else {
        image::imageops::resize(img, width, height, image::imageops::FilterType::Triangle)
    }
}

fn resize_gray_if_needed(img: &GrayImage, width: u32, height: u32) -> GrayImage {
    if img.dimensions() == (width, height) {
        img.clone()
    } else {
        image::imageops::resize(img, width, height, image::imageops::FilterType::Nearest)
    }
}

fn extract_rgb_planes(img: &RgbImage) -> [Vec<u8>; 3] {
    let plane_len = (img.width() as usize) * (img.height() as usize);
    let mut r = Vec::with_capacity(plane_len);
    let mut g = Vec::with_capacity(plane_len);
    let mut b = Vec::with_capacity(plane_len);
    for p in img.pixels() {
        r.push(p[0]);
        g.push(p[1]);
        b.push(p[2]);
    }
    [r, g, b]
}

fn write_psd_file(
    path: &Path,
    width: u32,
    height: u32,
    layer_info_buf: &[u8],
    comp_planes: &[Vec<u8>; 3],
) -> Result<(), CoreError> {
    let layer_info_len = u32::try_from(layer_info_buf.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "PSD layer_info_len {} exceeds u32::MAX",
                layer_info_buf.len()
            ),
        )
    })?;
    let global_mask_len: u32 = 0;
    let layer_and_mask_len_u64 = 4u64
        .checked_add(u64::from(layer_info_len))
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "PSD layer_and_mask_len overflow",
            )
        })?;
    let layer_and_mask_len = u32::try_from(layer_and_mask_len_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("PSD layer_and_mask_len {layer_and_mask_len_u64} exceeds u32::MAX"),
        )
    })?;

    let file = File::create(path)?;
    let mut out = BufWriter::new(file);

    // a) File Header (26 bytes)
    out.write_all(b"8BPS")?;
    write_u16_be(&mut out, 1)?; // version
    out.write_all(&[0u8; 6])?; // reserved
    write_u16_be(&mut out, 3)?; // channels
    write_u32_be(&mut out, height)?; // height
    write_u32_be(&mut out, width)?; // width
    write_u16_be(&mut out, 8)?; // depth
    write_u16_be(&mut out, 3)?; // color_mode = RGB

    // b) Color Mode Data Section (empty)
    write_u32_be(&mut out, 0)?;
    // c) Image Resources Section (empty)
    write_u32_be(&mut out, 0)?;
    // d) Layer and Mask Information Section
    write_u32_be(&mut out, layer_and_mask_len)?;
    write_u32_be(&mut out, layer_info_len)?; // written ONCE
    out.write_all(layer_info_buf)?;
    write_u32_be(&mut out, global_mask_len)?;

    // e) Image Data Section (plane-interleaved raw RGB preview)
    write_u16_be(&mut out, 0)?; // compression = 0 (Raw)
    for plane in comp_planes {
        out.write_all(plane)?;
    }

    out.flush()?;
    Ok(())
}

/// Writes a valid Adobe Photoshop PSD (Version 1, 8-bit RGB, Big-Endian) file with
/// background layer, raw unblended top layer (with optional `-2` layer mask), optional hidden
/// `mask` reference layer (grayscale mask replicated to RGB), and composite RGB preview image data.
pub fn write_layered_psd(
    path: &Path,
    bg: &RgbImage,
    top: &RgbImage,
    mask: Option<&GrayImage>,
) -> Result<(), CoreError> {
    write_layered_psd_with_preview(path, bg, top, mask, None)
}

/// Same as [`write_layered_psd`], with an optional precomputed composite preview image.
pub fn write_layered_psd_with_preview(
    path: &Path,
    bg: &RgbImage,
    top: &RgbImage,
    mask: Option<&GrayImage>,
    preview_flattened: Option<&RgbImage>,
) -> Result<(), CoreError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let (w, h) = bg.dimensions();
    if w == 0 || h == 0 {
        return Err(CoreError::InvalidInput(
            "PSD dimensions must be > 0".to_string(),
        ));
    }

    let top_resized = resize_rgb_if_needed(top, w, h);
    let mask_resized = mask.map(|m| resize_gray_if_needed(m, w, h));

    let bg_planes = extract_rgb_planes(bg);
    let top_planes = extract_rgb_planes(&top_resized);
    let mask_plane: Option<Vec<u8>> = mask_resized.as_ref().map(|m| m.as_raw().clone());

    // Build Layer Info directly (NO duplicate inner length prefix!)
    let mut layer_info_buf = Vec::new();
    let layer_count: i16 = if mask_plane.is_some() { 3 } else { 2 };
    layer_info_buf.extend_from_slice(&layer_count.to_be_bytes());

    let bg_rec = build_layer_record("Background", "背景图层", w, h, true, false, false)?;
    let top_rec = build_layer_record(
        "Top",
        "上层图层",
        w,
        h,
        true,
        false,
        mask_plane.is_some(),
    )?;
    layer_info_buf.extend_from_slice(&bg_rec);
    layer_info_buf.extend_from_slice(&top_rec);

    if mask_plane.is_some() {
        let mask_rec = build_layer_record("MaskRef", "mask", w, h, false, false, false)?;
        layer_info_buf.extend_from_slice(&mask_rec);
    }

    // Channel Image Data strictly in layer order and channel order
    for plane in &bg_planes {
        write_channel_raw(&mut layer_info_buf, plane)?;
    }
    for plane in &top_planes {
        write_channel_raw(&mut layer_info_buf, plane)?;
    }
    if let Some(ref m_plane) = mask_plane {
        // Layer 1 channel -2 (User supplied layer mask)
        write_channel_raw(&mut layer_info_buf, m_plane)?;
        // Layer 2 (hidden reference layer): grayscale mask replicated to R, G, B
        for _ in 0..3 {
            write_channel_raw(&mut layer_info_buf, m_plane)?;
        }
    }

    // Pad layer_info to even (2-byte) boundary
    if layer_info_buf.len() % 2 != 0 {
        layer_info_buf.push(0);
    }

    let composite = match preview_flattened {
        Some(prev) => resize_rgb_if_needed(prev, w, h),
        None => crate::blend::blend_soft_alpha_opt(bg, &top_resized, mask_resized.as_ref()),
    };
    let comp_planes = extract_rgb_planes(&composite);

    write_psd_file(path, w, h, &layer_info_buf, &comp_planes)
}

/// Writes a 5-layer review PSD (Version 1, 8-bit RGB, Big-Endian) ordered bottom-to-top:
/// 0. `高清原图` (visible, `opacity = 255`, full HD original RGB)
/// 1. `汉化覆盖蒙版` (visible, `opacity = 0`, mask replicated to R/G/B + editable `-2` mask channel)
/// 2. `汉化覆盖层` (visible, `opacity = 255`, full aligned translated RGB + editable `-2` mask channel)
/// 3. `检测参考` (hidden, `flags = 0x02`, `opacity = 255`, blue RGBA with `-1` alpha = `reference`)
/// 4. `异常标记` (hidden, `flags = 0x02`, `opacity = 255`, red RGBA with `-1` alpha = `issues`)
///
/// The composite preview image data is written directly from `preview` without
/// blending the hidden overlay layers.
pub fn write_review_psd(
    path: &Path,
    bg: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    preview: &RgbImage,
    reference: &GrayImage,
    issues: &GrayImage,
) -> Result<(), CoreError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let (w, h) = bg.dimensions();
    if w == 0 || h == 0 {
        return Err(CoreError::InvalidInput(
            "PSD dimensions must be > 0".to_string(),
        ));
    }

    let plane_len = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| CoreError::InvalidInput("PSD dimensions overflow".to_string()))?;

    let top_resized = resize_rgb_if_needed(top, w, h);
    let mask_resized = resize_gray_if_needed(mask, w, h);
    let preview_resized = resize_rgb_if_needed(preview, w, h);
    let reference_resized = resize_gray_if_needed(reference, w, h);
    let issues_resized = resize_gray_if_needed(issues, w, h);

    let bg_planes = extract_rgb_planes(bg);
    let top_planes = extract_rgb_planes(&top_resized);
    let comp_planes = extract_rgb_planes(&preview_resized);

    let zero_plane = vec![0u8; plane_len];
    let full_plane = vec![255u8; plane_len];

    let mut layer_info_buf = Vec::new();
    let layer_count: i16 = 5;
    layer_info_buf.extend_from_slice(&layer_count.to_be_bytes());

    let bg_rec = build_layer_record_with_opacity("OriginalHD", "高清原图", w, h, true, 255, false, false)?;
    let mask_rec = build_layer_record_with_opacity("OverlayMask", "汉化覆盖蒙版", w, h, true, 0, false, true)?;
    let top_rec = build_layer_record_with_opacity("TranslatedOverlay", "汉化覆盖层", w, h, true, 255, false, true)?;
    let ref_rec = build_layer_record_with_opacity("DetectionRef", "检测参考", w, h, false, 255, true, false)?;
    let issues_rec = build_layer_record_with_opacity("ReviewIssues", "异常标记", w, h, false, 255, true, false)?;

    layer_info_buf.extend_from_slice(&bg_rec);
    layer_info_buf.extend_from_slice(&mask_rec);
    layer_info_buf.extend_from_slice(&top_rec);
    layer_info_buf.extend_from_slice(&ref_rec);
    layer_info_buf.extend_from_slice(&issues_rec);

    // Layer 0: 高清原图 (R, G, B)
    for plane in &bg_planes {
        write_channel_raw(&mut layer_info_buf, plane)?;
    }
    // Layer 1: 汉化覆盖蒙版 (R, G, B = mask grayscale, -2 = mask, opacity = 0)
    for _ in 0..3 {
        write_channel_raw(&mut layer_info_buf, mask_resized.as_raw())?;
    }
    write_channel_raw(&mut layer_info_buf, mask_resized.as_raw())?;

    // Layer 2: 汉化覆盖层 (R, G, B = top, -2 = mask, opacity = 255)
    for plane in &top_planes {
        write_channel_raw(&mut layer_info_buf, plane)?;
    }
    write_channel_raw(&mut layer_info_buf, mask_resized.as_raw())?;

    // Layer 3: 检测参考 (-1 alpha, R=0, G=0, B=255, hidden)
    write_channel_raw(&mut layer_info_buf, reference_resized.as_raw())?;
    write_channel_raw(&mut layer_info_buf, &zero_plane)?;
    write_channel_raw(&mut layer_info_buf, &zero_plane)?;
    write_channel_raw(&mut layer_info_buf, &full_plane)?;

    // Layer 4: 异常标记 (-1 alpha, R=255, G=0, B=0, hidden)
    write_channel_raw(&mut layer_info_buf, issues_resized.as_raw())?;
    write_channel_raw(&mut layer_info_buf, &full_plane)?;
    write_channel_raw(&mut layer_info_buf, &zero_plane)?;
    write_channel_raw(&mut layer_info_buf, &zero_plane)?;

    // Pad layer_info to even (2-byte) boundary
    if layer_info_buf.len() % 2 != 0 {
        layer_info_buf.push(0);
    }

    write_psd_file(path, w, h, &layer_info_buf, &comp_planes)
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], CoreError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CoreError::InvalidInput("PSD cursor integer overflow".to_string()))?;
        if end > self.buf.len() {
            return Err(CoreError::InvalidInput(format!(
                "PSD truncated at offset {} (needed {} bytes, total {})",
                self.pos,
                n,
                self.buf.len()
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CoreError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CoreError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, CoreError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, CoreError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, CoreError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip(&mut self, n: usize) -> Result<(), CoreError> {
        let _ = self.read_bytes(n)?;
        Ok(())
    }
}

fn reconstruct_rgb_from_planes(
    width: u32,
    height: u32,
    r: &[u8],
    g: &[u8],
    b: &[u8],
) -> Result<RgbImage, CoreError> {
    let plane_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| CoreError::InvalidInput("PSD image dimensions overflow".to_string()))?;
    if r.len() != plane_len || g.len() != plane_len || b.len() != plane_len {
        return Err(CoreError::InvalidInput(format!(
            "PSD RGB plane length mismatch (expected {plane_len}, got R={} G={} B={})",
            r.len(),
            g.len(),
            b.len()
        )));
    }
    let mut raw = Vec::with_capacity(plane_len * 3);
    for i in 0..plane_len {
        raw.push(r[i]);
        raw.push(g[i]);
        raw.push(b[i]);
    }
    RgbImage::from_raw(width, height, raw)
        .ok_or_else(|| CoreError::InvalidInput("Failed to reconstruct RGB image".to_string()))
}

/// Pure-Rust Adobe PSD v1 structural and pixel-level inspector.
/// Parses header, section offsets, layer records, ASCII/Unicode (`luni`) layer names,
/// visibility flags, channel IDs, raw RGB pixel planes, optional `-2` mask plane, and
/// composite preview image data.
pub fn inspect_psd_bytes(bytes: &[u8]) -> Result<PsdInspection, CoreError> {
    let mut c = ByteCursor::new(bytes);

    // a) Header (26 bytes)
    let sig = c.read_bytes(4)?;
    if sig != b"8BPS" {
        return Err(CoreError::InvalidInput(format!(
            "Invalid PSD signature: {sig:?}"
        )));
    }
    let version = c.read_u16()?;
    if version != 1 {
        return Err(CoreError::InvalidInput(format!(
            "Unsupported PSD version: {version}"
        )));
    }
    c.skip(6)?;
    let channels = c.read_u16()?;
    let height = c.read_u32()?;
    let width = c.read_u32()?;
    let depth = c.read_u16()?;
    let color_mode = c.read_u16()?;

    if channels != 3 || depth != 8 || color_mode != 3 {
        return Err(CoreError::InvalidInput(format!(
            "Unsupported PSD format: channels={channels}, depth={depth}, color_mode={color_mode} (expected 3, 8, 3)"
        )));
    }
    if width == 0 || height == 0 {
        return Err(CoreError::InvalidInput(
            "PSD dimensions must be > 0".to_string(),
        ));
    }

    let plane_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| CoreError::InvalidInput("PSD dimensions overflow".to_string()))?;

    // b) Color Mode Data
    let color_mode_offset = c.pos;
    let color_mode_len = c.read_u32()? as usize;
    c.skip(color_mode_len)?;

    // c) Image Resources
    let image_resources_offset = c.pos;
    let resources_len = c.read_u32()? as usize;
    c.skip(resources_len)?;

    // d) Layer and Mask Information
    let layer_and_mask_offset = c.pos;
    let layer_and_mask_len = c.read_u32()?;
    let layer_mask_end = c
        .pos
        .checked_add(layer_and_mask_len as usize)
        .ok_or_else(|| CoreError::InvalidInput("PSD layer_and_mask_len overflow".to_string()))?;
    if layer_mask_end > bytes.len() {
        return Err(CoreError::InvalidInput(format!(
            "PSD layer_and_mask section exceeds file length ({layer_mask_end} > {})",
            bytes.len()
        )));
    }

    struct RawLayerMeta {
        ascii_name: String,
        unicode_name: Option<String>,
        visible: bool,
        opacity: u8,
        flags: u8,
        has_mask_data: bool,
        mask_data_len: u32,
        channels: Vec<(i16, u32)>,
    }

    let mut layer_info_offset = c.pos;
    let mut layer_info_len: u32 = 0;
    let mut global_mask_offset = layer_mask_end;
    let mut global_mask_len: u32 = 0;
    let mut layer_count: i16 = 0;
    let mut layers = Vec::new();

    if layer_and_mask_len > 0 {
        if layer_and_mask_len < 4 {
            return Err(CoreError::InvalidInput(format!(
                "PSD layer_and_mask_len too small ({layer_and_mask_len} < 4)"
            )));
        }
        layer_info_offset = c.pos;
        layer_info_len = c.read_u32()?;
        if !layer_info_len.is_multiple_of(2) {
            return Err(CoreError::InvalidInput(format!(
                "PSD layer_info_len must be even, got {layer_info_len}"
            )));
        }
        let layer_info_end = c
            .pos
            .checked_add(layer_info_len as usize)
            .ok_or_else(|| CoreError::InvalidInput("PSD layer_info_len overflow".to_string()))?;
        if layer_info_end > layer_mask_end {
            return Err(CoreError::InvalidInput(format!(
                "PSD layer_info exceeds layer_and_mask section ({layer_info_end} > {layer_mask_end})"
            )));
        }

        if layer_info_len > 0 {
            layer_count = c.read_i16()?;
            let abs_layers = layer_count.unsigned_abs() as usize;
            let mut metas = Vec::with_capacity(abs_layers);

            for i in 0..abs_layers {
                let _top = c.read_i32()?;
                let _left = c.read_i32()?;
                let _bottom = c.read_i32()?;
                let _right = c.read_i32()?;
                let ch_count = c.read_u16()? as usize;

                let mut ch_infos = Vec::with_capacity(ch_count);
                for _ in 0..ch_count {
                    let ch_id = c.read_i16()?;
                    let ch_len = c.read_u32()?;
                    ch_infos.push((ch_id, ch_len));
                }

                let blend_sig = c.read_bytes(4)?;
                if blend_sig != b"8BIM" {
                    return Err(CoreError::InvalidInput(format!(
                        "Layer {i}: invalid blend signature {blend_sig:?} at offset {}",
                        c.pos - 4
                    )));
                }
                let _blend_mode = c.read_bytes(4)?;
                let opacity = c.read_u8()?;
                let _clipping = c.read_u8()?;
                let flags = c.read_u8()?;
                let visible = (flags & 0x02) == 0;
                let _filler = c.read_u8()?;

                let extra_len = c.read_u32()? as usize;
                let extra_end = c
                    .pos
                    .checked_add(extra_len)
                    .ok_or_else(|| CoreError::InvalidInput(format!("Layer {i}: extra_len overflow")))?;
                if extra_end > layer_info_end {
                    return Err(CoreError::InvalidInput(format!(
                        "Layer {i}: extra data exceeds layer_info ({extra_end} > {layer_info_end})"
                    )));
                }

                let mask_data_len = c.read_u32()?;
                let has_mask_data = mask_data_len > 0;
                c.skip(mask_data_len as usize)?;

                let blending_ranges_len = c.read_u32()? as usize;
                c.skip(blending_ranges_len)?;

                let name_len = c.read_u8()? as usize;
                let name_bytes = c.read_bytes(name_len)?;
                let ascii_name = String::from_utf8_lossy(name_bytes).into_owned();
                let raw_name_total = 1 + name_len;
                let name_pad = (4 - (raw_name_total % 4)) % 4;
                c.skip(name_pad)?;

                // Parse Additional Layer Information blocks (extract `luni`)
                let mut unicode_name = None;
                while c.pos + 12 <= extra_end {
                    let ali_sig = c.read_bytes(4)?;
                    if ali_sig != b"8BIM" && ali_sig != b"8B64" {
                        return Err(CoreError::InvalidInput(format!(
                            "Layer {i}: invalid Additional Layer Info signature {ali_sig:?} at offset {}",
                            c.pos - 4
                        )));
                    }
                    let ali_key = c.read_bytes(4)?;
                    let ali_len = c.read_u32()? as usize;
                    let ali_end = c
                        .pos
                        .checked_add(ali_len)
                        .ok_or_else(|| CoreError::InvalidInput(format!("Layer {i}: ALI length overflow")))?;
                    if ali_end > extra_end {
                        return Err(CoreError::InvalidInput(format!(
                            "Layer {i}: ALI block exceeds extra_end ({ali_end} > {extra_end})"
                        )));
                    }
                    if ali_key == b"luni" && ali_len >= 4 {
                        let utf16_len = c.read_u32()? as usize;
                        let needed_bytes = utf16_len.checked_mul(2).ok_or_else(|| {
                            CoreError::InvalidInput(format!("Layer {i}: luni utf16_len overflow"))
                        })?;
                        let luni_end = c.pos.checked_add(needed_bytes).ok_or_else(|| {
                            CoreError::InvalidInput(format!("Layer {i}: luni block overflow"))
                        })?;
                        if luni_end > ali_end {
                            return Err(CoreError::InvalidInput(format!(
                                "Layer {i}: luni block truncated"
                            )));
                        }
                        let mut units = Vec::with_capacity(utf16_len);
                        for _ in 0..utf16_len {
                            units.push(c.read_u16()?);
                        }
                        let decoded = String::from_utf16_lossy(&units)
                            .trim_end_matches('\0')
                            .to_string();
                        unicode_name = Some(decoded);
                    }
                    c.pos = ali_end;
                }

                if c.pos > extra_end {
                    return Err(CoreError::InvalidInput(format!(
                        "Layer {i}: parsed past extra_end"
                    )));
                }
                c.pos = extra_end;

                metas.push(RawLayerMeta {
                    ascii_name,
                    unicode_name,
                    visible,
                    opacity,
                    flags,
                    has_mask_data,
                    mask_data_len,
                    channels: ch_infos,
                });
            }

            // Read Channel Image Data strictly in layer/channel order
            for (i, meta) in metas.into_iter().enumerate() {
                let mut r_plane: Option<&[u8]> = None;
                let mut g_plane: Option<&[u8]> = None;
                let mut b_plane: Option<&[u8]> = None;
                let mut m_plane: Option<&[u8]> = None;
                let mut channel_ids = Vec::with_capacity(meta.channels.len());

                for (ch_id, ch_len) in meta.channels {
                    let ch_end = c
                        .pos
                        .checked_add(ch_len as usize)
                        .ok_or_else(|| CoreError::InvalidInput(format!("Layer {i} ch {ch_id}: length overflow")))?;
                    if ch_end > layer_info_end {
                        return Err(CoreError::InvalidInput(format!(
                            "Layer {i} ch {ch_id}: exceeds layer_info ({ch_end} > {layer_info_end})"
                        )));
                    }
                    let compression = c.read_u16()?;
                    if compression != 0 {
                        return Err(CoreError::InvalidInput(format!(
                            "Layer {i} ch {ch_id}: unsupported compression {compression} (expected 0 raw)"
                        )));
                    }
                    let expected_ch_len = 2usize.checked_add(plane_len).ok_or_else(|| {
                        CoreError::InvalidInput("PSD channel length overflow".to_string())
                    })?;
                    if ch_len as usize != expected_ch_len {
                        return Err(CoreError::InvalidInput(format!(
                            "Layer {i} ch {ch_id}: channel length mismatch (got {ch_len}, expected {expected_ch_len})"
                        )));
                    }
                    let data = c.read_bytes(plane_len)?;
                    match ch_id {
                        0 => r_plane = Some(data),
                        1 => g_plane = Some(data),
                        2 => b_plane = Some(data),
                        -2 => m_plane = Some(data),
                        _ => {}
                    }
                    channel_ids.push(ch_id);
                }

                let (Some(r), Some(g), Some(b)) = (r_plane, g_plane, b_plane) else {
                    return Err(CoreError::InvalidInput(format!(
                        "Layer {i}: missing RGB channel planes (found {channel_ids:?})"
                    )));
                };
                let rgb_image = reconstruct_rgb_from_planes(width, height, r, g, b)?;
                let mask_image = match m_plane {
                    Some(m) => Some(GrayImage::from_raw(width, height, m.to_vec()).ok_or_else(
                        || CoreError::InvalidInput(format!("Layer {i}: failed to reconstruct mask")),
                    )?),
                    None => None,
                };

                layers.push(PsdInspectedLayer {
                    ascii_name: meta.ascii_name,
                    unicode_name: meta.unicode_name,
                    visible: meta.visible,
                    opacity: meta.opacity,
                    flags: meta.flags,
                    has_mask_data: meta.has_mask_data,
                    mask_data_len: meta.mask_data_len,
                    channel_ids,
                    rgb_image,
                    mask_image,
                });
            }
        }

        // Advance past any even padding byte in layer_info
        c.pos = layer_info_end;

        // Global Layer Mask Info
        if c.pos.checked_add(4).is_some_and(|end| end <= layer_mask_end) {
            global_mask_offset = c.pos;
            global_mask_len = c.read_u32()?;
            let global_mask_end = c
                .pos
                .checked_add(global_mask_len as usize)
                .ok_or_else(|| {
                    CoreError::InvalidInput("PSD global_mask_len overflow".to_string())
                })?;
            if global_mask_end > layer_mask_end {
                return Err(CoreError::InvalidInput(format!(
                    "PSD global_mask exceeds layer_and_mask section ({global_mask_end} > {layer_mask_end})"
                )));
            }
            c.skip(global_mask_len as usize)?;
        }
        c.pos = layer_mask_end;
    }

    // e) Image Data Section (composite preview)
    let image_data_offset = c.pos;
    let img_compression = c.read_u16()?;
    if img_compression != 0 {
        return Err(CoreError::InvalidInput(format!(
            "Unsupported Image Data compression: {img_compression} (expected 0 raw)"
        )));
    }
    let comp_r = c.read_bytes(plane_len)?;
    let comp_g = c.read_bytes(plane_len)?;
    let comp_b = c.read_bytes(plane_len)?;
    let preview_image = reconstruct_rgb_from_planes(width, height, comp_r, comp_g, comp_b)?;

    Ok(PsdInspection {
        version,
        channels,
        height,
        width,
        depth,
        color_mode,
        color_mode_offset,
        image_resources_offset,
        layer_and_mask_offset,
        layer_and_mask_len,
        layer_info_offset,
        layer_info_len,
        global_mask_offset,
        global_mask_len,
        image_data_offset,
        layer_count,
        layers,
        preview_image,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_psd_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_psd_test_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir.join(name)
    }

    #[test]
    fn test_write_layered_psd_chinese_path_and_header() {
        let psd_path = temp_psd_path("第01话_合成测试.psd");
        let bg = RgbImage::from_pixel(32, 24, Rgb([200, 200, 200]));
        let top = RgbImage::from_pixel(32, 24, Rgb([250, 250, 250]));
        let mut mask = GrayImage::new(32, 24);
        for y in 4..20 {
            for x in 4..28 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        write_layered_psd(&psd_path, &bg, &top, Some(&mask)).expect("write psd");
        let bytes = fs::read(&psd_path).expect("read psd");
        let info = inspect_psd_bytes(&bytes).expect("inspect psd");
        assert_eq!(info.version, 1);
        assert_eq!(info.channels, 3);
        assert_eq!((info.width, info.height), (32, 24));
        assert_eq!(info.depth, 8);
        assert_eq!(info.color_mode, 3);
        assert_eq!(info.layer_count, 3);
        assert_eq!(info.layers.len(), 3);
        assert_eq!(info.layer_info_len % 2, 0);
        assert_eq!(
            info.layer_and_mask_len,
            4 + info.layer_info_len + 4 + info.global_mask_len
        );
        assert_eq!(info.layers[0].ascii_name, "Background");
        assert_eq!(info.layers[0].unicode_name.as_deref(), Some("背景图层"));
        assert_eq!(info.layers[1].ascii_name, "Top");
        assert_eq!(info.layers[1].unicode_name.as_deref(), Some("上层图层"));
        assert_eq!(info.layers[1].channel_ids, vec![0, 1, 2, -2]);
        assert_eq!(info.layers[1].mask_data_len, 20);
        assert_eq!(info.layers[2].ascii_name, "MaskRef");
        assert_eq!(info.layers[2].unicode_name.as_deref(), Some("mask"));
        assert!(!info.layers[2].visible);

        let _ = fs::remove_dir_all(psd_path.parent().unwrap());
    }

    fn extract_layer_alpha_planes(bytes: &[u8]) -> Result<Vec<Option<Vec<u8>>>, CoreError> {
        let mut c = ByteCursor::new(bytes);
        c.skip(26)?; // File header
        let color_mode_len = c.read_u32()? as usize;
        c.skip(color_mode_len)?;
        let resources_len = c.read_u32()? as usize;
        c.skip(resources_len)?;
        let _layer_and_mask_len = c.read_u32()?;
        let _layer_info_len = c.read_u32()?;
        let layer_count = c.read_i16()?.unsigned_abs() as usize;

        let mut layer_channels = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            c.skip(16)?; // top, left, bottom, right
            let ch_count = c.read_u16()? as usize;
            let mut ch_infos = Vec::with_capacity(ch_count);
            for _ in 0..ch_count {
                let ch_id = c.read_i16()?;
                let ch_len = c.read_u32()?;
                ch_infos.push((ch_id, ch_len));
            }
            c.skip(12)?; // 8BIM + blend_mode + opacity + clipping + flags + filler
            let extra_len = c.read_u32()? as usize;
            c.skip(extra_len)?;
            layer_channels.push(ch_infos);
        }

        let mut alphas = Vec::with_capacity(layer_count);
        for ch_infos in layer_channels {
            let mut alpha = None;
            for (ch_id, ch_len) in ch_infos {
                let compression = c.read_u16()?;
                assert_eq!(compression, 0);
                let data = c.read_bytes(ch_len as usize - 2)?;
                if ch_id == -1 {
                    alpha = Some(data.to_vec());
                }
            }
            alphas.push(alpha);
        }
        Ok(alphas)
    }

    #[test]
    fn test_write_review_psd_layers_alpha_and_unchanged_preview() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_psd_review_test_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        let psd_path = dir.join("第01话_复核.psd");

        let (w, h) = (16, 12);
        let bg = RgbImage::from_pixel(w, h, Rgb([180, 190, 200]));
        let top = RgbImage::from_pixel(w, h, Rgb([245, 240, 235]));
        let preview = RgbImage::from_pixel(w, h, Rgb([120, 130, 140]));

        let mut mask = GrayImage::new(w, h);
        for y in 2..10 {
            for x in 2..14 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }

        let mut reference = GrayImage::new(w, h);
        for y in 1..6 {
            for x in 1..8 {
                reference.put_pixel(x, y, image::Luma([128]));
            }
        }

        let mut issues = GrayImage::new(w, h);
        for y in 4..11 {
            for x in 6..15 {
                issues.put_pixel(x, y, image::Luma([200]));
            }
        }

        write_review_psd(&psd_path, &bg, &top, &mask, &preview, &reference, &issues)
            .expect("write review psd");
        let bytes = fs::read(&psd_path).expect("read review psd");
        let info = inspect_psd_bytes(&bytes).expect("inspect review psd");

        assert_eq!(info.version, 1);
        assert_eq!(info.channels, 3);
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!(info.depth, 8);
        assert_eq!(info.color_mode, 3);
        assert_eq!(info.layer_count, 5);
        assert_eq!(info.layers.len(), 5);
        assert_eq!(info.layer_info_len % 2, 0);
        assert_eq!(
            info.layer_and_mask_len,
            4 + info.layer_info_len + 4 + info.global_mask_len
        );

        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"]
        );

        // Layer 0: 高清原图 (visible, opacity=255)
        assert_eq!(info.layers[0].ascii_name, "OriginalHD");
        assert!(info.layers[0].visible);
        assert_eq!(info.layers[0].opacity, 255);
        assert_eq!(info.layers[0].flags, 0x00);
        assert_eq!(info.layers[0].channel_ids, vec![0, 1, 2]);
        assert!(!info.layers[0].has_mask_data);
        assert_eq!(info.layers[0].rgb_image, bg);

        // Layer 1: 汉化覆盖蒙版 (visible, opacity=0, grayscale RGB + editable -2 mask)
        assert_eq!(info.layers[1].ascii_name, "OverlayMask");
        assert!(info.layers[1].visible);
        assert_eq!(info.layers[1].opacity, 0);
        assert_eq!(info.layers[1].flags, 0x00);
        assert_eq!(info.layers[1].channel_ids, vec![0, 1, 2, -2]);
        assert!(info.layers[1].has_mask_data);
        assert_eq!(info.layers[1].mask_data_len, 20);
        assert_eq!(info.layers[1].mask_image.as_ref(), Some(&mask));
        for (p, m) in info.layers[1].rgb_image.pixels().zip(mask.pixels()) {
            assert_eq!(p.0, [m[0], m[0], m[0]]);
        }

        // Layer 2: 汉化覆盖层 (visible, opacity=255, full top RGB + editable -2 mask)
        assert_eq!(info.layers[2].ascii_name, "TranslatedOverlay");
        assert!(info.layers[2].visible);
        assert_eq!(info.layers[2].opacity, 255);
        assert_eq!(info.layers[2].flags, 0x00);
        assert_eq!(info.layers[2].channel_ids, vec![0, 1, 2, -2]);
        assert!(info.layers[2].has_mask_data);
        assert_eq!(info.layers[2].mask_data_len, 20);
        assert_eq!(info.layers[2].rgb_image, top);
        assert_eq!(info.layers[2].mask_image.as_ref(), Some(&mask));

        // Verify both -2 mask channels contain both black (0) and white (255) regions
        for idx in [1, 2] {
            let m = info.layers[idx].mask_image.as_ref().expect("mask plane");
            assert!(m.as_raw().contains(&0));
            assert!(m.as_raw().contains(&255));
        }

        // Layer 3: 检测参考 (hidden, blue RGBA)
        assert_eq!(info.layers[3].ascii_name, "DetectionRef");
        assert!(!info.layers[3].visible);
        assert_eq!(info.layers[3].opacity, 255);
        assert_eq!(info.layers[3].flags, 0x02);
        assert_eq!(info.layers[3].channel_ids, vec![-1, 0, 1, 2]);
        assert!(!info.layers[3].has_mask_data);
        assert_eq!(
            info.layers[3].rgb_image,
            RgbImage::from_pixel(w, h, Rgb([0, 0, 255]))
        );

        // Layer 4: 异常标记 (hidden, red RGBA)
        assert_eq!(info.layers[4].ascii_name, "ReviewIssues");
        assert!(!info.layers[4].visible);
        assert_eq!(info.layers[4].opacity, 255);
        assert_eq!(info.layers[4].flags, 0x02);
        assert_eq!(info.layers[4].channel_ids, vec![-1, 0, 1, 2]);
        assert!(!info.layers[4].has_mask_data);
        assert_eq!(
            info.layers[4].rgb_image,
            RgbImage::from_pixel(w, h, Rgb([255, 0, 0]))
        );

        // Verify alpha (-1) planes match reference and issues exactly
        let alphas = extract_layer_alpha_planes(&bytes).expect("extract alpha planes");
        assert_eq!(alphas.len(), 5);
        assert!(alphas[0].is_none());
        assert!(alphas[1].is_none());
        assert!(alphas[2].is_none());
        assert_eq!(alphas[3].as_deref(), Some(reference.as_raw().as_slice()));
        assert_eq!(alphas[4].as_deref(), Some(issues.as_raw().as_slice()));

        // Hiding 汉化覆盖层 (index 2) leaves only 高清原图 (opacity=255) and 汉化覆盖蒙版 (opacity=0)
        // so visible composite equals 100% 高清原图.
        let composite_without_top = |layers: &[PsdInspectedLayer]| -> RgbImage {
            let mut out = RgbImage::new(w, h);
            for (idx, layer) in layers.iter().enumerate() {
                if idx == 2 || !layer.visible || layer.opacity == 0 {
                    continue;
                }
                if idx == 0 {
                    out = layer.rgb_image.clone();
                }
            }
            out
        };
        assert_eq!(composite_without_top(&info.layers), bg);

        // Simulate brush editing on layer 2's -2 mask:
        // white brush (0 -> 255) increases translated coverage; black brush (255 -> 0) restores HD original
        let mut edited_mask = info.layers[2].mask_image.clone().unwrap();
        assert_eq!(edited_mask.get_pixel(0, 0)[0], 0);
        assert_eq!(edited_mask.get_pixel(4, 4)[0], 255);
        edited_mask.put_pixel(0, 0, image::Luma([255]));
        edited_mask.put_pixel(4, 4, image::Luma([0]));
        let edited_comp = crate::blend::blend_soft_alpha_opt(&info.layers[0].rgb_image, &info.layers[2].rgb_image, Some(&edited_mask));
        assert_eq!(edited_comp.get_pixel(0, 0), info.layers[2].rgb_image.get_pixel(0, 0));
        assert_eq!(edited_comp.get_pixel(4, 4), info.layers[0].rgb_image.get_pixel(4, 4));

        // Composite preview must remain unchanged (strictly equal to `preview`)
        assert_eq!(info.preview_image, preview);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_psd_writer_rejects_oversized_dimensions_and_malformed_section_bounds() {
        // 1. Oversized plane length exceeding u32::MAX must return InvalidInput error, not truncate
        let err = build_layer_record("Big", "Big", 70_000, 70_000, true, false, false)
            .expect_err("oversized layer record must error");
        assert!(matches!(err, CoreError::Io(_)));

        // 2. layer_and_mask_len in 1..=3 must be rejected cleanly before reading layer_info_len
        let mut minimal = Vec::new();
        minimal.extend_from_slice(b"8BPS");
        minimal.extend_from_slice(&1u16.to_be_bytes()); // version
        minimal.extend_from_slice(&[0u8; 6]); // reserved
        minimal.extend_from_slice(&3u16.to_be_bytes()); // channels
        minimal.extend_from_slice(&1u32.to_be_bytes()); // height
        minimal.extend_from_slice(&1u32.to_be_bytes()); // width
        minimal.extend_from_slice(&8u16.to_be_bytes()); // depth
        minimal.extend_from_slice(&3u16.to_be_bytes()); // color_mode = RGB
        minimal.extend_from_slice(&0u32.to_be_bytes()); // color_mode_len
        minimal.extend_from_slice(&0u32.to_be_bytes()); // resources_len
        let mut bad_small_lam = minimal.clone();
        bad_small_lam.extend_from_slice(&2u32.to_be_bytes()); // layer_and_mask_len = 2 (< 4)
        bad_small_lam.extend_from_slice(&[0u8; 2]);
        bad_small_lam.extend_from_slice(&0u16.to_be_bytes()); // img compression
        bad_small_lam.extend_from_slice(&[0u8; 3]); // 1x1 RGB
        assert!(inspect_psd_bytes(&bad_small_lam).is_err());

        // 3. global_mask_len exceeding layer_mask_end must be rejected cleanly
        let mut bad_global_mask = minimal;
        bad_global_mask.extend_from_slice(&8u32.to_be_bytes()); // layer_and_mask_len = 8
        bad_global_mask.extend_from_slice(&0u32.to_be_bytes()); // layer_info_len = 0
        bad_global_mask.extend_from_slice(&100u32.to_be_bytes()); // global_mask_len = 100 > remaining 0
        bad_global_mask.extend_from_slice(&[0u8; 128]);
        assert!(inspect_psd_bytes(&bad_global_mask).is_err());
    }
}
