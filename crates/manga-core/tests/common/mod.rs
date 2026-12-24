use image::{GrayImage, Luma, Rgb, RgbImage};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory that cleans itself up on drop.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{nanos}_{seq}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Deterministic grayscale image (gradient + crisp dark box border).
pub fn make_grayscale_image(width: u32, height: u32) -> GrayImage {
    let mut img = GrayImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let val = if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                24u8
            } else {
                let gx = (x.saturating_mul(200) / width.max(1)) as u8;
                let gy = (y.saturating_mul(55) / height.max(1)) as u8;
                gx.saturating_add(gy)
            };
            img.put_pixel(x, y, Luma([val]));
        }
    }
    img
}

/// Deterministic color RGB image with distinct horizontal and vertical channels.
pub fn make_color_image(width: u32, height: u32) -> RgbImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = (x.saturating_mul(255) / width.max(1)) as u8;
            let g = (y.saturating_mul(255) / height.max(1)) as u8;
            let b = ((x ^ y) & 0xFF) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    img
}

/// Deterministic monochrome screentone (checkerboard) with dark diagonal/border strokes.
pub fn make_screentone_image(width: u32, height: u32) -> RgbImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let is_stroke = x == y || x + y + 1 == width || x % 16 == 0 && y < 4;
            let v = if is_stroke {
                12u8
            } else if ((x / 2) + (y / 2)) % 2 == 0 {
                240u8
            } else {
                110u8
            };
            img.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    img
}

/// Deterministic double-page spread image.
/// Left columns `[0, mid)`, optional odd center column `mid`, and right columns `[width-mid, width)`
/// have distinguishable pixel values so crop-boundary loss is caught immediately.
pub fn make_spread_image(width: u32, height: u32) -> RgbImage {
    let mid = width / 2;
    let is_odd = width % 2 == 1;
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let px = if is_odd && x == mid {
                // Distinct bright green marker for the center seam column.
                Rgb([20, 235, 30])
            } else if x < mid {
                // Left half: blue-dominant gradient.
                let r = (x % 60) as u8;
                let g = (y % 80) as u8;
                Rgb([r, g, 220])
            } else {
                // Right half: red-dominant gradient.
                let g = (y % 80) as u8;
                let b = (x % 60) as u8;
                Rgb([220, g, b])
            };
            img.put_pixel(x, y, px);
        }
    }
    img
}

/// Writes a missing-page directory pair into `root`: `raw/` with 4 pages and `candidate/` with 3 pages.
pub fn create_missing_page_dirs(root: &Path) -> (PathBuf, PathBuf) {
    let raw_dir = root.join("raw");
    let cand_dir = root.join("candidate");
    fs::create_dir_all(&raw_dir).expect("create raw dir");
    fs::create_dir_all(&cand_dir).expect("create candidate dir");

    for i in 1..=4u32 {
        let mut img = make_color_image(32, 48);
        img.put_pixel(0, 0, Rgb([(i * 40) as u8, 10, 10]));
        img.save(raw_dir.join(format!("{i:03}.png")))
            .expect("save raw page");
    }

    for (idx, src_id) in [1u32, 2, 4].iter().enumerate() {
        let mut img = make_color_image(32, 48);
        img.put_pixel(0, 0, Rgb([(src_id * 40) as u8, 10, 10]));
        img.save(cand_dir.join(format!("{:03}.png", idx + 1)))
            .expect("save candidate page");
    }

    (raw_dir, cand_dir)
}

#[derive(Debug, Clone)]
pub struct PsdLayerSummary {
    pub name: String,
    pub channel_ids: Vec<i16>,
    pub visible: bool,
    pub has_mask_data: bool,
}

#[derive(Debug, Clone)]
pub struct PsdParsedInfo {
    pub version: u16,
    pub channels: u16,
    pub height: u32,
    pub width: u32,
    pub depth: u16,
    pub color_mode: u16,
    pub layer_count: i16,
    pub layers: Vec<PsdLayerSummary>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "integer overflow in PSD cursor".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "unexpected EOF at offset {} (needed {} bytes, total {})",
                self.pos,
                n,
                self.buf.len()
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let _ = self.read_bytes(n)?;
        Ok(())
    }
}

/// Independent pure-Rust Adobe PSD v1 parser.
/// Strictly reads Header, Color Mode Data, Image Resources, and Layer & Mask Information
/// (`layer_mask_len` -> `layer_info_len` -> `layer_count` -> layer records) so length
/// duplication bugs such as an extra 4-byte prefix in `layer_info_buf` are faithfully detected.
pub fn parse_psd_structure(bytes: &[u8]) -> Result<PsdParsedInfo, String> {
    let mut c = Cursor::new(bytes);

    // 1. File Header Section (26 bytes)
    let sig = c.read_bytes(4)?;
    if sig != b"8BPS" {
        return Err(format!("invalid PSD signature: {sig:?}"));
    }
    let version = c.read_u16()?;
    if version != 1 {
        return Err(format!("unsupported PSD version: {version}"));
    }
    c.skip(6)?; // reserved
    let channels = c.read_u16()?;
    let height = c.read_u32()?;
    let width = c.read_u32()?;
    let depth = c.read_u16()?;
    let color_mode = c.read_u16()?;

    // 2. Color Mode Data Section
    let color_mode_len = c.read_u32()? as usize;
    c.skip(color_mode_len)?;

    // 3. Image Resources Section
    let resources_len = c.read_u32()? as usize;
    c.skip(resources_len)?;

    // 4. Layer and Mask Information Section
    let layer_mask_len = c.read_u32()? as usize;
    let layer_mask_end = c
        .pos
        .checked_add(layer_mask_len)
        .ok_or_else(|| "overflow in layer_mask_len".to_string())?;
    if layer_mask_end > bytes.len() {
        return Err(format!(
            "layer_mask_section exceeds file length ({layer_mask_end} > {})",
            bytes.len()
        ));
    }

    let mut layer_count: i16 = 0;
    let mut layers = Vec::new();

    if layer_mask_len > 0 {
        let layer_info_len = c.read_u32()? as usize;
        let layer_info_end = c
            .pos
            .checked_add(layer_info_len)
            .ok_or_else(|| "overflow in layer_info_len".to_string())?;
        if layer_info_end > layer_mask_end {
            return Err(format!(
                "layer_info section exceeds layer_mask_section ({layer_info_end} > {layer_mask_end})"
            ));
        }

        if layer_info_len > 0 {
            layer_count = c.read_i16()?;
            let abs_layers = layer_count.unsigned_abs() as usize;

            for i in 0..abs_layers {
                let _top = c.read_i32()?;
                let _left = c.read_i32()?;
                let _bottom = c.read_i32()?;
                let _right = c.read_i32()?;
                let ch_count = c.read_u16()? as usize;

                let mut channel_ids = Vec::with_capacity(ch_count);
                for _ in 0..ch_count {
                    let ch_id = c.read_i16()?;
                    let _ch_len = c.read_u32()?;
                    channel_ids.push(ch_id);
                }

                let blend_sig = c.read_bytes(4)?;
                if blend_sig != b"8BIM" {
                    return Err(format!(
                        "layer {i}: invalid blend mode signature {blend_sig:?} at offset {}",
                        c.pos - 4
                    ));
                }
                let _blend_key = c.read_bytes(4)?;
                let _opacity = c.read_u8()?;
                let _clipping = c.read_u8()?;
                let flags = c.read_u8()?;
                let visible = (flags & (1 << 1)) == 0;
                let _filler = c.read_u8()?;

                let extra_len = c.read_u32()? as usize;
                let extra_end = c
                    .pos
                    .checked_add(extra_len)
                    .ok_or_else(|| format!("layer {i}: overflow in extra_len"))?;
                if extra_end > layer_info_end {
                    return Err(format!(
                        "layer {i}: extra data exceeds layer_info ({extra_end} > {layer_info_end})"
                    ));
                }

                let mask_data_len = c.read_u32()? as usize;
                let has_mask_data = mask_data_len > 0;
                c.skip(mask_data_len)?;

                let blending_ranges_len = c.read_u32()? as usize;
                c.skip(blending_ranges_len)?;

                let name_len = c.read_u8()? as usize;
                let name_bytes = c.read_bytes(name_len)?;
                let name = String::from_utf8_lossy(name_bytes).into_owned();

                let raw_name_total = 1 + name_len;
                let pad = (4 - (raw_name_total % 4)) % 4;
                c.skip(pad)?;

                if c.pos > extra_end {
                    return Err(format!("layer {i}: parsed past extra_end"));
                }
                c.pos = extra_end;

                layers.push(PsdLayerSummary {
                    name,
                    channel_ids,
                    visible,
                    has_mask_data,
                });
            }
        }
    }

    Ok(PsdParsedInfo {
        version,
        channels,
        height,
        width,
        depth,
        color_mode,
        layer_count,
        layers,
    })
}
