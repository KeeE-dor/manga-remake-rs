use image::{GrayImage, Luma, RgbImage, RgbaImage};
use manga_core::overlay_quality::audit_issue_mask;
use manga_core::project::composite_direct_overlay;
use manga_core::split::PageRef;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MIN_BRUSH_RADIUS: u32 = 4;
pub const MAX_BRUSH_RADIUS: u32 = 120;
pub const DEFAULT_BRUSH_RADIUS: u32 = 24;
pub const TILE_SIZE: u32 = 128;
const STROKE_FLUSH_INTERVAL: Duration = Duration::from_millis(12);
const MAX_UNDO_STEPS: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorViewMode {
    Single,
    SideBySide,
    Swipe,
}

impl Default for EditorViewMode {
    fn default() -> Self {
        Self::SideBySide
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushStrokeMode {
    /// Left click: paint white (255) -> reveal aligned translated overlay.
    RevealTop,
    /// Right click: paint black (0) -> restore HD original base image.
    RestoreBase,
}

impl BrushStrokeMode {
    pub fn mask_value(self) -> u8 {
        match self {
            Self::RevealTop => 255,
            Self::RestoreBase => 0,
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Self::RevealTop => Self::RestoreBase,
            Self::RestoreBase => Self::RevealTop,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EditorSession {
    pub row_idx: usize,
    pub raw_page: PageRef,
    pub top_page: Option<PageRef>,
    pub base: Arc<RgbImage>,
    pub top: Arc<RgbImage>,
    pub mask: GrayImage,
    saved_mask: Vec<u8>,
    pub review_text: Option<GrayImage>,
    pub out_rgba: Vec<u8>,
    pub mask_rgba: Vec<u8>,
    pub tile_cols: u32,
    pub tile_rows: u32,
    pub out_tiles: Vec<Option<Arc<gpui::RenderImage>>>,
    pub out_tiles_dirty: Vec<bool>,
    pub stroke_dirty_tiles: Vec<bool>,
    pub out_image: Option<Arc<gpui::RenderImage>>,
    pub mask_tiles: Vec<Option<Arc<gpui::RenderImage>>>,
    pub mask_tiles_dirty: Vec<bool>,
    pub mask_image: Option<Arc<gpui::RenderImage>>,
    last_tile_flush: Option<Instant>,
    pub issue_image: Option<Arc<gpui::RenderImage>>,
    pub issue_pixel_count: usize,
    pub undo_stack: Vec<Vec<u8>>,
    pub active_brush: Option<BrushStrokeMode>,
    pub last_img_pos: Option<(f32, f32)>,
    pub dirty: bool,
    pub from_project: bool,
    pub saved_output_path: Option<std::path::PathBuf>,
}

impl EditorSession {
    pub fn new(
        row_idx: usize,
        raw_page: PageRef,
        top_page: Option<PageRef>,
        base: RgbImage,
        top: RgbImage,
        mask: Option<GrayImage>,
        review_text: Option<GrayImage>,
        from_project: bool,
        saved_output_path: Option<std::path::PathBuf>,
    ) -> Self {
        let (w, h) = base.dimensions();
        let mask = mask.unwrap_or_else(|| GrayImage::from_pixel(w, h, Luma([0])));
        let saved_mask = mask.as_raw().clone();
        let base = Arc::new(base);
        let top = Arc::new(top);

        let mut out_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut mask_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        fill_full_rgba(&base, &top, &mask, &mut out_rgba, &mut mask_rgba);

        let tile_cols = w.div_ceil(TILE_SIZE).max(1);
        let tile_rows = h.div_ceil(TILE_SIZE).max(1);
        let tile_count = (tile_cols as usize) * (tile_rows as usize);
        let mut out_tiles = vec![None; tile_count];
        let out_tiles_dirty = vec![false; tile_count];
        let stroke_dirty_tiles = vec![false; tile_count];
        let mask_tiles = vec![None; tile_count];
        let mask_tiles_dirty = vec![true; tile_count];
        for ty in 0..tile_rows {
            for tx in 0..tile_cols {
                let tidx = (ty * tile_cols + tx) as usize;
                out_tiles[tidx] = build_tile_render_image(&out_rgba, w, h, tx, ty);
            }
        }
        let out_image =
            RgbaImage::from_raw(w, h, out_rgba.clone()).map(crate::thumbs::rgba_to_render_image);

        let (issue_image, issue_pixel_count) =
            build_issue_overlay(&base, &top, &mask, review_text.as_ref());

        Self {
            row_idx,
            raw_page,
            top_page,
            base,
            top,
            mask,
            saved_mask,
            review_text,
            out_rgba,
            mask_rgba,
            tile_cols,
            tile_rows,
            out_tiles,
            out_tiles_dirty,
            stroke_dirty_tiles,
            out_image,
            mask_tiles,
            mask_tiles_dirty,
            mask_image: None,
            last_tile_flush: None,
            issue_image,
            issue_pixel_count,
            undo_stack: Vec::new(),
            active_brush: None,
            last_img_pos: None,
            dirty: false,
            from_project,
            saved_output_path,
        }
    }

    pub fn mark_saved(&mut self) {
        self.saved_mask = self.mask.as_raw().clone();
        self.dirty = false;
    }

    pub fn dimensions(&self) -> (u32, u32) {
        self.base.dimensions()
    }

    pub fn tile_rect(&self, tx: u32, ty: u32) -> (u32, u32, u32, u32) {
        let (w, h) = self.dimensions();
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;
        let tw = (w.saturating_sub(x0)).min(TILE_SIZE);
        let th = (h.saturating_sub(y0)).min(TILE_SIZE);
        (x0, y0, tw, th)
    }

    pub fn flush_dirty_tiles(&mut self, sync_mask_overlay: bool) -> Vec<Arc<gpui::RenderImage>> {
        let (w, h) = self.dimensions();
        let mut dropped = Vec::new();
        let mut flushed_any = false;
        for ty in 0..self.tile_rows {
            for tx in 0..self.tile_cols {
                let tidx = (ty * self.tile_cols + tx) as usize;
                if self.out_tiles_dirty[tidx] {
                    let next = build_tile_render_image(&self.out_rgba, w, h, tx, ty);
                    if let Some(old) = std::mem::replace(&mut self.out_tiles[tidx], next) {
                        dropped.push(old);
                    }
                    self.out_tiles_dirty[tidx] = false;
                    flushed_any = true;
                }
                if sync_mask_overlay && self.mask_tiles_dirty[tidx] {
                    let next = build_tile_render_image(&self.mask_rgba, w, h, tx, ty);
                    if let Some(old) = std::mem::replace(&mut self.mask_tiles[tidx], next) {
                        dropped.push(old);
                    }
                    self.mask_tiles_dirty[tidx] = false;
                    flushed_any = true;
                }
            }
        }
        if flushed_any {
            self.last_tile_flush = Some(Instant::now());
        }
        dropped
    }

    fn has_dirty_tiles(&self, sync_mask_overlay: bool) -> bool {
        self.out_tiles_dirty.iter().any(|&d| d)
            || (sync_mask_overlay && self.mask_tiles_dirty.iter().any(|&d| d))
    }

    pub fn sync_dirty_mask_tiles(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = Vec::new();
        if self.mask_image.is_none() || self.mask_tiles_dirty.iter().any(|&d| d) {
            let next_mask = self.make_mask_render_image();
            if let Some(old) = std::mem::replace(&mut self.mask_image, next_mask) {
                dropped.push(old);
            }
        }
        let (w, h) = self.dimensions();
        for ty in 0..self.tile_rows {
            for tx in 0..self.tile_cols {
                let tidx = (ty * self.tile_cols + tx) as usize;
                if self.mask_tiles_dirty[tidx] {
                    let next = build_tile_render_image(&self.mask_rgba, w, h, tx, ty);
                    if let Some(old) = std::mem::replace(&mut self.mask_tiles[tidx], next) {
                        dropped.push(old);
                    }
                    self.mask_tiles_dirty[tidx] = false;
                }
            }
        }
        dropped
    }

    pub fn refresh_full_images(&mut self, sync_mask_overlay: bool) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = Vec::new();
        let next_out = self.make_out_render_image();
        if let Some(old) = std::mem::replace(&mut self.out_image, next_out) {
            dropped.push(old);
        }
        if sync_mask_overlay {
            let next_mask = self.make_mask_render_image();
            if let Some(old) = std::mem::replace(&mut self.mask_image, next_mask) {
                dropped.push(old);
            }
        } else if let Some(old) = self.mask_image.take() {
            dropped.push(old);
        }
        self.stroke_dirty_tiles.fill(false);
        dropped
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn make_out_render_image(&self) -> Option<Arc<gpui::RenderImage>> {
        let (w, h) = self.dimensions();
        RgbaImage::from_raw(w, h, self.out_rgba.clone()).map(crate::thumbs::rgba_to_render_image)
    }

    pub fn make_mask_render_image(&self) -> Option<Arc<gpui::RenderImage>> {
        let (w, h) = self.dimensions();
        RgbaImage::from_raw(w, h, self.mask_rgba.clone()).map(crate::thumbs::rgba_to_render_image)
    }

    pub fn begin_stroke(
        &mut self,
        mode: BrushStrokeMode,
        x: f32,
        y: f32,
        radius: u32,
        hardness: f32,
        sync_mask_overlay: bool,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.mask.as_raw().clone());
        self.active_brush = Some(mode);
        self.last_img_pos = Some((x, y));
        let changed = self.paint_capsule(x, y, x, y, radius, hardness, mode.mask_value());
        let dropped = if changed {
            self.dirty = true;
            self.flush_dirty_tiles(sync_mask_overlay)
        } else {
            Vec::new()
        };
        (changed, dropped)
    }

    pub fn continue_stroke(
        &mut self,
        x: f32,
        y: f32,
        radius: u32,
        hardness: f32,
        sync_mask_overlay: bool,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let Some(mode) = self.active_brush else {
            return (false, Vec::new());
        };
        let (x0, y0) = self.last_img_pos.unwrap_or((x, y));
        self.last_img_pos = Some((x, y));
        let changed = self.paint_capsule(x0, y0, x, y, radius, hardness, mode.mask_value());
        if changed {
            self.dirty = true;
        }
        let should_flush = self
            .last_tile_flush
            .map(|t| t.elapsed() >= STROKE_FLUSH_INTERVAL)
            .unwrap_or(true);
        let dropped = if should_flush && self.has_dirty_tiles(sync_mask_overlay) {
            self.flush_dirty_tiles(sync_mask_overlay)
        } else {
            Vec::new()
        };
        (changed, dropped)
    }

    pub fn end_stroke(&mut self, sync_mask_overlay: bool) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = Vec::new();
        if self.active_brush.is_some() {
            self.active_brush = None;
            self.last_img_pos = None;
            let had_dirty = self.stroke_dirty_tiles.iter().any(|&d| d)
                || self.has_dirty_tiles(sync_mask_overlay);
            dropped.extend(self.flush_dirty_tiles(sync_mask_overlay));
            if had_dirty {
                dropped.extend(self.refresh_full_images(sync_mask_overlay));
            }
            if let Some(old_issue) = self.refresh_issue_overlay() {
                dropped.push(old_issue);
            }
            self.dirty = self.mask.as_raw() != &self.saved_mask;
        }
        dropped
    }

    pub fn undo(&mut self, sync_mask_overlay: bool) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let Some(prev_mask) = self.undo_stack.pop() else {
            return (false, Vec::new());
        };
        let (w, h) = self.dimensions();
        if let Some(restored) = GrayImage::from_raw(w, h, prev_mask) {
            self.mask = restored;
            fill_full_rgba(
                &self.base,
                &self.top,
                &self.mask,
                &mut self.out_rgba,
                &mut self.mask_rgba,
            );
            self.out_tiles_dirty.fill(true);
            self.mask_tiles_dirty.fill(true);
            let mut dropped = self.flush_dirty_tiles(sync_mask_overlay);
            dropped.extend(self.refresh_full_images(sync_mask_overlay));
            self.active_brush = None;
            self.last_img_pos = None;
            self.dirty = self.mask.as_raw() != &self.saved_mask;
            if let Some(old_issue) = self.refresh_issue_overlay() {
                dropped.push(old_issue);
            }
            (true, dropped)
        } else {
            (false, Vec::new())
        }
    }

    pub fn refresh_issue_overlay(&mut self) -> Option<Arc<gpui::RenderImage>> {
        let (img, cnt) = build_issue_overlay(
            &self.base,
            &self.top,
            &self.mask,
            self.review_text.as_ref(),
        );
        self.issue_pixel_count = cnt;
        std::mem::replace(&mut self.issue_image, img)
    }

    pub fn compose_flattened_rgb(&self) -> RgbImage {
        composite_direct_overlay(&self.base, &self.top, &self.mask)
    }

    /// Paints a filled capsule from (x0, y0) to (x1, y1) with configurable hardness (0.0..=1.0),
    /// marking ONLY the intersecting 128x128 GPU tiles dirty for throttled GPU upload.
    #[allow(clippy::too_many_arguments)]
    fn paint_capsule(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: u32,
        hardness: f32,
        value: u8,
    ) -> bool {
        let (w, h) = self.dimensions();
        if w == 0 || h == 0 {
            return false;
        }
        let r = (radius.clamp(MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS) as f32).max(1.0);
        let r2 = r * r;
        let hard = hardness.clamp(0.0, 1.0);
        let is_hard = hard >= 0.99;
        let inner_r = r * hard;
        let feather_span = (r - inner_r).max(1e-4);
        let min_x = (x0.min(x1) - r).floor().max(0.0) as u32;
        let max_x = (x0.max(x1) + r).ceil().min((w - 1) as f32).max(0.0) as u32;
        let min_y = (y0.min(y1) - r).floor().max(0.0) as u32;
        let max_y = (y0.max(y1) + r).ceil().min((h - 1) as f32).max(0.0) as u32;
        if min_x > max_x || min_y > max_y {
            return false;
        }

        let dx = x1 - x0;
        let dy = y1 - y0;
        let seg_len_sq = dx * dx + dy * dy;

        let w_usize = w as usize;
        let b_raw = self.base.as_raw();
        let t_raw = self.top.as_raw();
        let m_raw: &mut [u8] = self.mask.as_mut();
        let mut changed = false;

        for py in min_y..=max_y {
            let fy = py as f32 + 0.5;
            let row_off = (py as usize) * w_usize;
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let dist_sq = if seg_len_sq <= 1e-6 {
                    let rx = fx - x0;
                    let ry = fy - y0;
                    rx * rx + ry * ry
                } else {
                    let t = (((fx - x0) * dx + (fy - y0) * dy) / seg_len_sq).clamp(0.0, 1.0);
                    let cx = x0 + t * dx;
                    let cy = y0 + t * dy;
                    let rx = fx - cx;
                    let ry = fy - cy;
                    rx * rx + ry * ry
                };
                if dist_sq <= r2 {
                    let idx = row_off + (px as usize);
                    let cur_m = m_raw[idx];
                    let new_m = if is_hard {
                        value
                    } else {
                        let dist = dist_sq.sqrt();
                        let falloff = if dist <= inner_r {
                            1.0
                        } else {
                            let t = ((dist - inner_r) / feather_span).clamp(0.0, 1.0);
                            1.0 - t * t * (3.0 - 2.0 * t)
                        };
                        if value >= 128 {
                            let target = (falloff * 255.0).round().clamp(0.0, 255.0) as u8;
                            cur_m.max(target)
                        } else {
                            let target = ((1.0 - falloff) * 255.0).round().clamp(0.0, 255.0) as u8;
                            cur_m.min(target)
                        }
                    };
                    if cur_m != new_m {
                        m_raw[idx] = new_m;
                        changed = true;
                        let rgb_off = idx * 3;
                        let rgba_off = idx * 4;
                        write_composited_pixel(
                            b_raw,
                            t_raw,
                            new_m,
                            rgb_off,
                            rgba_off,
                            &mut self.out_rgba,
                            &mut self.mask_rgba,
                        );
                    }
                }
            }
        }

        if changed {
            let tx0 = min_x / TILE_SIZE;
            let tx1 = (max_x / TILE_SIZE).min(self.tile_cols - 1);
            let ty0 = min_y / TILE_SIZE;
            let ty1 = (max_y / TILE_SIZE).min(self.tile_rows - 1);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let tidx = (ty * self.tile_cols + tx) as usize;
                    self.out_tiles_dirty[tidx] = true;
                    self.mask_tiles_dirty[tidx] = true;
                    self.stroke_dirty_tiles[tidx] = true;
                }
            }
        }
        changed
    }
}

fn build_tile_render_image(
    full_rgba: &[u8],
    full_w: u32,
    full_h: u32,
    tx: u32,
    ty: u32,
) -> Option<Arc<gpui::RenderImage>> {
    let x0 = tx * TILE_SIZE;
    let y0 = ty * TILE_SIZE;
    let tw = full_w.saturating_sub(x0).min(TILE_SIZE);
    let th = full_h.saturating_sub(y0).min(TILE_SIZE);
    if tw == 0 || th == 0 {
        return None;
    }
    let mut tile_buf = vec![0u8; (tw as usize) * (th as usize) * 4];
    let row_bytes = (tw as usize) * 4;
    let full_stride = (full_w as usize) * 4;
    for row in 0..th as usize {
        let src_start = ((y0 as usize) + row) * full_stride + (x0 as usize) * 4;
        let dst_start = row * row_bytes;
        tile_buf[dst_start..dst_start + row_bytes]
            .copy_from_slice(&full_rgba[src_start..src_start + row_bytes]);
    }
    RgbaImage::from_raw(tw, th, tile_buf).map(crate::thumbs::rgba_to_render_image)
}

#[inline]
fn write_composited_pixel(
    b_raw: &[u8],
    t_raw: &[u8],
    m: u8,
    rgb_off: usize,
    rgba_off: usize,
    out_rgba: &mut [u8],
    mask_rgba: &mut [u8],
) {
    if m == 255 {
        out_rgba[rgba_off] = t_raw[rgb_off];
        out_rgba[rgba_off + 1] = t_raw[rgb_off + 1];
        out_rgba[rgba_off + 2] = t_raw[rgb_off + 2];
        out_rgba[rgba_off + 3] = 255;

        mask_rgba[rgba_off] = 239;
        mask_rgba[rgba_off + 1] = 68;
        mask_rgba[rgba_off + 2] = 68;
        mask_rgba[rgba_off + 3] = 115;
    } else if m == 0 {
        out_rgba[rgba_off] = b_raw[rgb_off];
        out_rgba[rgba_off + 1] = b_raw[rgb_off + 1];
        out_rgba[rgba_off + 2] = b_raw[rgb_off + 2];
        out_rgba[rgba_off + 3] = 255;

        mask_rgba[rgba_off] = 0;
        mask_rgba[rgba_off + 1] = 0;
        mask_rgba[rgba_off + 2] = 0;
        mask_rgba[rgba_off + 3] = 0;
    } else {
        let a = m as u32;
        let inv = 255 - a;
        out_rgba[rgba_off] = ((b_raw[rgb_off] as u32 * inv + t_raw[rgb_off] as u32 * a + 127) / 255) as u8;
        out_rgba[rgba_off + 1] =
            ((b_raw[rgb_off + 1] as u32 * inv + t_raw[rgb_off + 1] as u32 * a + 127) / 255) as u8;
        out_rgba[rgba_off + 2] =
            ((b_raw[rgb_off + 2] as u32 * inv + t_raw[rgb_off + 2] as u32 * a + 127) / 255) as u8;
        out_rgba[rgba_off + 3] = 255;

        mask_rgba[rgba_off] = 239;
        mask_rgba[rgba_off + 1] = 68;
        mask_rgba[rgba_off + 2] = 68;
        mask_rgba[rgba_off + 3] = ((115 * a + 127) / 255) as u8;
    }
}

fn fill_full_rgba(
    base: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    out_rgba: &mut [u8],
    mask_rgba: &mut [u8],
) {
    let b_raw = base.as_raw();
    let t_raw = top.as_raw();
    let m_raw = mask.as_raw();
    for (idx, &m) in m_raw.iter().enumerate() {
        let rgb_off = idx * 3;
        let rgba_off = idx * 4;
        write_composited_pixel(b_raw, t_raw, m, rgb_off, rgba_off, out_rgba, mask_rgba);
    }
}

fn build_issue_overlay(
    base: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    review_text: Option<&GrayImage>,
) -> (Option<Arc<gpui::RenderImage>>, usize) {
    let Some(text) = review_text else {
        return (None, 0);
    };
    let (w, h) = base.dimensions();
    if text.dimensions() != (w, h) {
        return (None, 0);
    }
    let issue_mask = audit_issue_mask(base, top, mask, text);
    let raw = issue_mask.as_raw();
    let issue_pixels = raw.iter().filter(|&&v| v > 0).count();
    if issue_pixels == 0 {
        return (None, 0);
    }
    let w_i = w as i32;
    let h_i = h as i32;
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h_i {
        for x in 0..w_i {
            let idx = (y as usize) * (w as usize) + (x as usize);
            if raw[idx] > 0 {
                let off = idx * 4;
                rgba[off] = 255;
                rgba[off + 1] = 45;
                rgba[off + 2] = 45;
                rgba[off + 3] = 195;
            } else {
                let mut near = false;
                'halo: for dy in -2..=2 {
                    let ny = y + dy;
                    if ny < 0 || ny >= h_i {
                        continue;
                    }
                    for dx in -2..=2 {
                        let nx = x + dx;
                        if nx < 0 || nx >= w_i {
                            continue;
                        }
                        if raw[(ny as usize) * (w as usize) + (nx as usize)] > 0 {
                            near = true;
                            break 'halo;
                        }
                    }
                }
                if near {
                    let off = idx * 4;
                    rgba[off] = 255;
                    rgba[off + 1] = 220;
                    rgba[off + 2] = 0;
                    rgba[off + 3] = 210;
                }
            }
        }
    }
    let img = RgbaImage::from_raw(w, h, rgba).map(crate::thumbs::rgba_to_render_image);
    (img, issue_pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use manga_core::split::CropRegion;
    use std::path::PathBuf;

    fn dummy_ref(name: &str) -> PageRef {
        PageRef {
            path: PathBuf::from(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: String::new(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        }
    }

    #[test]
    fn brush_reveal_restore_capsule_and_undo_preserve_exact_pixels() {
        let base = RgbImage::from_pixel(40, 40, Rgb([10, 20, 30]));
        let top = RgbImage::from_pixel(40, 40, Rgb([210, 220, 230]));
        let mut session = EditorSession::new(
            0,
            dummy_ref("p1"),
            Some(dummy_ref("t1")),
            base.clone(),
            top.clone(),
            None,
            None,
            false,
            None,
        );

        assert_eq!(TILE_SIZE, 128);
        assert_eq!(session.tile_cols, 1);
        assert_eq!(session.tile_rows, 1);
        assert!(session.out_tiles[0].is_some());
        assert!(!session.out_tiles_dirty[0]);

        let (changed, dropped_begin) =
            session.begin_stroke(BrushStrokeMode::RevealTop, 5.0, 10.0, 4, 1.0, true);
        assert!(changed);
        assert_eq!(dropped_begin.len(), 1);

        let (changed_cont, dropped_cont) = session.continue_stroke(25.0, 10.0, 4, 1.0, true);
        assert!(changed_cont);
        // Immediate follow-up within 12ms should throttle GPU tile rebuild until end_stroke.
        assert!(dropped_cont.is_empty());
        assert!(session.out_tiles_dirty[0]);

        let dropped_end = session.end_stroke(true);
        assert!(!dropped_end.is_empty());
        assert!(!session.out_tiles_dirty[0]);
        assert!(session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        assert_eq!(
            &session.out_rgba[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3],
            &[210, 220, 230]
        );

        let (changed_restore, dropped_restore) =
            session.begin_stroke(BrushStrokeMode::RestoreBase, 15.0, 10.0, 4, 1.0, true);
        assert!(changed_restore);
        assert!(!dropped_restore.is_empty());
        let _ = session.end_stroke(true);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert_eq!(
            &session.out_rgba[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3],
            &[10, 20, 30]
        );

        let flat = session.compose_flattened_rgb();
        for (p, (b, t)) in flat.pixels().zip(base.pixels().zip(top.pixels())) {
            assert!(p == b || p == t);
        }

        let (undone1, dropped_u1) = session.undo(true);
        assert!(undone1);
        assert!(!dropped_u1.is_empty());
        assert!(session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        let (undone2, _) = session.undo(true);
        assert!(undone2);
        assert!(!session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert!(!session.undo(true).0);
    }

    #[test]
    fn dirty_tracks_saved_baseline_across_strokes_and_undo() {
        let base = RgbImage::from_pixel(40, 40, Rgb([10, 20, 30]));
        let top = RgbImage::from_pixel(40, 40, Rgb([210, 220, 230]));
        let mut session = EditorSession::new(
            0,
            dummy_ref("p1"),
            Some(dummy_ref("t1")),
            base,
            top,
            None,
            None,
            false,
            None,
        );
        assert!(!session.dirty);

        // Two strokes then undo both back to initial state -> dirty == false.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 8.0, 8.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(session.dirty);

        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 28.0, 28.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(session.dirty);

        assert!(session.undo(false).0);
        assert!(session.dirty);
        assert!(session.undo(false).0);
        assert!(!session.dirty);

        // Stroke -> mark_saved -> dirty == false -> another stroke -> dirty == true -> undo -> dirty == false.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 10.0, 10.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(session.dirty);

        session.mark_saved();
        assert!(!session.dirty);

        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(session.dirty);

        assert!(session.undo(false).0);
        assert!(!session.dirty);

        // Painting back to the exact saved mask clears dirty on end_stroke.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(session.dirty);
        let _ = session.begin_stroke(BrushStrokeMode::RestoreBase, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false);
        assert!(!session.dirty);
    }
}
