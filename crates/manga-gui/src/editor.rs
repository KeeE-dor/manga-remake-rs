use image::{GrayImage, Luma, RgbImage, RgbaImage};
use manga_core::overlay_quality::audit_issue_mask;
use manga_core::project::composite_direct_overlay;
use manga_core::split::PageRef;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MIN_BRUSH_RADIUS: u32 = 4;
pub const MAX_BRUSH_RADIUS: u32 = 120;
pub const DEFAULT_BRUSH_RADIUS: u32 = 24;
pub const MIN_EDITOR_ZOOM: f32 = 0.25;
pub const MAX_EDITOR_ZOOM: f32 = 16.0;
pub const STROKE_TILE_SIZE: u32 = 256;
const STROKE_FLUSH_INTERVAL: Duration = Duration::from_millis(16);
const TILE_SETTLE_DELAY: Duration = Duration::from_millis(350);
const MAX_LIVE_STROKE_TILES: usize = 24;
const MAX_UNDO_STEPS: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorViewMode {
    Single,
    #[default]
    SideBySide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorStageLayer {
    #[default]
    Output,
    Top,
    Base,
}

impl EditorStageLayer {
    pub fn next(self) -> Self {
        match self {
            Self::Output => Self::Top,
            Self::Top => Self::Base,
            Self::Base => Self::Output,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Output => "成图",
            Self::Top => "顶图",
            Self::Base => "底图",
        }
    }

    pub fn is_output(self) -> bool {
        matches!(self, Self::Output)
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
pub struct MaskUndoPatch {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub prev: Vec<u8>,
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
    /// Pre-swizzled BGRA pixel buffers so full-image RenderImage uploads need zero per-pixel swap.
    pub out_bgra: Vec<u8>,
    pub mask_bgra: Vec<u8>,
    out_dirty: bool,
    mask_dirty: bool,
    pub out_image: Option<Arc<gpui::RenderImage>>,
    pub top_image: Option<Arc<gpui::RenderImage>>,
    pub mask_image: Option<Arc<gpui::RenderImage>>,
    pub stroke_tile_cols: u32,
    pub stroke_tile_rows: u32,
    pub stroke_tiles: Vec<Option<Arc<gpui::RenderImage>>>,
    stroke_tiles_dirty: Vec<bool>,
    stroke_tile_style: Option<(bool, u8)>,
    display_opacity_pct: u8,
    tile_settle_deadline: Option<Instant>,
    last_image_flush: Option<Instant>,
    pub issue_image: Option<Arc<gpui::RenderImage>>,
    pub issue_pixel_count: usize,
    pub issue_overlay_dirty: bool,
    pub undo_stack: Vec<MaskUndoPatch>,
    stroke_baseline: Option<Vec<u8>>,
    stroke_bbox: Option<(u32, u32, u32, u32)>,
    pub active_brush: Option<BrushStrokeMode>,
    pub last_img_pos: Option<(f32, f32)>,
    pub dirty: bool,
    pub last_save_seq: u64,
    pub saved_output_path: Option<std::path::PathBuf>,
}

impl EditorSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        row_idx: usize,
        raw_page: PageRef,
        top_page: Option<PageRef>,
        base: RgbImage,
        top: RgbImage,
        mask: Option<GrayImage>,
        review_text: Option<GrayImage>,
        saved_output_path: Option<std::path::PathBuf>,
    ) -> Result<Self, String> {
        let (w, h) = base.dimensions();
        if top.dimensions() != (w, h) {
            return Err(format!(
                "图层尺寸不一致：底图 {w}x{h}，顶图 {}x{}",
                top.width(),
                top.height()
            ));
        }
        let mask = match mask {
            Some(m) => {
                if m.dimensions() != (w, h) {
                    return Err(format!(
                        "蒙版尺寸不一致：底图 {w}x{h}，蒙版 {}x{}",
                        m.width(),
                        m.height()
                    ));
                }
                m
            }
            None => GrayImage::from_pixel(w, h, Luma([0])),
        };
        let review_text = match review_text {
            Some(rt) => {
                if rt.dimensions() != (w, h) {
                    return Err(format!(
                        "复核文字层尺寸不一致：底图 {w}x{h}，文字层 {}x{}",
                        rt.width(),
                        rt.height()
                    ));
                }
                Some(rt)
            }
            None => None,
        };
        let saved_mask = mask.as_raw().clone();
        let base = Arc::new(base);
        let top = Arc::new(top);

        let mut out_bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut mask_bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        fill_full_bgra(&base, &top, &mask, &mut out_bgra, &mut mask_bgra);

        let out_image = bgra_to_render_image(w, h, out_bgra.clone());

        let issue_pixel_count = count_issue_pixels(&base, &top, &mask, review_text.as_ref());
        let stroke_tile_cols = w.div_ceil(STROKE_TILE_SIZE);
        let stroke_tile_rows = h.div_ceil(STROKE_TILE_SIZE);
        let tile_count = (stroke_tile_cols as usize) * (stroke_tile_rows as usize);

        Ok(Self {
            row_idx,
            raw_page,
            top_page,
            base,
            top,
            mask,
            saved_mask,
            review_text,
            out_bgra,
            mask_bgra,
            out_dirty: false,
            mask_dirty: true,
            out_image,
            top_image: None,
            mask_image: None,
            stroke_tile_cols,
            stroke_tile_rows,
            stroke_tiles: vec![None; tile_count],
            stroke_tiles_dirty: vec![false; tile_count],
            stroke_tile_style: None,
            display_opacity_pct: 100,
            tile_settle_deadline: None,
            last_image_flush: None,
            issue_image: None,
            issue_pixel_count,
            issue_overlay_dirty: false,
            undo_stack: Vec::new(),
            stroke_baseline: None,
            stroke_bbox: None,
            active_brush: None,
            last_img_pos: None,
            dirty: false,
            last_save_seq: 0,
            saved_output_path,
        })
    }

    pub fn mark_saved(&mut self) {
        self.saved_mask = self.mask.as_raw().clone();
        self.dirty = false;
    }

    pub fn mark_dirty_after_save_error(&mut self) {
        self.saved_mask.clear();
        self.dirty = true;
    }

    pub fn dimensions(&self) -> (u32, u32) {
        self.base.dimensions()
    }

    pub fn ensure_top_image(&mut self) {
        if self.top_image.is_none() {
            let (w, h) = self.dimensions();
            let raw = self.top.as_raw();
            let mut bgra = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for px in raw.as_chunks::<3>().0 {
                bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
            self.top_image = bgra_to_render_image(w, h, bgra);
        }
    }

    pub fn flush_dirty_images(&mut self, sync_mask_overlay: bool) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = Vec::new();
        let mut flushed_any = false;
        if self.out_dirty || self.out_image.is_none() {
            let next_out = self.make_out_render_image();
            if let Some(old) = std::mem::replace(&mut self.out_image, next_out) {
                dropped.push(old);
            }
            self.out_dirty = false;
            flushed_any = true;
        }
        if sync_mask_overlay {
            if self.mask_dirty || self.mask_image.is_none() {
                let next_mask = self.make_mask_render_image();
                if let Some(old) = std::mem::replace(&mut self.mask_image, next_mask) {
                    dropped.push(old);
                }
                self.mask_dirty = false;
                flushed_any = true;
            }
        } else if let Some(old) = self.mask_image.take() {
            dropped.push(old);
        }
        if flushed_any {
            self.last_image_flush = Some(Instant::now());
        }
        dropped
    }

    pub fn stroke_tile_rect(&self, tx: u32, ty: u32) -> (u32, u32, u32, u32) {
        let (w, h) = self.dimensions();
        let x0 = tx * STROKE_TILE_SIZE;
        let y0 = ty * STROKE_TILE_SIZE;
        let tw = w.saturating_sub(x0).min(STROKE_TILE_SIZE);
        let th = h.saturating_sub(y0).min(STROKE_TILE_SIZE);
        (x0, y0, tw, th)
    }

    pub fn has_stroke_tiles(&self) -> bool {
        self.stroke_tiles.iter().any(Option::is_some)
    }

    pub fn has_pending_tile_settle(&self) -> bool {
        self.tile_settle_deadline.is_some()
    }

    pub fn is_tile_settle_due(&self) -> bool {
        self.active_brush.is_none()
            && self
                .tile_settle_deadline
                .is_some_and(|d| Instant::now() >= d)
    }

    pub fn sync_display_style(
        &mut self,
        show_mask_overlay: bool,
        top_opacity_pct: u8,
    ) -> Vec<Arc<gpui::RenderImage>> {
        self.display_opacity_pct = top_opacity_pct.min(100);
        if self.has_stroke_tiles()
            && self.stroke_tile_style != Some((show_mask_overlay, self.display_opacity_pct))
        {
            return self.settle_stroke_tiles(show_mask_overlay);
        }
        Vec::new()
    }

    fn mark_stroke_tiles_dirty(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        if self.stroke_tile_cols == 0 || self.stroke_tile_rows == 0 || x0 > x1 || y0 > y1 {
            return;
        }
        let tx0 = x0 / STROKE_TILE_SIZE;
        let tx1 = (x1 / STROKE_TILE_SIZE).min(self.stroke_tile_cols - 1);
        let ty0 = y0 / STROKE_TILE_SIZE;
        let ty1 = (y1 / STROKE_TILE_SIZE).min(self.stroke_tile_rows - 1);
        let cols = self.stroke_tile_cols as usize;
        for ty in ty0..=ty1 {
            let row_off = (ty as usize) * cols;
            for tx in tx0..=tx1 {
                self.stroke_tiles_dirty[row_off + (tx as usize)] = true;
            }
        }
    }

    fn build_stroke_tile_bgra(
        &self,
        tx: u32,
        ty: u32,
        show_mask_overlay: bool,
        top_opacity_pct: u8,
    ) -> (u32, u32, Vec<u8>) {
        let (x0, y0, tw, th) = self.stroke_tile_rect(tx, ty);
        let stride = self.dimensions().0 as usize;
        let mut bgra = vec![0u8; (tw as usize) * (th as usize) * 4];
        if top_opacity_pct >= 100 && !show_mask_overlay {
            let row_bytes = (tw as usize) * 4;
            for ry in 0..th as usize {
                let src = ((y0 as usize + ry) * stride + x0 as usize) * 4;
                let dst = ry * row_bytes;
                bgra[dst..dst + row_bytes].copy_from_slice(&self.out_bgra[src..src + row_bytes]);
            }
            return (tw, th, bgra);
        }
        let b_raw = self.base.as_raw();
        let ta = if top_opacity_pct >= 100 {
            255
        } else {
            (top_opacity_pct as u32 * 255 + 50) / 100
        };
        for ry in 0..th as usize {
            let row_off = (y0 as usize + ry) * stride + x0 as usize;
            let dst_row = ry * (tw as usize) * 4;
            for rx in 0..tw as usize {
                let idx = row_off + rx;
                let dst = dst_row + rx * 4;
                write_stroke_tile_pixel_bgra(
                    b_raw,
                    &self.out_bgra,
                    &self.mask_bgra,
                    idx,
                    show_mask_overlay,
                    ta,
                    &mut bgra[dst..dst + 4],
                );
            }
        }
        (tw, th, bgra)
    }

    fn flush_dirty_stroke_tiles(
        &mut self,
        sync_mask_overlay: bool,
    ) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = if self.has_stroke_tiles()
            && self.stroke_tile_style != Some((sync_mask_overlay, self.display_opacity_pct))
        {
            self.settle_stroke_tiles(sync_mask_overlay)
        } else {
            Vec::new()
        };
        let cols = self.stroke_tile_cols as usize;
        let mut flushed_any = false;
        for ty in 0..self.stroke_tile_rows {
            for tx in 0..self.stroke_tile_cols {
                let tidx = (ty as usize) * cols + (tx as usize);
                if !self.stroke_tiles_dirty[tidx] {
                    continue;
                }
                let (tw, th, bgra) = self.build_stroke_tile_bgra(
                    tx,
                    ty,
                    sync_mask_overlay,
                    self.display_opacity_pct,
                );
                let next = bgra_to_render_image(tw, th, bgra);
                if let Some(old) = std::mem::replace(&mut self.stroke_tiles[tidx], next) {
                    dropped.push(old);
                }
                self.stroke_tiles_dirty[tidx] = false;
                flushed_any = true;
            }
        }
        if flushed_any {
            self.stroke_tile_style = Some((sync_mask_overlay, self.display_opacity_pct));
            self.last_image_flush = Some(Instant::now());
        }
        dropped
    }

    pub fn settle_stroke_tiles(&mut self, sync_mask_overlay: bool) -> Vec<Arc<gpui::RenderImage>> {
        self.tile_settle_deadline = None;
        self.stroke_tile_style = None;
        self.stroke_tiles_dirty.fill(false);
        let mut dropped = self.flush_dirty_images(sync_mask_overlay);
        for slot in &mut self.stroke_tiles {
            if let Some(old) = slot.take() {
                dropped.push(old);
            }
        }
        dropped
    }

    pub fn sync_dirty_mask_tiles(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        if self.has_stroke_tiles() {
            return self.settle_stroke_tiles(true);
        }
        let mut dropped = Vec::new();
        if self.mask_image.is_none() || self.mask_dirty {
            let next_mask = self.make_mask_render_image();
            if let Some(old) = std::mem::replace(&mut self.mask_image, next_mask) {
                dropped.push(old);
            }
            self.mask_dirty = false;
        }
        dropped
    }

    pub fn make_out_render_image(&self) -> Option<Arc<gpui::RenderImage>> {
        let (w, h) = self.dimensions();
        bgra_to_render_image(w, h, self.out_bgra.clone())
    }

    pub fn make_mask_render_image(&self) -> Option<Arc<gpui::RenderImage>> {
        let (w, h) = self.dimensions();
        bgra_to_render_image(w, h, self.mask_bgra.clone())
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
        if self.active_brush.is_some() {
            let _ = self.commit_stroke_patch();
        }
        self.tile_settle_deadline = None;
        self.stroke_baseline = Some(self.mask.as_raw().clone());
        self.stroke_bbox = None;
        self.active_brush = Some(mode);
        self.last_img_pos = Some((x, y));
        let changed = self.paint_capsule(x, y, x, y, radius, hardness, mode.mask_value());
        let dropped = if changed {
            self.dirty = true;
            self.flush_dirty_stroke_tiles(sync_mask_overlay)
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
            .last_image_flush
            .map(|t| t.elapsed() >= STROKE_FLUSH_INTERVAL)
            .unwrap_or(true);
        let dropped = if should_flush && self.stroke_tiles_dirty.iter().any(|&d| d) {
            self.flush_dirty_stroke_tiles(sync_mask_overlay)
        } else {
            Vec::new()
        };
        (changed, dropped)
    }

    fn commit_stroke_patch(&mut self) -> bool {
        let baseline = self.stroke_baseline.take();
        let bbox = self.stroke_bbox.take();
        let (Some(base_mask), Some((x0, y0, x1, y1))) = (baseline, bbox) else {
            return false;
        };
        let pw = x1 - x0 + 1;
        let ph = y1 - y0 + 1;
        let (img_w, _) = self.dimensions();
        let stride = img_w as usize;
        let mut prev = Vec::with_capacity((pw as usize) * (ph as usize));
        for py in y0..=y1 {
            let row_start = (py as usize) * stride + (x0 as usize);
            prev.extend_from_slice(&base_mask[row_start..row_start + (pw as usize)]);
        }
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(MaskUndoPatch {
            x: x0,
            y: y0,
            w: pw,
            h: ph,
            prev,
        });
        true
    }

    pub fn end_stroke(
        &mut self,
        sync_mask_overlay: bool,
        sync_issue_overlay: bool,
    ) -> Vec<Arc<gpui::RenderImage>> {
        let mut dropped = Vec::new();
        if self.active_brush.take().is_some() {
            self.last_img_pos = None;
            let had_changes = self.commit_stroke_patch();
            dropped.extend(self.flush_dirty_stroke_tiles(sync_mask_overlay));
            let live_tiles = self.stroke_tiles.iter().filter(|s| s.is_some()).count();
            if live_tiles >= MAX_LIVE_STROKE_TILES {
                dropped.extend(self.settle_stroke_tiles(sync_mask_overlay));
            } else if self.has_stroke_tiles() {
                self.tile_settle_deadline = Some(Instant::now() + TILE_SETTLE_DELAY);
            }
            if had_changes {
                if sync_issue_overlay {
                    if let Some(old_issue) = self.refresh_issue_overlay() {
                        dropped.push(old_issue);
                    }
                } else {
                    self.issue_overlay_dirty = true;
                }
            }
            self.dirty = self.mask.as_raw() != &self.saved_mask;
        }
        dropped
    }

    pub fn undo(
        &mut self,
        sync_mask_overlay: bool,
        sync_issue_overlay: bool,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if self.active_brush.is_some() {
            self.active_brush = None;
            self.last_img_pos = None;
            let _ = self.commit_stroke_patch();
        }
        let Some(patch) = self.undo_stack.pop() else {
            return (false, Vec::new());
        };
        let (w, h) = self.dimensions();
        let stride = w as usize;
        let b_raw = self.base.as_raw();
        let t_raw = self.top.as_raw();
        let m_raw: &mut [u8] = self.mask.as_mut();
        let x_end = patch.x.saturating_add(patch.w).min(w);
        let y_end = patch.y.saturating_add(patch.h).min(h);
        for (row_i, py) in (patch.y..y_end).enumerate() {
            let row_off = (py as usize) * stride;
            let patch_row_off = row_i * (patch.w as usize);
            for (col_i, px) in (patch.x..x_end).enumerate() {
                let idx = row_off + (px as usize);
                let m = patch.prev[patch_row_off + col_i];
                m_raw[idx] = m;
                write_composited_pixel_bgra(
                    b_raw,
                    t_raw,
                    m,
                    idx * 3,
                    idx * 4,
                    &mut self.out_bgra,
                    &mut self.mask_bgra,
                );
            }
        }
        self.out_dirty = true;
        self.mask_dirty = true;
        if patch.x < x_end && patch.y < y_end {
            self.mark_stroke_tiles_dirty(patch.x, patch.y, x_end - 1, y_end - 1);
        }
        let mut dropped = self.flush_dirty_stroke_tiles(sync_mask_overlay);
        let live_tiles = self.stroke_tiles.iter().filter(|s| s.is_some()).count();
        if live_tiles >= MAX_LIVE_STROKE_TILES {
            dropped.extend(self.settle_stroke_tiles(sync_mask_overlay));
        } else if self.has_stroke_tiles() {
            self.tile_settle_deadline = Some(Instant::now() + TILE_SETTLE_DELAY);
        }
        self.active_brush = None;
        self.last_img_pos = None;
        self.stroke_baseline = None;
        self.stroke_bbox = None;
        self.dirty = self.mask.as_raw() != &self.saved_mask;
        if sync_issue_overlay {
            if let Some(old_issue) = self.refresh_issue_overlay() {
                dropped.push(old_issue);
            }
        } else {
            self.issue_overlay_dirty = true;
        }
        (true, dropped)
    }

    pub fn refresh_issue_overlay(&mut self) -> Option<Arc<gpui::RenderImage>> {
        let (img, cnt) = build_issue_overlay(
            &self.base,
            &self.top,
            &self.mask,
            self.review_text.as_ref(),
        );
        self.issue_pixel_count = cnt;
        self.issue_overlay_dirty = false;
        std::mem::replace(&mut self.issue_image, img)
    }

    pub fn sync_issue_overlay(&mut self) -> Option<Arc<gpui::RenderImage>> {
        if self.issue_overlay_dirty
            || (self.issue_image.is_none()
                && self.review_text.is_some()
                && self.issue_pixel_count > 0)
        {
            self.refresh_issue_overlay()
        } else {
            None
        }
    }

    pub fn ensure_issue_overlay(&mut self) -> Option<Arc<gpui::RenderImage>> {
        self.sync_issue_overlay()
    }

    pub fn compose_flattened_rgb(&self) -> RgbImage {
        composite_direct_overlay(&self.base, &self.top, &self.mask)
    }

    /// Paints a filled capsule from (x0, y0) to (x1, y1) with configurable hardness (0.0..=1.0),
    /// updating the pre-swizzled BGRA buffers in-place for tear-free full-image GPU upload.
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
        let mut c_min_x = u32::MAX;
        let mut c_min_y = u32::MAX;
        let mut c_max_x = 0u32;
        let mut c_max_y = 0u32;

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
                        c_min_x = c_min_x.min(px);
                        c_min_y = c_min_y.min(py);
                        c_max_x = c_max_x.max(px);
                        c_max_y = c_max_y.max(py);
                        let rgb_off = idx * 3;
                        let bgra_off = idx * 4;
                        write_composited_pixel_bgra(
                            b_raw,
                            t_raw,
                            new_m,
                            rgb_off,
                            bgra_off,
                            &mut self.out_bgra,
                            &mut self.mask_bgra,
                        );
                    }
                }
            }
        }

        if changed {
            self.out_dirty = true;
            self.mask_dirty = true;
            self.mark_stroke_tiles_dirty(c_min_x, c_min_y, c_max_x, c_max_y);
            self.stroke_bbox = Some(match self.stroke_bbox {
                Some((ax0, ay0, ax1, ay1)) => (
                    ax0.min(c_min_x),
                    ay0.min(c_min_y),
                    ax1.max(c_max_x),
                    ay1.max(c_max_y),
                ),
                None => (c_min_x, c_min_y, c_max_x, c_max_y),
            });
        }
        changed
    }
}

fn bgra_to_render_image(w: u32, h: u32, bgra: Vec<u8>) -> Option<Arc<gpui::RenderImage>> {
    RgbaImage::from_raw(w, h, bgra)
        .map(|img| Arc::new(gpui::RenderImage::new(vec![image::Frame::new(img)])))
}

#[inline]
fn write_stroke_tile_pixel_bgra(
    b_raw: &[u8],
    out_bgra: &[u8],
    mask_bgra: &[u8],
    idx: usize,
    show_mask_overlay: bool,
    ta: u32,
    dst: &mut [u8],
) {
    let s4 = idx * 4;
    let (mut b, mut g, mut r) = if ta >= 255 {
        (
            out_bgra[s4] as u32,
            out_bgra[s4 + 1] as u32,
            out_bgra[s4 + 2] as u32,
        )
    } else {
        let s3 = idx * 3;
        let inv_ta = 255 - ta;
        (
            (b_raw[s3 + 2] as u32 * inv_ta + out_bgra[s4] as u32 * ta + 127) / 255,
            (b_raw[s3 + 1] as u32 * inv_ta + out_bgra[s4 + 1] as u32 * ta + 127) / 255,
            (b_raw[s3] as u32 * inv_ta + out_bgra[s4 + 2] as u32 * ta + 127) / 255,
        )
    };
    let ma = if show_mask_overlay {
        let raw_ma = mask_bgra[s4 + 3] as u32;
        if ta >= 255 {
            raw_ma
        } else {
            (raw_ma * ta + 127) / 255
        }
    } else {
        0
    };
    if ma > 0 {
        let inv_ma = 255 - ma;
        b = (b * inv_ma + mask_bgra[s4] as u32 * ma + 127) / 255;
        g = (g * inv_ma + mask_bgra[s4 + 1] as u32 * ma + 127) / 255;
        r = (r * inv_ma + mask_bgra[s4 + 2] as u32 * ma + 127) / 255;
    }
    dst[0] = b as u8;
    dst[1] = g as u8;
    dst[2] = r as u8;
    dst[3] = 255;
}

#[inline]
fn write_composited_pixel_bgra(
    b_raw: &[u8],
    t_raw: &[u8],
    m: u8,
    rgb_off: usize,
    bgra_off: usize,
    out_bgra: &mut [u8],
    mask_bgra: &mut [u8],
) {
    if m == 255 {
        out_bgra[bgra_off] = t_raw[rgb_off + 2];
        out_bgra[bgra_off + 1] = t_raw[rgb_off + 1];
        out_bgra[bgra_off + 2] = t_raw[rgb_off];
        out_bgra[bgra_off + 3] = 255;

        mask_bgra[bgra_off] = 68;
        mask_bgra[bgra_off + 1] = 68;
        mask_bgra[bgra_off + 2] = 239;
        mask_bgra[bgra_off + 3] = 115;
    } else if m == 0 {
        out_bgra[bgra_off] = b_raw[rgb_off + 2];
        out_bgra[bgra_off + 1] = b_raw[rgb_off + 1];
        out_bgra[bgra_off + 2] = b_raw[rgb_off];
        out_bgra[bgra_off + 3] = 255;

        mask_bgra[bgra_off] = 0;
        mask_bgra[bgra_off + 1] = 0;
        mask_bgra[bgra_off + 2] = 0;
        mask_bgra[bgra_off + 3] = 0;
    } else {
        let a = m as u32;
        let inv = 255 - a;
        out_bgra[bgra_off] =
            ((b_raw[rgb_off + 2] as u32 * inv + t_raw[rgb_off + 2] as u32 * a + 127) / 255) as u8;
        out_bgra[bgra_off + 1] =
            ((b_raw[rgb_off + 1] as u32 * inv + t_raw[rgb_off + 1] as u32 * a + 127) / 255) as u8;
        out_bgra[bgra_off + 2] =
            ((b_raw[rgb_off] as u32 * inv + t_raw[rgb_off] as u32 * a + 127) / 255) as u8;
        out_bgra[bgra_off + 3] = 255;

        mask_bgra[bgra_off] = 68;
        mask_bgra[bgra_off + 1] = 68;
        mask_bgra[bgra_off + 2] = 239;
        mask_bgra[bgra_off + 3] = ((115 * a + 127) / 255) as u8;
    }
}

fn fill_full_bgra(
    base: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    out_bgra: &mut [u8],
    mask_bgra: &mut [u8],
) {
    assert_eq!(
        base.dimensions(),
        top.dimensions(),
        "base and top dimensions must match"
    );
    assert_eq!(
        base.dimensions(),
        mask.dimensions(),
        "base and mask dimensions must match"
    );
    let expected_bgra_len = (base.width() as usize) * (base.height() as usize) * 4;
    assert_eq!(
        out_bgra.len(),
        expected_bgra_len,
        "out_bgra length must match image dimensions"
    );
    assert_eq!(
        mask_bgra.len(),
        expected_bgra_len,
        "mask_bgra length must match image dimensions"
    );
    let b_raw = base.as_raw();
    let t_raw = top.as_raw();
    let m_raw = mask.as_raw();
    for (idx, &m) in m_raw.iter().enumerate() {
        let rgb_off = idx * 3;
        let bgra_off = idx * 4;
        write_composited_pixel_bgra(b_raw, t_raw, m, rgb_off, bgra_off, out_bgra, mask_bgra);
    }
}

fn count_issue_pixels(
    base: &RgbImage,
    top: &RgbImage,
    mask: &GrayImage,
    review_text: Option<&GrayImage>,
) -> usize {
    let Some(text) = review_text else {
        return 0;
    };
    if text.dimensions() != base.dimensions() {
        return 0;
    }
    audit_issue_mask(base, top, mask, text)
        .as_raw()
        .iter()
        .filter(|&&v| v > 0)
        .count()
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
            None,
        )
        .expect("matching dimensions should succeed");

        let initial_out = session.out_image.clone().expect("initial out_image");
        assert!(!session.out_dirty);
        assert!(!session.has_stroke_tiles());

        let (changed, dropped_begin) =
            session.begin_stroke(BrushStrokeMode::RevealTop, 5.0, 10.0, 4, 1.0, true);
        assert!(changed);
        assert!(dropped_begin.is_empty());
        assert!(session.has_stroke_tiles());
        assert!(Arc::ptr_eq(&initial_out, session.out_image.as_ref().unwrap()));

        let (changed_cont, dropped_cont) = session.continue_stroke(25.0, 10.0, 4, 1.0, true);
        assert!(changed_cont);
        // Immediate follow-up within 16ms throttles tile flush until end_stroke.
        assert!(dropped_cont.is_empty());
        assert!(session.out_dirty);

        let dropped_end = session.end_stroke(true, true);
        assert!(!dropped_end.is_empty());
        assert!(session.has_stroke_tiles());
        assert!(session.has_pending_tile_settle());
        assert!(session.out_dirty);
        assert!(Arc::ptr_eq(&initial_out, session.out_image.as_ref().unwrap()));
        assert!(session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        assert_eq!(
            &session.out_bgra[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3],
            &[230, 220, 210]
        );

        let settled = session.settle_stroke_tiles(true);
        assert!(!settled.is_empty());
        assert!(!session.has_stroke_tiles());
        assert!(!session.has_pending_tile_settle());
        assert!(!session.out_dirty);
        assert!(session.mask_image.is_some());
        assert!(!Arc::ptr_eq(&initial_out, session.out_image.as_ref().unwrap()));

        let settled_out = session.out_image.clone().unwrap();
        let (changed_restore, dropped_restore) =
            session.begin_stroke(BrushStrokeMode::RestoreBase, 15.0, 10.0, 4, 1.0, true);
        assert!(changed_restore);
        assert!(dropped_restore.is_empty());
        assert!(Arc::ptr_eq(&settled_out, session.out_image.as_ref().unwrap()));
        let _ = session.end_stroke(true, true);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert_eq!(
            &session.out_bgra[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3],
            &[30, 20, 10]
        );

        let full_mask_bytes = (40 * 40) as usize;
        assert_eq!(session.undo_stack.len(), 2);
        assert!(
            session.undo_stack[0].prev.len() < full_mask_bytes / 2,
            "first undo patch ({} bytes) should be much smaller than full mask ({} bytes)",
            session.undo_stack[0].prev.len(),
            full_mask_bytes
        );
        assert!(
            session.undo_stack[1].prev.len() < full_mask_bytes / 4,
            "second undo patch ({} bytes) should be much smaller than full mask ({} bytes)",
            session.undo_stack[1].prev.len(),
            full_mask_bytes
        );

        let flat = session.compose_flattened_rgb();
        for (p, (b, t)) in flat.pixels().zip(base.pixels().zip(top.pixels())) {
            assert!(p == b || p == t);
        }

        let (undone1, dropped_u1) = session.undo(true, true);
        assert!(undone1);
        assert!(!dropped_u1.is_empty());
        assert!(session.has_stroke_tiles());
        assert!(Arc::ptr_eq(&settled_out, session.out_image.as_ref().unwrap()));
        assert!(session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        let (undone2, _) = session.undo(true, true);
        assert!(undone2);
        assert!(!session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert!(!session.undo(true, true).0);
        let _ = session.settle_stroke_tiles(true);
        assert!(!session.has_stroke_tiles());
    }

    #[test]
    fn stroke_tiles_isolate_dirty_tile_and_match_mask_and_opacity_composite() {
        let base = RgbImage::from_pixel(600, 600, Rgb([10, 20, 30]));
        let top = RgbImage::from_pixel(600, 600, Rgb([210, 220, 230]));
        let mask = GrayImage::from_pixel(600, 600, Luma([255]));
        let mut session = EditorSession::new(
            0,
            dummy_ref("p1"),
            Some(dummy_ref("t1")),
            base,
            top,
            Some(mask),
            None,
            None,
        )
        .expect("matching dimensions should succeed");

        assert_eq!(session.stroke_tile_cols, 3);
        assert_eq!(session.stroke_tile_rows, 3);
        assert_eq!(session.stroke_tile_rect(2, 2), (512, 512, 88, 88));

        let initial_out = session.out_image.clone().unwrap();
        let (changed, dropped) =
            session.begin_stroke(BrushStrokeMode::RestoreBase, 50.0, 50.0, 4, 1.0, true);
        assert!(changed);
        assert!(dropped.is_empty());
        let _ = session.end_stroke(true, false);
        assert!(Arc::ptr_eq(&initial_out, session.out_image.as_ref().unwrap()));

        // Only tile (0, 0) should be populated; the other 8 tiles remain None.
        assert!(session.stroke_tiles[0].is_some());
        assert_eq!(
            session.stroke_tiles.iter().filter(|s| s.is_some()).count(),
            1
        );

        let (tw, th, bgra_full) = session.build_stroke_tile_bgra(0, 0, true, 100);
        assert_eq!((tw, th), (256, 256));
        let erased_off = (50 * 256 + 50) * 4;
        assert_eq!(&bgra_full[erased_off..erased_off + 4], &[30, 20, 10, 255]);
        // Pixel outside brush radius keeps mask (alpha 115, BGR [68, 68, 239]) over top [230, 220, 210]
        let exp_b = ((230u32 * 140 + 68 * 115 + 127) / 255) as u8;
        let exp_g = ((220u32 * 140 + 68 * 115 + 127) / 255) as u8;
        let exp_r = ((210u32 * 140 + 239 * 115 + 127) / 255) as u8;
        let masked_off = (10 * 256 + 10) * 4;
        assert_eq!(
            &bgra_full[masked_off..masked_off + 4],
            &[exp_b, exp_g, exp_r, 255]
        );

        // Changing opacity style settles existing tiles cleanly, then new strokes bake the new opacity.
        let style_dropped = session.sync_display_style(true, 50);
        assert!(!style_dropped.is_empty());
        assert!(!session.has_stroke_tiles());

        let (changed2, _) =
            session.begin_stroke(BrushStrokeMode::RestoreBase, 100.0, 100.0, 4, 1.0, true);
        assert!(changed2);
        let _ = session.end_stroke(true, false);
        assert!(session.has_stroke_tiles());

        let (_, _, bgra_half) = session.build_stroke_tile_bgra(0, 0, true, 50);
        let ta = (50u32 * 255 + 50) / 100;
        let inv_ta = 255 - ta;
        let mid_b = (30u32 * inv_ta + 230 * ta + 127) / 255;
        let mid_g = (20u32 * inv_ta + 220 * ta + 127) / 255;
        let mid_r = (10u32 * inv_ta + 210 * ta + 127) / 255;
        let ma = (115u32 * ta + 127) / 255;
        let inv_ma = 255 - ma;
        let exp50_b = ((mid_b * inv_ma + 68 * ma + 127) / 255) as u8;
        let exp50_g = ((mid_g * inv_ma + 68 * ma + 127) / 255) as u8;
        let exp50_r = ((mid_r * inv_ma + 239 * ma + 127) / 255) as u8;
        assert_eq!(
            &bgra_half[masked_off..masked_off + 4],
            &[exp50_b, exp50_g, exp50_r, 255]
        );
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
            None,
        )
        .expect("matching dimensions should succeed");
        assert!(!session.dirty);

        // Two strokes then undo both back to initial state -> dirty == false.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 8.0, 8.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(session.dirty);
        assert!(session.issue_overlay_dirty);
        assert!(session.ensure_issue_overlay().is_none());
        assert!(!session.issue_overlay_dirty);

        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 28.0, 28.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(session.dirty);

        assert!(session.undo(false, false).0);
        assert!(session.dirty);
        assert!(session.undo(false, false).0);
        assert!(!session.dirty);

        // Stroke -> mark_saved -> dirty == false -> another stroke -> dirty == true -> undo -> dirty == false.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 10.0, 10.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(session.dirty);

        session.mark_saved();
        assert!(!session.dirty);

        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(session.dirty);

        assert!(session.undo(false, false).0);
        assert!(!session.dirty);

        // Painting back to the exact saved mask clears dirty on end_stroke.
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(session.dirty);
        let _ = session.begin_stroke(BrushStrokeMode::RestoreBase, 30.0, 30.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        assert!(!session.dirty);
    }

    #[test]
    fn new_rejects_mismatched_layer_dimensions() {
        let base = RgbImage::from_pixel(40, 40, Rgb([10, 20, 30]));
        let top_ok = RgbImage::from_pixel(40, 40, Rgb([210, 220, 230]));
        let top_bad = RgbImage::from_pixel(30, 40, Rgb([210, 220, 230]));
        let mask_bad = GrayImage::from_pixel(40, 30, Luma([0]));
        let review_bad = GrayImage::from_pixel(20, 20, Luma([0]));

        assert!(EditorSession::new(
            0,
            dummy_ref("p1"),
            None,
            base.clone(),
            top_bad,
            None,
            None,
            None,
        )
        .is_err());
        assert!(EditorSession::new(
            0,
            dummy_ref("p1"),
            None,
            base.clone(),
            top_ok.clone(),
            Some(mask_bad),
            None,
            None,
        )
        .is_err());
        assert!(EditorSession::new(
            0,
            dummy_ref("p1"),
            None,
            base,
            top_ok,
            None,
            Some(review_bad),
            None,
        )
        .is_err());
    }

    #[test]
    fn undo_during_active_stroke_commits_and_reverts_in_progress_stroke() {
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
            None,
        )
        .expect("matching dimensions should succeed");
        let before = session.mask.clone();

        let (changed, _) =
            session.begin_stroke(BrushStrokeMode::RevealTop, 12.0, 12.0, 6, 1.0, false);
        assert!(changed);
        assert!(session.active_brush.is_some());
        assert_ne!(session.mask, before);

        // Pressing Ctrl+Z while still holding the mouse button reverts the active stroke.
        let (undone, _) = session.undo(false, false);
        assert!(undone);
        assert!(session.active_brush.is_none());
        assert_eq!(session.mask, before);
        assert!(!session.dirty);
    }
}
