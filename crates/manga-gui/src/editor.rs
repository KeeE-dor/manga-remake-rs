use image::{GrayImage, Luma, RgbImage, RgbaImage};
use manga_core::overlay_quality::audit_issue_mask;
use manga_core::project::composite_direct_overlay;
use manga_core::split::PageRef;
use std::sync::Arc;

pub const MIN_BRUSH_RADIUS: u32 = 4;
pub const MAX_BRUSH_RADIUS: u32 = 120;
pub const DEFAULT_BRUSH_RADIUS: u32 = 24;
const MAX_UNDO_STEPS: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorViewMode {
    Single,
    SideBySide,
    Swipe,
}

impl Default for EditorViewMode {
    fn default() -> Self {
        Self::Single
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
}

#[derive(Debug, Clone)]
pub struct EditorSession {
    pub row_idx: usize,
    pub raw_page: PageRef,
    pub top_page: Option<PageRef>,
    pub base: Arc<RgbImage>,
    pub top: Arc<RgbImage>,
    pub mask: GrayImage,
    pub review_text: Option<GrayImage>,
    pub out_rgba: Vec<u8>,
    pub mask_rgba: Vec<u8>,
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
        let base = Arc::new(base);
        let top = Arc::new(top);

        let mut out_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut mask_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        fill_full_rgba(&base, &top, &mask, &mut out_rgba, &mut mask_rgba);

        let (issue_image, issue_pixel_count) =
            build_issue_overlay(&base, &top, &mask, review_text.as_ref());

        Self {
            row_idx,
            raw_page,
            top_page,
            base,
            top,
            mask,
            review_text,
            out_rgba,
            mask_rgba,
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

    pub fn dimensions(&self) -> (u32, u32) {
        self.base.dimensions()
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

    pub fn begin_stroke(&mut self, mode: BrushStrokeMode, x: f32, y: f32, radius: u32) -> bool {
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.mask.as_raw().clone());
        self.active_brush = Some(mode);
        self.last_img_pos = Some((x, y));
        let changed = self.paint_capsule(x, y, x, y, radius, mode.mask_value());
        if changed {
            self.dirty = true;
        }
        changed
    }

    pub fn continue_stroke(&mut self, x: f32, y: f32, radius: u32) -> bool {
        let Some(mode) = self.active_brush else {
            return false;
        };
        let (x0, y0) = self.last_img_pos.unwrap_or((x, y));
        self.last_img_pos = Some((x, y));
        let changed = self.paint_capsule(x0, y0, x, y, radius, mode.mask_value());
        if changed {
            self.dirty = true;
        }
        changed
    }

    pub fn end_stroke(&mut self) {
        if self.active_brush.is_some() {
            self.active_brush = None;
            self.last_img_pos = None;
            self.refresh_issue_overlay();
        }
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev_mask) = self.undo_stack.pop() else {
            return false;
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
            self.active_brush = None;
            self.last_img_pos = None;
            self.dirty = true;
            self.refresh_issue_overlay();
            true
        } else {
            false
        }
    }

    pub fn refresh_issue_overlay(&mut self) {
        let (img, cnt) = build_issue_overlay(
            &self.base,
            &self.top,
            &self.mask,
            self.review_text.as_ref(),
        );
        self.issue_image = img;
        self.issue_pixel_count = cnt;
    }

    pub fn compose_flattened_rgb(&self) -> RgbImage {
        composite_direct_overlay(&self.base, &self.top, &self.mask)
    }

    /// Paints a filled capsule from (x0, y0) to (x1, y1) with the given pixel radius,
    /// updating only the affected bounding box in `mask`, `out_rgba`, and `mask_rgba`.
    fn paint_capsule(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: u32,
        value: u8,
    ) -> bool {
        let (w, h) = self.dimensions();
        if w == 0 || h == 0 {
            return false;
        }
        let r = (radius.clamp(MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS) as f32).max(1.0);
        let r2 = r * r;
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
                    if m_raw[idx] != value {
                        m_raw[idx] = value;
                        changed = true;
                        let rgb_off = idx * 3;
                        let rgba_off = idx * 4;
                        if value >= 128 {
                            self.out_rgba[rgba_off] = t_raw[rgb_off];
                            self.out_rgba[rgba_off + 1] = t_raw[rgb_off + 1];
                            self.out_rgba[rgba_off + 2] = t_raw[rgb_off + 2];
                            self.out_rgba[rgba_off + 3] = 255;

                            self.mask_rgba[rgba_off] = 239;
                            self.mask_rgba[rgba_off + 1] = 68;
                            self.mask_rgba[rgba_off + 2] = 68;
                            self.mask_rgba[rgba_off + 3] = 115;
                        } else {
                            self.out_rgba[rgba_off] = b_raw[rgb_off];
                            self.out_rgba[rgba_off + 1] = b_raw[rgb_off + 1];
                            self.out_rgba[rgba_off + 2] = b_raw[rgb_off + 2];
                            self.out_rgba[rgba_off + 3] = 255;

                            self.mask_rgba[rgba_off] = 0;
                            self.mask_rgba[rgba_off + 1] = 0;
                            self.mask_rgba[rgba_off + 2] = 0;
                            self.mask_rgba[rgba_off + 3] = 0;
                        }
                    }
                }
            }
        }
        changed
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
        if m >= 128 {
            out_rgba[rgba_off] = t_raw[rgb_off];
            out_rgba[rgba_off + 1] = t_raw[rgb_off + 1];
            out_rgba[rgba_off + 2] = t_raw[rgb_off + 2];
            out_rgba[rgba_off + 3] = 255;

            mask_rgba[rgba_off] = 239;
            mask_rgba[rgba_off + 1] = 68;
            mask_rgba[rgba_off + 2] = 68;
            mask_rgba[rgba_off + 3] = 115;
        } else {
            out_rgba[rgba_off] = b_raw[rgb_off];
            out_rgba[rgba_off + 1] = b_raw[rgb_off + 1];
            out_rgba[rgba_off + 2] = b_raw[rgb_off + 2];
            out_rgba[rgba_off + 3] = 255;

            mask_rgba[rgba_off] = 0;
            mask_rgba[rgba_off + 1] = 0;
            mask_rgba[rgba_off + 2] = 0;
            mask_rgba[rgba_off + 3] = 0;
        }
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
    // Render bright amber-red highlight with a 2px halo so missed-text spots stand out immediately.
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

        // Initially all base
        assert_eq!(session.mask.get_pixel(10, 10)[0], 0);
        assert_eq!(&session.out_rgba[(10 * 40 + 10) * 4..(10 * 40 + 10) * 4 + 3], &[10, 20, 30]);

        // Left-click drag capsule from (5, 10) to (25, 10) reveals top
        assert!(session.begin_stroke(BrushStrokeMode::RevealTop, 5.0, 10.0, 4));
        assert!(session.continue_stroke(25.0, 10.0, 4));
        session.end_stroke();
        assert!(session.dirty);
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        assert_eq!(&session.out_rgba[(15 * 40 + 15) * 4..(15 * 40 + 15) * 4 + 3], &[10, 20, 30]);
        assert_eq!(&session.out_rgba[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3], &[210, 220, 230]);

        // Right-click restore at (15, 10) brings back HD base
        assert!(session.begin_stroke(BrushStrokeMode::RestoreBase, 15.0, 10.0, 4));
        session.end_stroke();
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert_eq!(&session.out_rgba[(10 * 40 + 15) * 4..(10 * 40 + 15) * 4 + 3], &[10, 20, 30]);

        // Every pixel in composed RGB must strictly be base or top (0 third-party pixels)
        let flat = session.compose_flattened_rgb();
        for (p, (b, t)) in flat.pixels().zip(base.pixels().zip(top.pixels())) {
            assert!(p == b || p == t);
        }

        // Ctrl+Z undo restores the revealed state
        assert!(session.undo());
        assert_eq!(session.mask.get_pixel(15, 10)[0], 255);
        // Second Ctrl+Z undo restores original all-base state
        assert!(session.undo());
        assert_eq!(session.mask.get_pixel(15, 10)[0], 0);
        assert!(!session.undo());
    }
}
