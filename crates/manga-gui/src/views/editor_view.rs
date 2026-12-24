use crate::app::{handle_editor_key_down, MangaRemakeApp};
use crate::editor::{BrushStrokeMode, EditorViewMode, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS};
use crate::state::AppState;
use crate::thumbs::ThumbCache;
use crate::views::render_vertical_scrollbar;
use crate::views::sidebar::ThemePalette;
use gpui::{
    canvas, div, img, prelude::*, px, rgb, AnyElement, Bounds, CursorStyle, Entity, FocusHandle,
    MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, ScrollDelta, ScrollWheelEvent,
    SharedString, UniformListScrollHandle,
};
use std::cell::Cell;
use std::rc::Rc;

fn editor_base_fit_size(width: u32, height: u32, dual_mode: bool) -> (f32, f32) {
    let max_base_w = if dual_mode { 460.0 } else { 920.0 };
    let max_base_h = 680.0;
    if width > 0 && height > 0 {
        let img_w = width as f32;
        let img_h = height as f32;
        let scale = (max_base_w / img_w).min(max_base_h / img_h);
        ((img_w * scale).max(1.0), (img_h * scale).max(1.0))
    } else {
        (460.0, 640.0)
    }
}

fn map_window_to_image(
    pos: gpui::Point<Pixels>,
    bounds: Bounds<Pixels>,
    img_w: u32,
    img_h: u32,
) -> Option<(f32, f32)> {
    let bw = f32::from(bounds.size.width);
    let bh = f32::from(bounds.size.height);
    if bw <= 1.0 || bh <= 1.0 || img_w == 0 || img_h == 0 {
        return None;
    }
    let rx = (f32::from(pos.x) - f32::from(bounds.origin.x)) / bw;
    let ry = (f32::from(pos.y) - f32::from(bounds.origin.y)) / bh;
    if !(0.0..=1.0).contains(&rx) || !(0.0..=1.0).contains(&ry) {
        return None;
    }
    Some((rx * (img_w as f32), ry * (img_h as f32)))
}

fn map_slider_x_to_radius(pos_x: Pixels, bounds: Bounds<Pixels>) -> Option<u32> {
    let bw = f32::from(bounds.size.width);
    if bw <= 1.0 {
        return None;
    }
    let ratio = ((f32::from(pos_x) - f32::from(bounds.origin.x)) / bw).clamp(0.0, 1.0);
    let span = (MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32;
    Some(MIN_BRUSH_RADIUS + (ratio * span).round() as u32)
}

fn map_slider_x_to_percent(pos_x: Pixels, bounds: Bounds<Pixels>) -> Option<u32> {
    let bw = f32::from(bounds.size.width);
    if bw <= 1.0 {
        return None;
    }
    let ratio = ((f32::from(pos_x) - f32::from(bounds.origin.x)) / bw).clamp(0.0, 1.0);
    Some((ratio * 100.0).round() as u32)
}

pub fn render_editor_view(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    editor_focus: FocusHandle,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    brush_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    hardness_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    queue_scroll: UniformListScrollHandle,
    queue_scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    queue_scrollbar_dragging: Rc<Cell<bool>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editable_rows = state.editable_rows();
    let queue_total = editable_rows.len();

    for &r in editable_rows.iter().take(24) {
        if let Some(it) = state.match_items.get(r) {
            let _ = thumb_cache.request(&it.raw_page);
        }
    }

    // Right-hand column: ALL editable images in folder
    let queue_rows = editable_rows.clone();
    let colors_q = pal.clone();
    let ent_q = entity.clone();
    let right_queue = div()
        .w(px(256.0))
        .h_full()
        .flex_shrink_0()
        .bg(rgb(pal.bg_card))
        .border_l_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(12.0))
                .py(px(10.0))
                .border_b_1()
                .border_color(rgb(pal.border))
                .flex()
                .items_center()
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.text_main))
                        .child(format!("页面 ({queue_total})")),
                ),
        )
        .child(if queue_rows.is_empty() {
            div()
                .flex_1()
                .flex()
                .items_center()
                .justify_center()
                .p(px(16.0))
                .text_xs()
                .text_color(rgb(pal.text_subtle))
                .child("暂无页面")
                .into_any_element()
        } else {
            let list_el = gpui::uniform_list(
                SharedString::from("editor-page-queue"),
                queue_rows.len(),
                move |range, _win, cx| {
                    let app = ent_q.read(cx);
                    let st = &app.state;
                    let pal = &colors_q;
                    let tc = &app.thumb_cache;
                    let active_row = st
                        .preview
                        .as_ref()
                        .and_then(|p| p.editor.as_ref().map(|e| e.row_idx));
                    let active_dirty = st
                        .preview
                        .as_ref()
                        .and_then(|p| p.editor.as_ref().map(|e| e.dirty))
                        .unwrap_or(false);
                    range
                        .filter_map(|pos| {
                            let row_idx = *queue_rows.get(pos)?;
                            let item = st.match_items.get(row_idx)?;
                            let is_current = active_row == Some(row_idx);
                            let is_saved = st.editor_row_has_saved_project(row_idx);
                            let (badge, badge_bg, badge_fg) = if is_current && active_dirty {
                                ("未保存", pal.heat_mid_bg, pal.heat_mid_text)
                            } else if is_current {
                                ("当前", pal.accent, pal.accent_text)
                            } else if is_saved {
                                ("已保存", pal.heat_high_bg, pal.heat_high_text)
                            } else {
                                ("待修补", pal.bg_panel, pal.text_subtle)
                            };
                            let thumb = tc.request(&item.raw_page);
                            let ent_click = ent_q.clone();
                            Some(
                                div()
                                    .h(px(88.0))
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .border_b_1()
                                    .border_color(rgb(pal.border))
                                    .bg(rgb(if is_current {
                                        pal.bg_hover
                                    } else {
                                        pal.bg_card
                                    }))
                                    .cursor_pointer()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(10.0))
                                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                        let _ = ent_click.update(cx, |this, cx| {
                                            let auto_save = this.state.editor_auto_save_on_switch;
                                            this.state.editor_navigate_to(row_idx, auto_save);
                                            cx.notify();
                                        });
                                    })
                                    .child(
                                        div()
                                            .w(px(56.0))
                                            .h(px(74.0))
                                            .flex_shrink_0()
                                            .rounded(px(5.0))
                                            .overflow_hidden()
                                            .bg(rgb(pal.bg_panel))
                                            .child(if let Some(ri) = thumb {
                                                img(ri).w_full().h_full().into_any_element()
                                            } else {
                                                div().into_any_element()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .flex()
                                            .flex_col()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(pal.text_main))
                                                    .overflow_hidden()
                                                    .whitespace_nowrap()
                                                    .child(format!(
                                                        "#{} {}",
                                                        row_idx + 1,
                                                        item.raw_page.display_name
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .px(px(6.0))
                                                    .py(px(1.0))
                                                    .rounded(px(4.0))
                                                    .bg(rgb(badge_bg))
                                                    .text_xs()
                                                    .text_color(rgb(badge_fg))
                                                    .child(badge),
                                            ),
                                    ),
                            )
                        })
                        .collect()
                },
            )
            .track_scroll(queue_scroll.clone())
            .flex_1()
            .h_full();
            let sb = render_vertical_scrollbar(
                queue_scroll,
                queue_scrollbar_bounds,
                queue_scrollbar_dragging,
                pal,
                entity.clone(),
            );
            div()
                .flex_1()
                .w_full()
                .overflow_hidden()
                .flex()
                .flex_row()
                .child(list_el)
                .child(sb)
                .into_any_element()
        });

    let ent_key = entity.clone();
    let Some(preview) = state.preview.as_ref() else {
        let placeholder = div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(8.0))
            .bg(rgb(pal.bg_panel))
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(pal.text_main))
                    .child(if state.run_state.is_running {
                        format!("正在加载 {} ...", state.run_state.current_name)
                    } else if queue_total > 0 {
                        "点击右侧页面开始修补".to_string()
                    } else {
                        "暂无可编辑页面".to_string()
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(pal.text_muted))
                    .child("在左下角选择底图与汉化文件夹即可开始编辑"),
            );

        return div()
            .flex_1()
            .h_full()
            .rounded(px(12.0))
            .border_1()
            .border_color(rgb(pal.border))
            .overflow_hidden()
            .flex()
            .flex_row()
            .child(placeholder)
            .child(right_queue)
            .into_any_element();
    };

    let editor = preview.editor.as_ref();
    let view_mode = state.editor_view_mode;
    let dual_mode = view_mode == EditorViewMode::SideBySide;
    let (base_w, base_h) = editor_base_fit_size(preview.width, preview.height, dual_mode);
    let zoom = state.editor_zoom.clamp(0.25, 6.0);
    let stage_w = (base_w * zoom).max(1.0);
    let stage_h = (base_h * zoom).max(1.0);
    let scale = if preview.width > 0 {
        stage_w / (preview.width as f32)
    } else {
        1.0
    };
    let (pan_x, pan_y) = state.editor_pan;

    let raw_ri = preview.raw_image.clone();
    let issue_ri = if state.show_issue_overlay && !state.compare_raw_only {
        editor.and_then(|e| e.issue_image.clone())
    } else {
        None
    };
    let issue_pixels = editor.map(|e| e.issue_pixel_count).unwrap_or(0);
    let cur_row_idx = editor.map(|e| e.row_idx);
    let is_dirty = editor.is_some_and(|e| e.dirty);
    let cur_pos_in_queue = cur_row_idx
        .and_then(|r| editable_rows.iter().position(|&x| x == r))
        .unwrap_or(0);

    let img_w = preview.width;
    let img_h = preview.height;
    let brush_r_screen = ((state.editor_brush_radius as f32) * scale).max(3.0);
    let hover_img_pos = state.editor_hover_img_pos;
    let active_brush = editor.and_then(|e| e.active_brush);

    // Build tiled GPU editable canvas (updates ONLY the touched 128x128 tiles on brush drag!)
    let build_editable_stage = || {
        let bounds_for_prepaint = canvas_bounds.clone();
        let bounds_down_l = canvas_bounds.clone();
        let bounds_down_r = canvas_bounds.clone();
        let bounds_move = canvas_bounds.clone();
        let ent_l = entity.clone();
        let ent_r = entity.clone();
        let ent_mid_down = entity.clone();
        let ent_mid_up = entity.clone();
        let ent_m = entity.clone();
        let ent_ul = entity.clone();
        let ent_ur = entity.clone();

        let mut stage = div()
            .relative()
            .left(px(pan_x))
            .top(px(pan_y))
            .w(px(stage_w))
            .h(px(stage_h))
            .flex_shrink_0()
            .overflow_hidden()
            .bg(rgb(pal.bg_panel))
            .border_1()
            .border_color(rgb(pal.border))
            .cursor(CursorStyle::None);

        if state.compare_raw_only {
            if let Some(ri) = raw_ri.clone() {
                stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
            }
        } else if let Some(ed) = editor {
            // Render 128x128 GPU tile grid (only dirty tiles are re-uploaded on brush move!)
            // Snap tile bounds to integer pixels with slight overlap on opaque output tiles
            // so arbitrary zoom ratios (e.g. 175%) never expose subpixel dark hairline seams.
            for ty in 0..ed.tile_rows {
                for tx in 0..ed.tile_cols {
                    let tidx = (ty * ed.tile_cols + tx) as usize;
                    let (x0, y0, tw, th) = ed.tile_rect(tx, ty);
                    let lx = ((x0 as f32) * scale).floor();
                    let ty_px = ((y0 as f32) * scale).floor();
                    let rx = (((x0 + tw) as f32) * scale).ceil();
                    let by = (((y0 + th) as f32) * scale).ceil();
                    let rw = (rx - lx).max(1.0);
                    let rh = (by - ty_px).max(1.0);
                    let out_rw = if tx + 1 < ed.tile_cols { rw + 1.0 } else { rw };
                    let out_rh = if ty + 1 < ed.tile_rows { rh + 1.0 } else { rh };
                    if let Some(tile_ri) = ed.out_tiles[tidx].clone() {
                        stage = stage.child(
                            div()
                                .absolute()
                                .left(px(lx))
                                .top(px(ty_px))
                                .w(px(out_rw))
                                .h(px(out_rh))
                                .child(img(tile_ri).w_full().h_full()),
                        );
                    }
                    if state.show_mask_overlay {
                        if let Some(mask_ri) = ed.mask_tiles[tidx].clone() {
                            stage = stage.child(
                                div()
                                    .absolute()
                                    .left(px(lx))
                                    .top(px(ty_px))
                                    .w(px(rw))
                                    .h(px(rh))
                                    .child(img(mask_ri).w_full().h_full()),
                            );
                        }
                    }
                }
            }
        } else if let Some(ri) = preview.out_image.clone() {
            stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
        }

        if let Some(ri) = issue_ri.clone() {
            stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
        }

        // Photoshop-style circular brush cursor ring (outer black + inner white high-contrast ring)
        if let Some((hx, hy)) = hover_img_pos {
            let cx_px = hx * scale;
            let cy_px = hy * scale;
            let inner_color = match active_brush {
                Some(BrushStrokeMode::RevealTop) => 0x4ade80,   // bright green while painting overlay
                Some(BrushStrokeMode::RestoreBase) => 0xf87171, // bright red while restoring raw
                None => 0xffffff,
            };
            stage = stage.child(
                div()
                    .absolute()
                    .left(px(cx_px - brush_r_screen))
                    .top(px(cy_px - brush_r_screen))
                    .w(px(brush_r_screen * 2.0))
                    .h(px(brush_r_screen * 2.0))
                    .rounded_full()
                    .border_1()
                    .border_color(rgb(0x000000))
                    .child(
                        div()
                            .size_full()
                            .rounded_full()
                            .border_1()
                            .border_color(rgb(inner_color)),
                    ),
            );
        }

        stage
            .child(
                canvas(
                    move |bounds, _win, _cx| {
                        bounds_for_prepaint.set(bounds);
                    },
                    |_bounds, _state, _win, _cx| {},
                )
                .absolute()
                .inset_0(),
            )
            .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_down_l.get(), img_w, img_h)
                {
                    let _ = ent_l.update(cx, |this, cx| {
                        this.state.editor_hover_img_pos = Some((ix, iy));
                        if !this.state.compare_raw_only {
                            let mode = this.state.editor_brush_mode;
                            let (_, dropped) = this.state.editor_begin_stroke(mode, ix, iy);
                            for old in dropped {
                                let _ = win.drop_image(old);
                            }
                            cx.notify();
                        }
                    });
                }
            })
            .on_mouse_down(MouseButton::Right, move |ev: &MouseDownEvent, win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_down_r.get(), img_w, img_h)
                {
                    let _ = ent_r.update(cx, |this, cx| {
                        this.state.editor_hover_img_pos = Some((ix, iy));
                        if !this.state.compare_raw_only {
                            let mode = this.state.editor_brush_mode.opposite();
                            let (_, dropped) = this.state.editor_begin_stroke(mode, ix, iy);
                            for old in dropped {
                                let _ = win.drop_image(old);
                            }
                            cx.notify();
                        }
                    });
                }
            })
            .on_mouse_down(MouseButton::Middle, move |ev: &MouseDownEvent, _win, cx| {
                let _ = ent_mid_down.update(cx, |this, cx| {
                    this.state.editor_panning = true;
                    this.state.editor_pan_last =
                        Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Middle, move |_ev, _win, cx| {
                let _ = ent_mid_up.update(cx, |this, cx| {
                    this.state.editor_panning = false;
                    this.state.editor_pan_last = None;
                    cx.notify();
                });
            })
            .on_mouse_move(move |ev: &MouseMoveEvent, win, cx| {
                let b = bounds_move.get();
                let pos = map_window_to_image(ev.position, b, img_w, img_h);
                let _ = ent_m.update(cx, |this, cx| {
                    if this.state.editor_panning {
                        let cur = (f32::from(ev.position.x), f32::from(ev.position.y));
                        if let Some((lx, ly)) = this.state.editor_pan_last {
                            this.state.editor_pan.0 += cur.0 - lx;
                            this.state.editor_pan.1 += cur.1 - ly;
                        }
                        this.state.editor_pan_last = Some(cur);
                        cx.notify();
                        return;
                    }
                    if pos.is_none() && this.state.editor_hover_img_pos.is_none() {
                        return;
                    }
                    this.state.editor_hover_img_pos = pos;
                    if let Some((ix, iy)) = pos {
                        let (_, dropped) = this.state.editor_continue_stroke(ix, iy);
                        for old in dropped {
                            let _ = win.drop_image(old);
                        }
                    }
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Left, move |_ev, win, cx| {
                let _ = ent_ul.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Right, move |_ev, win, cx| {
                let _ = ent_ur.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
    };

    // Continuous brush size slider (4..=120 px)
    let brush_ratio = ((state.editor_brush_radius.saturating_sub(MIN_BRUSH_RADIUS)) as f32
        / ((MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32))
        .clamp(0.0, 1.0);
    let slider_w = 110.0_f32;
    let thumb_left = (brush_ratio * (slider_w - 12.0)).clamp(0.0, slider_w - 12.0);
    let sb_prepaint = brush_slider_bounds.clone();
    let sb_down = brush_slider_bounds.clone();
    let sb_move = brush_slider_bounds.clone();
    let ent_sb_down = entity.clone();
    let ent_sb_move = entity.clone();
    let ent_sb_up = entity.clone();

    let continuous_brush_slider = div()
        .relative()
        .w(px(slider_w))
        .h(px(20.0))
        .cursor_pointer()
        .flex()
        .items_center()
        .child(
            div()
                .w_full()
                .h(px(6.0))
                .rounded(px(3.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(gpui::relative(brush_ratio))
                        .bg(rgb(pal.accent)),
                ),
        )
        .child(
            div()
                .absolute()
                .left(px(thumb_left))
                .top(px(4.0))
                .w(px(12.0))
                .h(px(12.0))
                .rounded_full()
                .bg(rgb(0xffffff))
                .border_2()
                .border_color(rgb(pal.accent)),
        )
        .child(
            canvas(
                move |bounds, _win, _cx| {
                    sb_prepaint.set(bounds);
                },
                |_bounds, _state, _win, _cx| {},
            )
            .absolute()
            .inset_0(),
        )
        .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, _win, cx| {
            if let Some(r) = map_slider_x_to_radius(ev.position.x, sb_down.get()) {
                let _ = ent_sb_down.update(cx, |this, cx| {
                    this.state.brush_slider_dragging = true;
                    this.state.editor_brush_radius = r;
                    cx.notify();
                });
            }
        })
        .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
            let b = sb_move.get();
            let _ = ent_sb_move.update(cx, |this, cx| {
                if this.state.brush_slider_dragging {
                    if let Some(r) = map_slider_x_to_radius(ev.position.x, b) {
                        this.state.editor_brush_radius = r;
                        cx.notify();
                    }
                }
            });
        })
        .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
            let _ = ent_sb_up.update(cx, |this, cx| {
                this.state.brush_slider_dragging = false;
                cx.notify();
            });
        });

    // Continuous brush hardness slider (0..=100%)
    let hard_ratio = (state.editor_brush_hardness as f32 / 100.0).clamp(0.0, 1.0);
    let hard_slider_w = 96.0_f32;
    let hard_thumb_left = (hard_ratio * (hard_slider_w - 12.0)).clamp(0.0, hard_slider_w - 12.0);
    let hb_prepaint = hardness_slider_bounds.clone();
    let hb_down = hardness_slider_bounds.clone();
    let hb_move = hardness_slider_bounds.clone();
    let ent_hb_down = entity.clone();
    let ent_hb_move = entity.clone();
    let ent_hb_up = entity.clone();

    let continuous_hardness_slider = div()
        .relative()
        .w(px(hard_slider_w))
        .h(px(20.0))
        .cursor_pointer()
        .flex()
        .items_center()
        .child(
            div()
                .w_full()
                .h(px(6.0))
                .rounded(px(3.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(gpui::relative(hard_ratio))
                        .bg(rgb(pal.accent)),
                ),
        )
        .child(
            div()
                .absolute()
                .left(px(hard_thumb_left))
                .top(px(4.0))
                .w(px(12.0))
                .h(px(12.0))
                .rounded_full()
                .bg(rgb(0xffffff))
                .border_2()
                .border_color(rgb(pal.accent)),
        )
        .child(
            canvas(
                move |bounds, _win, _cx| {
                    hb_prepaint.set(bounds);
                },
                |_bounds, _state, _win, _cx| {},
            )
            .absolute()
            .inset_0(),
        )
        .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, _win, cx| {
            if let Some(p) = map_slider_x_to_percent(ev.position.x, hb_down.get()) {
                let _ = ent_hb_down.update(cx, |this, cx| {
                    this.state.hardness_slider_dragging = true;
                    this.state.editor_brush_hardness = p;
                    cx.notify();
                });
            }
        })
        .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
            let b = hb_move.get();
            let _ = ent_hb_move.update(cx, |this, cx| {
                if this.state.hardness_slider_dragging {
                    if let Some(p) = map_slider_x_to_percent(ev.position.x, b) {
                        this.state.editor_brush_hardness = p;
                        cx.notify();
                    }
                }
            });
        })
        .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
            let _ = ent_hb_up.update(cx, |this, cx| {
                this.state.hardness_slider_dragging = false;
                cx.notify();
            });
        });

    let ent_view_toggle = entity.clone();
    let ent_brush_mode = entity.clone();
    let ent_brush_dec = entity.clone();
    let ent_brush_inc = entity.clone();
    let ent_hard_dec = entity.clone();
    let ent_hard_inc = entity.clone();
    let ent_issue = entity.clone();
    let ent_mask = entity.clone();
    let ent_compare = entity.clone();
    let ent_zoom_out = entity.clone();
    let ent_zoom_in = entity.clone();
    let ent_reset_view = entity.clone();
    let ent_save = entity.clone();

    let is_paint_white = state.editor_brush_mode == BrushStrokeMode::RevealTop;

    let top_bar = div()
        .px(px(12.0))
        .py(px(8.0))
        .bg(rgb(pal.bg_chrome))
        .border_b_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(pal.text_main))
                                .child(format!(
                                    "{} ({}×{}) · {}/{}",
                                    preview.title,
                                    preview.width,
                                    preview.height,
                                    if queue_total > 0 {
                                        cur_pos_in_queue + 1
                                    } else {
                                        0
                                    },
                                    queue_total
                                )),
                        )
                        .when(is_dirty, |el| {
                            el.child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(pal.heat_mid_bg))
                                    .text_xs()
                                    .text_color(rgb(pal.heat_mid_text))
                                    .child("未保存"),
                            )
                        })
                        .when_some(preview.warning.as_ref(), |el, w| {
                            el.child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(pal.bg_panel))
                                    .text_xs()
                                    .text_color(rgb(pal.text_muted))
                                    .child(w.clone()),
                            )
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(ctrl_btn(
                            pal,
                            if dual_mode { "双图" } else { "单图" },
                            move |_win, cx| {
                                let _ = ent_view_toggle.update(cx, |this, cx| {
                                    this.state.editor_view_mode =
                                        if this.state.editor_view_mode == EditorViewMode::SideBySide
                                        {
                                            EditorViewMode::Single
                                        } else {
                                            EditorViewMode::SideBySide
                                        };
                                    cx.notify();
                                });
                            },
                        ))
                        .child(accent_btn(pal, "保存", move |_win, cx| {
                            let _ = ent_save.update(cx, |this, cx| {
                                if let Err(e) = this.state.save_current_editor_page() {
                                    this.state.error_message = Some(e);
                                }
                                cx.notify();
                            });
                        })),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .px(px(8.0))
                                .py(px(4.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_card))
                                .border_1()
                                .border_color(rgb(pal.border))
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(5.0))
                                .child(
                                    div()
                                        .w(px(10.0))
                                        .h(px(10.0))
                                        .rounded_full()
                                        .bg(rgb(if is_paint_white { 0xffffff } else { 0x18181b }))
                                        .border_1()
                                        .border_color(rgb(0x888888)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(pal.text_main))
                                        .child(if is_paint_white { "涂白" } else { "涂黑" }),
                                )
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    let _ = ent_brush_mode.update(cx, |this, cx| {
                                        this.state.editor_brush_mode =
                                            this.state.editor_brush_mode.opposite();
                                        cx.notify();
                                    });
                                }),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("大小"),
                        )
                        .child(ctrl_btn(pal, "-", move |_win, cx| {
                            let _ = ent_brush_dec.update(cx, |this, cx| {
                                this.state.editor_adjust_brush(-2);
                                cx.notify();
                            });
                        }))
                        .child(continuous_brush_slider)
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            let _ = ent_brush_inc.update(cx, |this, cx| {
                                this.state.editor_adjust_brush(2);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .w(px(34.0))
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_main))
                                .child(format!("{}px", state.editor_brush_radius)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("硬度"),
                        )
                        .child(ctrl_btn(pal, "-", move |_win, cx| {
                            let _ = ent_hard_dec.update(cx, |this, cx| {
                                this.state.editor_adjust_hardness(-10);
                                cx.notify();
                            });
                        }))
                        .child(continuous_hardness_slider)
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            let _ = ent_hard_inc.update(cx, |this, cx| {
                                this.state.editor_adjust_hardness(10);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .w(px(34.0))
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_main))
                                .child(format!("{}%", state.editor_brush_hardness)),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(toggle_btn_dyn(
                            pal,
                            if issue_pixels > 0 {
                                format!("异常 (R) · {issue_pixels}px")
                            } else {
                                "异常 (R)".to_string()
                            },
                            state.show_issue_overlay,
                            move |_win, cx| {
                                let _ = ent_issue.update(cx, |this, cx| {
                                    this.state.show_issue_overlay = !this.state.show_issue_overlay;
                                    cx.notify();
                                });
                            },
                        ))
                        .child(toggle_btn(
                            pal,
                            "蒙版 (\\)",
                            state.show_mask_overlay,
                            move |win, cx| {
                                let _ = ent_mask.update(cx, |this, cx| {
                                    for old in this.state.editor_toggle_mask_overlay() {
                                        let _ = win.drop_image(old);
                                    }
                                    cx.notify();
                                });
                            },
                        ))
                        .child(toggle_btn(
                            pal,
                            "原图 (V)",
                            state.compare_raw_only,
                            move |_win, cx| {
                                let _ = ent_compare.update(cx, |this, cx| {
                                    this.state.compare_raw_only = !this.state.compare_raw_only;
                                    cx.notify();
                                });
                            },
                        ))
                        .child(ctrl_btn(pal, "-", move |_win, cx| {
                            let _ = ent_zoom_out.update(cx, |this, cx| {
                                this.state.editor_zoom_by(1.0 / 1.18);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_main))
                                .child(format!("{}%", state.zoom_percent)),
                        )
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            let _ = ent_zoom_in.update(cx, |this, cx| {
                                this.state.editor_zoom_by(1.18);
                                cx.notify();
                            });
                        }))
                        .child(ctrl_btn(pal, "重置", move |_win, cx| {
                            let _ = ent_reset_view.update(cx, |this, cx| {
                                this.state.editor_reset_view();
                                cx.notify();
                            });
                        })),
                ),
        );

    // Wheel zoom helper (shared by both panes for instant synced zoom!)
    let ent_wheel_l = entity.clone();
    let ent_wheel_r = entity.clone();
    let ent_pan_l_down = entity.clone();
    let ent_pan_l_mid = entity.clone();
    let ent_pan_l_move = entity.clone();
    let ent_pan_l_up = entity.clone();
    let ent_pan_l_up_mid = entity.clone();

    let center_stage = if dual_mode {
        div()
            .flex_1()
            .h_full()
            .bg(rgb(pal.bg_input))
            .p(px(10.0))
            .flex()
            .flex_row()
            .gap(px(10.0))
            .overflow_hidden()
            .child(
                // Left 50% viewport: HD Raw (wheel zooms both, left/middle drag pans both!)
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .overflow_hidden()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(pal.text_muted))
                            .child("原图"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .w_full()
                            .rounded(px(8.0))
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(rgb(pal.border))
                            .overflow_hidden()
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_grab()
                            .on_scroll_wheel(move |ev: &ScrollWheelEvent, _win, cx| {
                                let dy = match ev.delta {
                                    ScrollDelta::Lines(p) => p.y,
                                    ScrollDelta::Pixels(p) => f32::from(p.y) / 30.0,
                                };
                                if dy.abs() > 1e-4 {
                                    let factor = if dy > 0.0 { 1.15 } else { 1.0 / 1.15 };
                                    let _ = ent_wheel_l.update(cx, |this, cx| {
                                        this.state.editor_zoom_by(factor);
                                        cx.notify();
                                    });
                                }
                            })
                            .on_mouse_down(MouseButton::Left, move |ev, _win, cx| {
                                let _ = ent_pan_l_down.update(cx, |this, cx| {
                                    this.state.editor_panning = true;
                                    this.state.editor_pan_last = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                    ));
                                    cx.notify();
                                });
                            })
                            .on_mouse_down(MouseButton::Middle, move |ev, _win, cx| {
                                let _ = ent_pan_l_mid.update(cx, |this, cx| {
                                    this.state.editor_panning = true;
                                    this.state.editor_pan_last = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                    ));
                                    cx.notify();
                                });
                            })
                            .on_mouse_move(move |ev, _win, cx| {
                                let _ = ent_pan_l_move.update(cx, |this, cx| {
                                    if this.state.editor_panning {
                                        let cur = (
                                            f32::from(ev.position.x),
                                            f32::from(ev.position.y),
                                        );
                                        if let Some((lx, ly)) = this.state.editor_pan_last {
                                            this.state.editor_pan.0 += cur.0 - lx;
                                            this.state.editor_pan.1 += cur.1 - ly;
                                        }
                                        this.state.editor_pan_last = Some(cur);
                                        cx.notify();
                                    }
                                });
                            })
                            .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent_pan_l_up.update(cx, |this, cx| {
                                    this.state.editor_panning = false;
                                    this.state.editor_pan_last = None;
                                    cx.notify();
                                });
                            })
                            .on_mouse_up(MouseButton::Middle, move |_ev, _win, cx| {
                                let _ = ent_pan_l_up_mid.update(cx, |this, cx| {
                                    this.state.editor_panning = false;
                                    this.state.editor_pan_last = None;
                                    cx.notify();
                                });
                            })
                            .child(
                                div()
                                    .relative()
                                    .left(px(pan_x))
                                    .top(px(pan_y))
                                    .w(px(stage_w))
                                    .h(px(stage_h))
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .border_1()
                                    .border_color(rgb(pal.border))
                                    .child(if let Some(ri) = raw_ri.clone() {
                                        img(ri).w_full().h_full().into_any_element()
                                    } else {
                                        div().into_any_element()
                                    }),
                            ),
                    ),
            )
            .child(
                // Right 50% viewport: Editable Output (wheel zooms both, left=white, right=black, middle=pan!)
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .overflow_hidden()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(pal.accent_text_fg))
                            .child("成品"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .w_full()
                            .rounded(px(8.0))
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(rgb(pal.border))
                            .overflow_hidden()
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_scroll_wheel(move |ev: &ScrollWheelEvent, _win, cx| {
                                let dy = match ev.delta {
                                    ScrollDelta::Lines(p) => p.y,
                                    ScrollDelta::Pixels(p) => f32::from(p.y) / 30.0,
                                };
                                if dy.abs() > 1e-4 {
                                    let factor = if dy > 0.0 { 1.15 } else { 1.0 / 1.15 };
                                    let _ = ent_wheel_r.update(cx, |this, cx| {
                                        this.state.editor_zoom_by(factor);
                                        cx.notify();
                                    });
                                }
                            })
                            .child(build_editable_stage()),
                    ),
            )
            .into_any_element()
    } else {
        div()
            .flex_1()
            .h_full()
            .bg(rgb(pal.bg_input))
            .p(px(10.0))
            .overflow_hidden()
            .flex()
            .items_center()
            .justify_center()
            .on_scroll_wheel(move |ev: &ScrollWheelEvent, _win, cx| {
                let dy = match ev.delta {
                    ScrollDelta::Lines(p) => p.y,
                    ScrollDelta::Pixels(p) => f32::from(p.y) / 30.0,
                };
                if dy.abs() > 1e-4 {
                    let factor = if dy > 0.0 { 1.15 } else { 1.0 / 1.15 };
                    let _ = ent_wheel_r.update(cx, |this, cx| {
                        this.state.editor_zoom_by(factor);
                        cx.notify();
                    });
                }
            })
            .child(build_editable_stage())
            .into_any_element()
    };

    div()
        .flex_1()
        .h_full()
        .rounded(px(12.0))
        .border_1()
        .border_color(rgb(pal.border))
        .bg(rgb(pal.bg_app))
        .overflow_hidden()
        .flex()
        .flex_col()
        .track_focus(&editor_focus)
        .on_key_down(move |ev, win, cx| {
            let _ = ent_key.update(cx, |this, cx| {
                handle_editor_key_down(this, ev, win, cx);
            });
        })
        .child(top_bar)
        .child(
            div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .overflow_hidden()
                .child(center_stage)
                .child(right_queue),
        )
        .into_any_element()
}

fn ctrl_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(rgb(pal.bg_card))
        .border_1()
        .border_color(rgb(pal.border))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}

fn accent_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(rgb(pal.accent))
        .text_xs()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(rgb(pal.accent_text))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}

fn toggle_btn(
    pal: &ThemePalette,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    toggle_btn_dyn(pal, label.to_string(), active, on_click)
}

fn toggle_btn_dyn(
    pal: &ThemePalette,
    label: String,
    active: bool,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(rgb(if active { pal.accent } else { pal.bg_card }))
        .border_1()
        .border_color(rgb(if active { pal.accent } else { pal.border }))
        .text_xs()
        .text_color(rgb(if active {
            pal.accent_text
        } else {
            pal.text_main
        }))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}
