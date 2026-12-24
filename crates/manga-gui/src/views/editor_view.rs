use crate::app::{handle_editor_key_down, MangaRemakeApp};
use crate::editor::{BrushStrokeMode, EditorViewMode, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS};
use crate::state::AppState;
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{
    canvas, div, img, prelude::*, px, rgb, AnyElement, Bounds, CursorStyle, Entity, FocusHandle,
    MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, ScrollDelta, ScrollWheelEvent,
    SharedString,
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

pub fn render_editor_view(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    editor_focus: FocusHandle,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    brush_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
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
        .w(px(236.0))
        .h_full()
        .flex_shrink_0()
        .bg(rgb(pal.bg_card))
        .border_l_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(10.0))
                .py(px(10.0))
                .border_b_1()
                .border_color(rgb(pal.border))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.text_main))
                        .child(format!("待编辑图片 ({queue_total})")),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_subtle))
                        .child("点选自动保存"),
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
                .child("暂无待编辑图片，请先在「重嵌」页完成匹配")
                .into_any_element()
        } else {
            gpui::uniform_list(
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
                                ("已修改", pal.heat_mid_bg, pal.heat_mid_text)
                            } else if is_current {
                                ("当前", pal.accent, pal.accent_text)
                            } else if is_saved {
                                ("已保存", pal.heat_high_bg, pal.heat_high_text)
                            } else {
                                ("待编辑", pal.bg_panel, pal.text_subtle)
                            };
                            let thumb = tc.request(&item.raw_page);
                            let ent_click = ent_q.clone();
                            Some(
                                div()
                                    .h(px(64.0))
                                    .px(px(8.0))
                                    .py(px(5.0))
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
                                    .gap(px(8.0))
                                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                        let _ = ent_click.update(cx, |this, cx| {
                                            this.state.editor_navigate_to(row_idx, true);
                                            cx.notify();
                                        });
                                    })
                                    .child(
                                        div()
                                            .w(px(38.0))
                                            .h(px(52.0))
                                            .flex_shrink_0()
                                            .rounded(px(4.0))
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
                                            .overflow_hidden()
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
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
                                                    .px(px(5.0))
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
            .flex_1()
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
            .gap(px(10.0))
            .bg(rgb(pal.bg_panel))
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(pal.text_main))
                    .child(if state.run_state.is_running {
                        format!("正在加载画板：{} ...", state.run_state.current_name)
                    } else if queue_total > 0 {
                        "请点击右侧待编辑图片开始修补".to_string()
                    } else {
                        "暂无可编辑图片".to_string()
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(pal.text_muted))
                    .child("先在「重嵌」页完成匹配或批量导出后，即可在此左右对照并用画笔修补（左键补汉化，右键恢复原图，滚轮缩放，中键/拖左图平移）"),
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
    let undo_count = editor.map(|e| e.undo_stack.len()).unwrap_or(0);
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

    // Build tiled GPU editable canvas (updates ONLY the touched 512x512 tile on brush drag!)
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
            // Render 512x512 GPU tile grid (only dirty tiles are re-uploaded on brush move!)
            for ty in 0..ed.tile_rows {
                for tx in 0..ed.tile_cols {
                    let tidx = (ty * ed.tile_cols + tx) as usize;
                    let (x0, y0, tw, th) = ed.tile_rect(tx, ty);
                    let lx = (x0 as f32) * scale;
                    let ty_px = (y0 as f32) * scale;
                    // +0.5px overlap avoids subpixel hairline seams between adjacent tiles
                    let rw = (tw as f32) * scale + 0.5;
                    let rh = (th as f32) * scale + 0.5;
                    if let Some(tile_ri) = ed.out_tiles[tidx].clone() {
                        stage = stage.child(
                            div()
                                .absolute()
                                .left(px(lx))
                                .top(px(ty_px))
                                .w(px(rw))
                                .h(px(rh))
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
            .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, _win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_down_l.get(), img_w, img_h)
                {
                    let _ = ent_l.update(cx, |this, cx| {
                        this.state.editor_hover_img_pos = Some((ix, iy));
                        if !this.state.compare_raw_only {
                            this.state
                                .editor_begin_stroke(BrushStrokeMode::RevealTop, ix, iy);
                            cx.notify();
                        }
                    });
                }
            })
            .on_mouse_down(MouseButton::Right, move |ev: &MouseDownEvent, _win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_down_r.get(), img_w, img_h)
                {
                    let _ = ent_r.update(cx, |this, cx| {
                        this.state.editor_hover_img_pos = Some((ix, iy));
                        if !this.state.compare_raw_only {
                            this.state
                                .editor_begin_stroke(BrushStrokeMode::RestoreBase, ix, iy);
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
            .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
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
                    this.state.editor_hover_img_pos = pos;
                    if let Some((ix, iy)) = pos {
                        this.state.editor_continue_stroke(ix, iy);
                    }
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
                let _ = ent_ul.update(cx, |this, cx| {
                    this.state.editor_end_stroke();
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Right, move |_ev, _win, cx| {
                let _ = ent_ur.update(cx, |this, cx| {
                    this.state.editor_end_stroke();
                    cx.notify();
                });
            })
    };

    // Continuous brush slider (4..=120 px, 1px smooth drag)
    let brush_ratio = ((state.editor_brush_radius.saturating_sub(MIN_BRUSH_RADIUS)) as f32
        / ((MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32))
        .clamp(0.0, 1.0);
    let slider_w = 150.0_f32;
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

    let ent_dual = entity.clone();
    let ent_single = entity.clone();
    let ent_brush_dec = entity.clone();
    let ent_brush_inc = entity.clone();
    let ent_undo = entity.clone();
    let ent_issue = entity.clone();
    let ent_mask = entity.clone();
    let ent_compare = entity.clone();
    let ent_zoom_out = entity.clone();
    let ent_zoom_in = entity.clone();
    let ent_reset_view = entity.clone();
    let ent_save = entity.clone();
    let ent_prev = entity.clone();
    let ent_next = entity.clone();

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
                                    "{} ({}x{}) · {}/{}",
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
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_subtle))
                                .child(format!("{} ms", preview.elapsed_ms)),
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
                                    .child("未保存修改"),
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
                        .child(toggle_btn(pal, "双图对照", dual_mode, move |_win, cx| {
                            let _ = ent_dual.update(cx, |this, cx| {
                                this.state.editor_view_mode = EditorViewMode::SideBySide;
                                cx.notify();
                            });
                        }))
                        .child(toggle_btn(pal, "单图放大", !dual_mode, move |_win, cx| {
                            let _ = ent_single.update(cx, |this, cx| {
                                this.state.editor_view_mode = EditorViewMode::Single;
                                cx.notify();
                            });
                        }))
                        .child(ctrl_btn(pal, "上一张", move |_win, cx| {
                            let _ = ent_prev.update(cx, |this, cx| {
                                this.state.editor_step_page(false);
                                cx.notify();
                            });
                        }))
                        .child(ctrl_btn(pal, "保存覆盖成图", move |_win, cx| {
                            let _ = ent_save.update(cx, |this, cx| {
                                if let Err(e) = this.state.save_current_editor_page() {
                                    this.state.error_message = Some(e);
                                }
                                cx.notify();
                            });
                        }))
                        .child(accent_btn(pal, "下一张 · 自动保存", move |_win, cx| {
                            let _ = ent_next.update(cx, |this, cx| {
                                this.state.editor_step_page(true);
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
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("笔刷 [ / ]:"),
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
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_main))
                                .child(format!("{}px", state.editor_brush_radius)),
                        )
                        .child(
                            div()
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(4.0))
                                .bg(rgb(pal.bg_panel))
                                .text_xs()
                                .text_color(rgb(pal.text_subtle))
                                .child("硬度 100%"),
                        )
                        .child(ctrl_btn(
                            pal,
                            if undo_count > 0 {
                                "撤销 (Ctrl+Z)"
                            } else {
                                "撤销"
                            },
                            move |_win, cx| {
                                let _ = ent_undo.update(cx, |this, cx| {
                                    this.state.editor_undo();
                                    cx.notify();
                                });
                            },
                        )),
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
                                format!("异常标记(R) · {issue_pixels}px")
                            } else {
                                "异常标记(R)".to_string()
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
                            "蒙版红膜(\\)",
                            state.show_mask_overlay,
                            move |_win, cx| {
                                let _ = ent_mask.update(cx, |this, cx| {
                                    this.state.editor_toggle_mask_overlay();
                                    cx.notify();
                                });
                            },
                        ))
                        .child(toggle_btn(
                            pal,
                            "对比原图(V)",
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
                        .child(ctrl_btn(pal, "重置(0)", move |_win, cx| {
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
                            .child("高清原图（滚轮同步缩放 · 拖动同步平移）"),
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
                            .child("成品图（左键补汉化 · 右键擦回原图 · 滚轮缩放 · 中键平移）"),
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
        .on_key_down(move |ev, _win, cx| {
            let _ = ent_key.update(cx, |this, cx| {
                handle_editor_key_down(this, ev, cx);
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
