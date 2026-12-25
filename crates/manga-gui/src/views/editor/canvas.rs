use crate::app::MangaRemakeApp;
use crate::editor::BrushStrokeMode;
use crate::state::{AppState, PreviewData};
use crate::ui::theme::ThemePalette;
use gpui::{
    canvas, div, img, point, prelude::*, px, rgb, size, AnyElement, BorderStyle, Bounds, Corners,
    CursorStyle, Edges, Entity, MouseButton, MouseDownEvent, MouseMoveEvent, PaintQuad, Pixels,
    ScrollDelta, ScrollWheelEvent,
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

pub(super) fn render_editor_canvas(
    state: &AppState,
    preview: &PreviewData,
    pal: &ThemePalette,
    dual_mode: bool,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editor = preview.editor.as_ref();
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
    let left_show_top = state.editor_left_show_top;
    let left_ri = if left_show_top {
        editor
            .and_then(|e| e.top_image.clone())
            .or_else(|| raw_ri.clone())
    } else {
        raw_ri.clone()
    };
    let issue_ri = if state.show_issue_overlay && !state.compare_raw_only {
        editor.and_then(|e| e.issue_image.clone())
    } else {
        None
    };

    let img_w = preview.width;
    let img_h = preview.height;
    let brush_r_screen = ((state.editor_brush_radius as f32) * scale).max(3.0);
    let hover_window_pos = state.editor_hover_window_pos;
    let is_panning = state.editor_panning;
    let active_brush = editor.and_then(|e| e.active_brush);

    // Build seamless full-image GPU editable canvas (zero tile seams or tearing during strokes).
    let build_editable_stage = || {
        let bounds_for_prepaint = canvas_bounds.clone();
        let bounds_down_l = canvas_bounds.clone();
        let bounds_down_r = canvas_bounds.clone();
        let bounds_move = canvas_bounds.clone();
        let ent_l = entity.clone();
        let ent_r = entity.clone();
        let ent_m = entity.clone();
        let ent_ul = entity.clone();
        let ent_ul_out = entity.clone();
        let ent_ur = entity.clone();
        let ent_ur_out = entity.clone();

        let mut stage = div()
            .relative()
            .left(px(pan_x))
            .top(px(pan_y))
            .w(px(stage_w))
            .h(px(stage_h))
            .flex_shrink_0()
            .overflow_hidden()
            .bg(rgb(pal.bg_panel))
            .cursor(if is_panning {
                CursorStyle::ClosedHand
            } else {
                CursorStyle::None
            });

        if state.compare_raw_only {
            if let Some(ri) = raw_ri.clone() {
                stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
            }
        } else if let Some(ed) = editor {
            if let Some(full_ri) = ed.out_image.clone().or_else(|| preview.out_image.clone()) {
                stage = stage.child(div().absolute().inset_0().child(img(full_ri).w_full().h_full()));
            }
            if state.show_mask_overlay {
                if let Some(full_mask) = ed.mask_image.clone() {
                    stage = stage
                        .child(div().absolute().inset_0().child(img(full_mask).w_full().h_full()));
                }
            }
        } else if let Some(ri) = preview.out_image.clone() {
            stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
        }

        if let Some(ri) = issue_ri.clone() {
            stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
        }

        // Hairline border overlay so stage content box stays exact (stage_w x stage_h) for cursor mapping
        stage = stage.child(
            div()
                .absolute()
                .inset_0()
                .border_1()
                .border_color(rgb(pal.border)),
        );

        let inner_color = match active_brush {
            Some(BrushStrokeMode::RevealTop) => 0x4ade80,   // bright green while painting overlay
            Some(BrushStrokeMode::RestoreBase) => 0xf87171, // bright red while restoring raw
            None => 0xffffff,
        };

        stage
            .child(
                // Prepaint records fresh stage bounds; paint draws the Photoshop-style circular
                // brush cursor at the exact physical window mouse position (completely independent
                // of image zoom/pan so the cursor never sticks to the image when zooming).
                canvas(
                    move |bounds, _win, _cx| {
                        bounds_for_prepaint.set(bounds);
                    },
                    move |bounds, _state, win, _cx| {
                        if is_panning {
                            return;
                        }
                        let Some((wx, wy)) = hover_window_pos else {
                            return;
                        };
                        let pt = point(px(wx), px(wy));
                        if !bounds.contains(&pt) {
                            return;
                        }
                        let r = brush_r_screen;
                        win.paint_quad(PaintQuad {
                            bounds: Bounds {
                                origin: point(px(wx - r), px(wy - r)),
                                size: size(px(r * 2.0), px(r * 2.0)),
                            },
                            corner_radii: Corners::all(px(r)),
                            background: gpui::transparent_black().into(),
                            border_widths: Edges::all(px(1.0)),
                            border_color: rgb(0x000000).into(),
                            border_style: BorderStyle::Solid,
                        });
                        let ir = (r - 1.0).max(1.0);
                        win.paint_quad(PaintQuad {
                            bounds: Bounds {
                                origin: point(px(wx - ir), px(wy - ir)),
                                size: size(px(ir * 2.0), px(ir * 2.0)),
                            },
                            corner_radii: Corners::all(px(ir)),
                            background: gpui::transparent_black().into(),
                            border_widths: Edges::all(px(1.0)),
                            border_color: rgb(inner_color).into(),
                            border_style: BorderStyle::Solid,
                        });
                    },
                )
                .absolute()
                .inset_0(),
            )
            .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_down_l.get(), img_w, img_h)
                {
                    let _ = ent_l.update(cx, |this, cx| {
                        this.state.editor_hover_window_pos =
                            Some((f32::from(ev.position.x), f32::from(ev.position.y)));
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
                        this.state.editor_hover_window_pos =
                            Some((f32::from(ev.position.x), f32::from(ev.position.y)));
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
            .on_mouse_move(move |ev: &MouseMoveEvent, win, cx| {
                let b = bounds_move.get();
                let pos = map_window_to_image(ev.position, b, img_w, img_h);
                let _ = ent_m.update(cx, |this, cx| {
                    if this.state.editor_panning {
                        if ev.pressed_button != Some(MouseButton::Middle) {
                            this.state.editor_panning = false;
                            this.state.editor_pan_last = None;
                            cx.notify();
                        }
                        return;
                    }
                    let next_win_pos = pos
                        .map(|_| (f32::from(ev.position.x), f32::from(ev.position.y)));
                    if next_win_pos.is_none() && this.state.editor_hover_window_pos.is_none() {
                        return;
                    }
                    this.state.editor_hover_window_pos = next_win_pos;
                    let brush_pressed =
                        matches!(ev.pressed_button, Some(MouseButton::Left | MouseButton::Right));
                    if !brush_pressed {
                        for old in this.state.editor_end_stroke() {
                            let _ = win.drop_image(old);
                        }
                    } else if let Some((ix, iy)) = pos {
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
            .on_mouse_up_out(MouseButton::Left, move |_ev, win, cx| {
                let _ = ent_ul_out.update(cx, |this, cx| {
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
            .on_mouse_up_out(MouseButton::Right, move |_ev, win, cx| {
                let _ = ent_ur_out.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
    };

    // Wheel zoom & viewport middle-button pan helpers (shared across dual/single panes)
    let ent_wheel_l = entity.clone();
    let ent_wheel_r = entity.clone();
    let ent_pan_l_down = entity.clone();
    let ent_pan_l_mid = entity.clone();
    let ent_pan_l_move = entity.clone();
    let ent_pan_l_up = entity.clone();
    let ent_pan_l_up_out = entity.clone();
    let ent_pan_l_up_mid = entity.clone();
    let ent_pan_l_up_mid_out = entity.clone();
    let ent_pan_r_mid_down = entity.clone();
    let ent_pan_r_move = entity.clone();
    let ent_pan_r_mid_up = entity.clone();
    let ent_pan_r_mid_up_out = entity.clone();

    let ent_toggle_left = entity.clone();

    if dual_mode {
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
                // Left 50% viewport: Base (底图) or Translated Top (顶图), toggleable via ↻ icon
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .overflow_hidden()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(pal.text_muted))
                                    .child(if left_show_top { "顶图" } else { "底图" }),
                            )
                            .child(
                                div()
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(pal.text_muted))
                                    .hover(|s| {
                                        s.bg(rgb(pal.bg_hover))
                                            .text_color(rgb(pal.text_main))
                                    })
                                    .child("↻")
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent_toggle_left.update(cx, |this, cx| {
                                            this.state.editor_toggle_left_layer();
                                            cx.notify();
                                        });
                                    }),
                            ),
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
                                        if !matches!(
                                            ev.pressed_button,
                                            Some(MouseButton::Left | MouseButton::Middle)
                                        ) {
                                            this.state.editor_panning = false;
                                            this.state.editor_pan_last = None;
                                            cx.notify();
                                            return;
                                        }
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
                            .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent_pan_l_up_out.update(cx, |this, cx| {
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
                            .on_mouse_up_out(MouseButton::Middle, move |_ev, _win, cx| {
                                let _ = ent_pan_l_up_mid_out.update(cx, |this, cx| {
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
                                    .child(if let Some(ri) = left_ri.clone() {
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
                                        this.state.editor_hover_window_pos = Some((
                                            f32::from(ev.position.x),
                                            f32::from(ev.position.y),
                                        ));
                                        this.state.editor_zoom_by(factor);
                                        cx.notify();
                                    });
                                }
                            })
                            .on_mouse_down(MouseButton::Middle, move |ev, _win, cx| {
                                let _ = ent_pan_r_mid_down.update(cx, |this, cx| {
                                    this.state.editor_panning = true;
                                    this.state.editor_pan_last = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                    ));
                                    cx.notify();
                                });
                            })
                            .on_mouse_move(move |ev, _win, cx| {
                                let _ = ent_pan_r_move.update(cx, |this, cx| {
                                    if this.state.editor_panning {
                                        if ev.pressed_button != Some(MouseButton::Middle) {
                                            this.state.editor_panning = false;
                                            this.state.editor_pan_last = None;
                                            cx.notify();
                                            return;
                                        }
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
                            .on_mouse_up(MouseButton::Middle, move |_ev, _win, cx| {
                                let _ = ent_pan_r_mid_up.update(cx, |this, cx| {
                                    this.state.editor_panning = false;
                                    this.state.editor_pan_last = None;
                                    cx.notify();
                                });
                            })
                            .on_mouse_up_out(MouseButton::Middle, move |_ev, _win, cx| {
                                let _ = ent_pan_r_mid_up_out.update(cx, |this, cx| {
                                    this.state.editor_panning = false;
                                    this.state.editor_pan_last = None;
                                    cx.notify();
                                });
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
                        this.state.editor_hover_window_pos = Some((
                            f32::from(ev.position.x),
                            f32::from(ev.position.y),
                        ));
                        this.state.editor_zoom_by(factor);
                        cx.notify();
                    });
                }
            })
            .on_mouse_down(MouseButton::Middle, move |ev, _win, cx| {
                let _ = ent_pan_r_mid_down.update(cx, |this, cx| {
                    this.state.editor_panning = true;
                    this.state.editor_pan_last =
                        Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                    cx.notify();
                });
            })
            .on_mouse_move(move |ev, _win, cx| {
                let _ = ent_pan_r_move.update(cx, |this, cx| {
                    if this.state.editor_panning {
                        if ev.pressed_button != Some(MouseButton::Middle) {
                            this.state.editor_panning = false;
                            this.state.editor_pan_last = None;
                            cx.notify();
                            return;
                        }
                        let cur = (f32::from(ev.position.x), f32::from(ev.position.y));
                        if let Some((lx, ly)) = this.state.editor_pan_last {
                            this.state.editor_pan.0 += cur.0 - lx;
                            this.state.editor_pan.1 += cur.1 - ly;
                        }
                        this.state.editor_pan_last = Some(cur);
                        cx.notify();
                    }
                });
            })
            .on_mouse_up(MouseButton::Middle, move |_ev, _win, cx| {
                let _ = ent_pan_r_mid_up.update(cx, |this, cx| {
                    this.state.editor_panning = false;
                    this.state.editor_pan_last = None;
                    cx.notify();
                });
            })
            .on_mouse_up_out(MouseButton::Middle, move |_ev, _win, cx| {
                let _ = ent_pan_r_mid_up_out.update(cx, |this, cx| {
                    this.state.editor_panning = false;
                    this.state.editor_pan_last = None;
                    cx.notify();
                });
            })
            .child(build_editable_stage())
            .into_any_element()
    }
}
