use crate::app::MangaRemakeApp;
use crate::editor::{BrushStrokeMode, EditorStageLayer, MAX_EDITOR_ZOOM, MIN_EDITOR_ZOOM};
use crate::state::{AppState, PreviewData};
use crate::ui::theme::ThemePalette;
use gpui::{
    canvas, div, img, point, prelude::*, px, rgb, size, AnyElement, BorderStyle, Bounds, Corners,
    CursorStyle, Edges, Entity, MouseButton, MouseDownEvent, MouseMoveEvent, PaintQuad, Pixels,
    RenderImage, ScrollDelta, ScrollWheelEvent,
};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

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

fn viewport_bounds_tracker(bounds_cell: Rc<Cell<Bounds<Pixels>>>) -> impl IntoElement {
    canvas(
        move |b, _win, _cx| bounds_cell.set(b),
        |_b, _s, _win, _cx| {},
    )
    .absolute()
    .inset_0()
}

fn append_faded_overlay<E: ParentElement>(
    mut stage: E,
    base_ri: Option<Arc<RenderImage>>,
    top_ri: Option<Arc<RenderImage>>,
    top_alpha: f32,
) -> E {
    if top_alpha < 0.999 {
        if let Some(ri) = base_ri {
            stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
        }
        if top_alpha > 0.001 {
            if let Some(ri) = top_ri {
                stage = stage.child(
                    div()
                        .absolute()
                        .inset_0()
                        .opacity(top_alpha)
                        .child(img(ri).w_full().h_full()),
                );
            }
        }
        return stage;
    }
    if let Some(ri) = top_ri {
        stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
    }
    stage
}

fn scroll_wheel_zoom_factor(delta: ScrollDelta) -> Option<f32> {
    let steps = match delta {
        ScrollDelta::Lines(p) => p.y / 3.0,
        ScrollDelta::Pixels(p) => f32::from(p.y) / 40.0,
    };
    if steps.abs() <= 1e-4 {
        return None;
    }
    Some(1.14_f32.powf(steps.clamp(-3.0, 3.0)))
}

fn attach_pan_zoom_handlers(
    mut el: gpui::Div,
    entity: Entity<MangaRemakeApp>,
    viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    allow_left_pan: bool,
    track_hover: bool,
) -> gpui::Div {
    let ent_wheel = entity.clone();
    let ent_mid_down = entity.clone();
    let ent_move = entity.clone();
    let ent_mid_up = entity.clone();
    let ent_mid_up_out = entity.clone();

    let stop_pan = |this: &mut MangaRemakeApp, cx: &mut gpui::Context<MangaRemakeApp>| {
        this.state.editor_panning = false;
        this.state.editor_pan_last = None;
        cx.notify();
    };

    el = el
        .on_scroll_wheel(move |ev: &ScrollWheelEvent, _win, cx| {
            let Some(factor) = scroll_wheel_zoom_factor(ev.delta) else {
                return;
            };
            let vb = viewport_bounds.get();
            let vw = f32::from(vb.size.width);
            let vh = f32::from(vb.size.height);
            let rel = if vw > 1.0 && vh > 1.0 {
                let ox = f32::from(vb.origin.x);
                let oy = f32::from(vb.origin.y);
                let mx = f32::from(ev.position.x);
                let my = f32::from(ev.position.y);
                Some((mx - (ox + vw * 0.5), my - (oy + vh * 0.5)))
            } else {
                None
            };
            ent_wheel.update(cx, |this, cx| {
                if track_hover {
                    this.state.editor_hover_window_pos =
                        Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                }
                this.state.editor_zoom_by_at(factor, rel);
                cx.notify();
            });
        })
        .on_mouse_down(MouseButton::Middle, move |ev, _win, cx| {
            ent_mid_down.update(cx, |this, cx| {
                this.state.editor_panning = true;
                this.state.editor_pan_last =
                    Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                cx.notify();
            });
        })
        .on_mouse_move(move |ev, _win, cx| {
            ent_move.update(cx, |this, cx| {
                if this.state.editor_panning {
                    let allow_left = allow_left_pan
                        || this.state.editor_view_mode == crate::editor::EditorViewMode::SideBySide;
                    let still_pressed = if allow_left {
                        matches!(
                            ev.pressed_button,
                            Some(MouseButton::Left | MouseButton::Middle)
                        )
                    } else {
                        ev.pressed_button == Some(MouseButton::Middle)
                    };
                    if !still_pressed {
                        stop_pan(this, cx);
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
            ent_mid_up.update(cx, stop_pan);
        })
        .on_mouse_up_out(MouseButton::Middle, move |_ev, _win, cx| {
            ent_mid_up_out.update(cx, stop_pan);
        });

    if allow_left_pan {
        let ent_left_down = entity.clone();
        let ent_left_up = entity.clone();
        let ent_left_up_out = entity;
        el = el
            .on_mouse_down(MouseButton::Left, move |ev, _win, cx| {
                ent_left_down.update(cx, |this, cx| {
                    this.state.editor_panning = true;
                    this.state.editor_pan_last =
                        Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
                ent_left_up.update(cx, stop_pan);
            })
            .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
                ent_left_up_out.update(cx, stop_pan);
            });
    }

    el
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_editor_canvas(
    state: &AppState,
    preview: &PreviewData,
    pal: &ThemePalette,
    dual_mode: bool,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    left_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    right_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editor = preview.editor.as_ref();
    let (base_w, base_h) = editor_base_fit_size(preview.width, preview.height, dual_mode);
    let zoom = state.editor_zoom.clamp(MIN_EDITOR_ZOOM, MAX_EDITOR_ZOOM);
    let stage_w = (base_w * zoom).max(1.0);
    let stage_h = (base_h * zoom).max(1.0);
    let scale = if preview.width > 0 {
        stage_w / (preview.width as f32)
    } else {
        1.0
    };
    let (pan_x, pan_y) = state.editor_pan;
    let opacity_active = state.editor_stage_layer.is_output();
    let top_alpha = state.editor_effective_top_opacity();

    let raw_ri = preview.raw_image.clone();
    let left_show_top = state.editor_left_show_top;
    let left_ri = if left_show_top {
        editor
            .and_then(|e| e.top_image.clone())
            .or_else(|| raw_ri.clone())
    } else {
        raw_ri.clone()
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
        let ent_hover = entity.clone();
        let ent_ul = entity.clone();
        let ent_ul_out = entity.clone();
        let ent_ur = entity.clone();
        let ent_ur_out = entity.clone();

        let mut stage = div()
            .id("editor-editable-stage")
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

        match state.editor_stage_layer {
            EditorStageLayer::Base => {
                if let Some(ri) = raw_ri.clone() {
                    stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
                }
            }
            EditorStageLayer::Top => {
                let top_ri = editor
                    .and_then(|e| e.top_image.clone())
                    .or_else(|| raw_ri.clone());
                if let Some(ri) = top_ri {
                    stage = stage.child(div().absolute().inset_0().child(img(ri).w_full().h_full()));
                }
            }
            EditorStageLayer::Output => {
                let out_ri = editor
                    .and_then(|ed| ed.out_image.clone())
                    .or_else(|| preview.out_image.clone());
                stage = append_faded_overlay(stage, raw_ri.clone(), out_ri, top_alpha);
                if state.show_mask_overlay && top_alpha > 0.001 {
                    if let Some(full_mask) = editor.and_then(|ed| ed.mask_image.clone()) {
                        stage = stage.child(
                            div()
                                .absolute()
                                .inset_0()
                                .opacity(top_alpha)
                                .child(img(full_mask).w_full().h_full()),
                        );
                    }
                }
                let live_tiles: Vec<(u32, u32, u32, u32, Arc<RenderImage>)> = editor
                    .filter(|ed| img_w > 0 && img_h > 0 && ed.stroke_tile_cols > 0 && ed.has_stroke_tiles())
                    .map(|ed| {
                        let cols = ed.stroke_tile_cols as usize;
                        ed.stroke_tiles
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, slot)| {
                                let tile_ri = slot.as_ref()?;
                                let tx = (idx % cols) as u32;
                                let ty = (idx / cols) as u32;
                                let (x0, y0, tw, th) = ed.stroke_tile_rect(tx, ty);
                                (tw > 0 && th > 0).then(|| (x0, y0, tw, th, tile_ri.clone()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !live_tiles.is_empty() {
                    stage = stage.child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, win, _| {
                                let sf = win.scale_factor();
                                let full_x0 = (f32::from(bounds.origin.x) * sf).floor();
                                let full_y0 = (f32::from(bounds.origin.y) * sf).floor();
                                let full_w = (f32::from(bounds.size.width) * sf).ceil().max(1.0);
                                let full_h = (f32::from(bounds.size.height) * sf).ceil().max(1.0);
                                for (x0, y0, tw, th, tile_ri) in &live_tiles {
                                    let dx0 = (full_x0 + (*x0 as f32 / img_w as f32) * full_w).round();
                                    let dy0 = (full_y0 + (*y0 as f32 / img_h as f32) * full_h).round();
                                    let dx1 = (full_x0 + ((*x0 + *tw) as f32 / img_w as f32) * full_w).round();
                                    let dy1 = (full_y0 + ((*y0 + *th) as f32 / img_h as f32) * full_h).round();
                                    let tile_bounds = Bounds {
                                        origin: point(px((dx0 + 0.001) / sf), px((dy0 + 0.001) / sf)),
                                        size: size(
                                            px(((dx1 - dx0).max(1.0) - 0.001).max(0.5) / sf),
                                            px(((dy1 - dy0).max(1.0) - 0.001).max(0.5) / sf),
                                        ),
                                    };
                                    let _ = win.paint_image(
                                        tile_bounds,
                                        Corners::default(),
                                        tile_ri.clone(),
                                        0,
                                        false,
                                    );
                                }
                            },
                        )
                        .absolute()
                        .inset_0(),
                    );
                }
                if state.show_issue_overlay && top_alpha > 0.001 {
                    if let Some(issue_ri) = editor.and_then(|ed| ed.issue_image.clone()) {
                        stage = stage.child(
                            div()
                                .absolute()
                                .inset_0()
                                .opacity(top_alpha)
                                .child(img(issue_ri).w_full().h_full()),
                        );
                    }
                }
            }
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
                    ent_l.update(cx, |this, cx| {
                        this.state.editor_hover_window_pos =
                            Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                        if this.state.editor_stage_layer.is_output() {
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
                    ent_r.update(cx, |this, cx| {
                        this.state.editor_hover_window_pos =
                            Some((f32::from(ev.position.x), f32::from(ev.position.y)));
                        if this.state.editor_stage_layer.is_output() {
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
            .on_hover(move |hovered, _win, cx| {
                if !*hovered {
                    ent_hover.update(cx, |this, cx| {
                        if this.state.editor_hover_window_pos.take().is_some() {
                            cx.notify();
                        }
                    });
                }
            })
            .on_mouse_move(move |ev: &MouseMoveEvent, win, cx| {
                let b = bounds_move.get();
                let pos = map_window_to_image(ev.position, b, img_w, img_h);
                ent_m.update(cx, |this, cx| {
                    if this.state.editor_panning {
                        let dual_left_pan = this.state.editor_view_mode
                            == crate::editor::EditorViewMode::SideBySide
                            && ev.pressed_button == Some(MouseButton::Left);
                        if ev.pressed_button != Some(MouseButton::Middle) && !dual_left_pan {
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
                    if !brush_pressed || !this.state.editor_stage_layer.is_output() {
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
                ent_ul.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
            .on_mouse_up_out(MouseButton::Left, move |_ev, win, cx| {
                ent_ul_out.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
            .on_mouse_up(MouseButton::Right, move |_ev, win, cx| {
                ent_ur.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
            .on_mouse_up_out(MouseButton::Right, move |_ev, win, cx| {
                ent_ur_out.update(cx, |this, cx| {
                    for old in this.state.editor_end_stroke() {
                        let _ = win.drop_image(old);
                    }
                    cx.notify();
                });
            })
    };

    let ent_toggle_left = entity.clone();

    if dual_mode {
        let left_stage_base = div()
            .relative()
            .left(px(pan_x))
            .top(px(pan_y))
            .w(px(stage_w))
            .h(px(stage_h))
            .flex_shrink_0()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(pal.border));
        let left_stage = if left_show_top && opacity_active && top_alpha < 0.999 {
            append_faded_overlay(left_stage_base, raw_ri.clone(), left_ri.clone(), top_alpha)
        } else if let Some(ri) = left_ri.clone() {
            left_stage_base.child(img(ri).w_full().h_full())
        } else {
            left_stage_base
        };

        let left_viewport = attach_pan_zoom_handlers(
            div()
                .relative()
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
                .child(viewport_bounds_tracker(left_viewport_bounds.clone())),
            entity.clone(),
            left_viewport_bounds,
            true,
            false,
        )
        .child(left_stage);

        let right_viewport = attach_pan_zoom_handlers(
            div()
                .relative()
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
                .child(viewport_bounds_tracker(right_viewport_bounds.clone())),
            entity.clone(),
            right_viewport_bounds,
            false,
            true,
        )
        .child(build_editable_stage());

        let left_title = if left_show_top && opacity_active && state.editor_top_opacity < 100 {
            format!("顶图 {}%", state.editor_top_opacity)
        } else if left_show_top {
            "顶图".to_string()
        } else {
            "底图".to_string()
        };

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
                                    .child(left_title),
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
                                        ent_toggle_left.update(cx, |this, cx| {
                                            this.state.editor_toggle_left_layer();
                                            cx.notify();
                                        });
                                    }),
                            ),
                    )
                    .child(left_viewport),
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
                            .child(state.editor_stage_layer.label()),
                    )
                    .child(right_viewport),
            )
            .into_any_element()
    } else {
        attach_pan_zoom_handlers(
            div()
                .relative()
                .flex_1()
                .h_full()
                .bg(rgb(pal.bg_input))
                .p(px(10.0))
                .overflow_hidden()
                .flex()
                .items_center()
                .justify_center()
                .child(viewport_bounds_tracker(right_viewport_bounds.clone())),
            entity.clone(),
            right_viewport_bounds,
            false,
            true,
        )
        .child(build_editable_stage())
        .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scroll_wheel_zoom_factor_steps_gently_per_notch() {
        assert_eq!(scroll_wheel_zoom_factor(ScrollDelta::Lines(point(0.0, 0.0))), None);
        // Standard Windows wheel notch emits 3 lines -> gentle ~14% step instead of 52%.
        let up = scroll_wheel_zoom_factor(ScrollDelta::Lines(point(0.0, 3.0))).unwrap();
        let down = scroll_wheel_zoom_factor(ScrollDelta::Lines(point(0.0, -3.0))).unwrap();
        assert!((up - 1.14).abs() < 1e-4);
        assert!((down - (1.0 / 1.14)).abs() < 1e-4);
        // Pixel deltas (trackpad) scale smoothly and stay bounded.
        let px_up = scroll_wheel_zoom_factor(ScrollDelta::Pixels(point(px(0.0), px(40.0)))).unwrap();
        assert!((px_up - 1.14).abs() < 1e-4);
        let huge = scroll_wheel_zoom_factor(ScrollDelta::Lines(point(0.0, 99.0))).unwrap();
        assert!((huge - 1.14_f32.powf(3.0)).abs() < 1e-4);
    }
}
