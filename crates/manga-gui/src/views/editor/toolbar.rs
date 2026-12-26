use crate::app::MangaRemakeApp;
use crate::editor::{BrushStrokeMode, EditorViewMode, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS};
use crate::state::{AppState, PreviewData};
use crate::ui::controls::{accent_btn, ctrl_btn, toggle_btn};
use crate::ui::theme::ThemePalette;
use gpui::{
    canvas, div, prelude::*, px, rgb, AnyElement, Bounds, Entity, MouseButton, MouseDownEvent,
    MouseMoveEvent, Pixels,
};
use std::cell::Cell;
use std::rc::Rc;

fn map_slider_x_to_radius(pos_x: Pixels, bounds: Bounds<Pixels>) -> Option<u32> {
    let bw = f32::from(bounds.size.width);
    if bw <= 1.0 {
        return None;
    }
    let ratio = ((f32::from(pos_x) - f32::from(bounds.origin.x)) / bw).clamp(0.0, 1.0);
    let span = (MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32;
    Some(MIN_BRUSH_RADIUS + (ratio * span).round() as u32)
}

fn toolbar_step_btn(
    pal: &ThemePalette,
    label: &'static str,
    enabled: bool,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Div {
    let el = div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .bg(rgb(pal.bg_card))
        .border_1()
        .border_color(rgb(pal.border))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(label);
    if !enabled {
        return el;
    }
    el.cursor_pointer()
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}

#[allow(clippy::too_many_arguments)]
fn build_continuous_slider(
    pal: &ThemePalette,
    width: f32,
    ratio: f32,
    enabled: bool,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
    on_start: fn(&mut AppState, Pixels, Bounds<Pixels>) -> bool,
    on_move: fn(&mut AppState, Pixels, Bounds<Pixels>) -> bool,
    on_end: fn(&mut AppState),
) -> gpui::Div {
    let ratio = ratio.clamp(0.0, 1.0);
    let thumb_left = (ratio * (width - 12.0)).clamp(0.0, width - 12.0);
    let b_prepaint = bounds.clone();
    let el = div()
        .relative()
        .w(px(width))
        .h(px(20.0))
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
                .child(div().h_full().w(gpui::relative(ratio)).bg(rgb(pal.accent))),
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
                move |b, _win, _cx| b_prepaint.set(b),
                |_b, _s, _win, _cx| {},
            )
            .absolute()
            .inset_0(),
        );
    if !enabled {
        return el;
    }
    let b_down = bounds.clone();
    let b_move = bounds;
    let ent_down = entity.clone();
    let ent_move = entity.clone();
    let ent_up = entity.clone();
    let ent_up_out = entity;
    el.cursor_pointer()
        .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, _win, cx| {
            let b = b_down.get();
            ent_down.update(cx, |this, cx| {
                if on_start(&mut this.state, ev.position.x, b) {
                    cx.notify();
                }
            });
        })
        .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
            let b = b_move.get();
            ent_move.update(cx, |this, cx| {
                if on_move(&mut this.state, ev.position.x, b) {
                    cx.notify();
                }
            });
        })
        .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
            ent_up.update(cx, |this, cx| {
                on_end(&mut this.state);
                cx.notify();
            });
        })
        .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
            ent_up_out.update(cx, |this, cx| {
                on_end(&mut this.state);
                cx.notify();
            });
        })
}

fn brush_slider_start(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    let Some(r) = map_slider_x_to_radius(x, b) else {
        return false;
    };
    st.brush_slider_dragging = true;
    st.editor_brush_radius = r;
    true
}

fn brush_slider_move(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    if !st.brush_slider_dragging {
        return false;
    }
    let Some(r) = map_slider_x_to_radius(x, b) else {
        return false;
    };
    st.editor_brush_radius = r;
    true
}

fn brush_slider_end(st: &mut AppState) {
    st.brush_slider_dragging = false;
}

fn hardness_slider_start(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    let Some(p) = map_slider_x_to_percent(x, b) else {
        return false;
    };
    st.hardness_slider_dragging = true;
    st.editor_brush_hardness = p;
    true
}

fn hardness_slider_move(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    if !st.hardness_slider_dragging {
        return false;
    }
    let Some(p) = map_slider_x_to_percent(x, b) else {
        return false;
    };
    st.editor_brush_hardness = p;
    true
}

fn hardness_slider_end(st: &mut AppState) {
    st.hardness_slider_dragging = false;
}

fn opacity_slider_start(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    if !st.editor_stage_layer.is_output() {
        return false;
    }
    let Some(p) = map_slider_x_to_percent(x, b) else {
        return false;
    };
    st.opacity_slider_dragging = true;
    st.editor_set_top_opacity(p as u8);
    true
}

fn opacity_slider_move(st: &mut AppState, x: Pixels, b: Bounds<Pixels>) -> bool {
    if !st.opacity_slider_dragging || !st.editor_stage_layer.is_output() {
        return false;
    }
    let Some(p) = map_slider_x_to_percent(x, b) else {
        return false;
    };
    st.editor_set_top_opacity(p as u8);
    true
}

fn opacity_slider_end(st: &mut AppState) {
    st.opacity_slider_dragging = false;
}

fn render_opacity_control(
    state: &AppState,
    pal: &ThemePalette,
    opacity_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
) -> gpui::Div {
    let opacity_active = state.editor_stage_layer.is_output();
    let opacity_ratio = state.editor_top_opacity.min(100) as f32 / 100.0;
    let slider = build_continuous_slider(
        pal,
        116.0,
        opacity_ratio,
        opacity_active,
        opacity_slider_bounds,
        entity.clone(),
        opacity_slider_start,
        opacity_slider_move,
        opacity_slider_end,
    );
    let ent_dec = entity.clone();
    let ent_inc = entity;
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .when(!opacity_active, |el| el.opacity(0.45))
        .child(div().text_xs().text_color(rgb(pal.text_muted)).child("顶图"))
        .child(toolbar_step_btn(pal, "-", opacity_active, move |_win, cx| {
            ent_dec.update(cx, |this, cx| {
                this.state.editor_adjust_top_opacity(-10);
                cx.notify();
            });
        }))
        .child(slider)
        .child(toolbar_step_btn(pal, "+", opacity_active, move |_win, cx| {
            ent_inc.update(cx, |this, cx| {
                this.state.editor_adjust_top_opacity(10);
                cx.notify();
            });
        }))
        .child(
            div()
                .w(px(34.0))
                .text_xs()
                .font_family(crate::ui::theme::MONO_FONT)
                .text_color(rgb(pal.text_main))
                .child(format!("{}%", state.editor_top_opacity)),
        )
}

fn map_slider_x_to_percent(pos_x: Pixels, bounds: Bounds<Pixels>) -> Option<u32> {
    let bw = f32::from(bounds.size.width);
    if bw <= 1.0 {
        return None;
    }
    let ratio = ((f32::from(pos_x) - f32::from(bounds.origin.x)) / bw).clamp(0.0, 1.0);
    Some((ratio * 100.0).round() as u32)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_editor_toolbar(
    state: &AppState,
    preview: &PreviewData,
    pal: &ThemePalette,
    dual_mode: bool,
    queue_total: usize,
    cur_pos_in_queue: usize,
    brush_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    hardness_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    opacity_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editor = preview.editor.as_ref();
    let is_dirty = editor.is_some_and(|e| e.dirty);

    // Continuous brush size slider (4..=120 px)
    let brush_ratio = ((state.editor_brush_radius.saturating_sub(MIN_BRUSH_RADIUS)) as f32
        / ((MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32))
        .clamp(0.0, 1.0);
    let continuous_brush_slider = build_continuous_slider(
        pal,
        128.0,
        brush_ratio,
        true,
        brush_slider_bounds,
        entity.clone(),
        brush_slider_start,
        brush_slider_move,
        brush_slider_end,
    );

    // Continuous brush hardness slider (0..=100%)
    let hard_ratio = (state.editor_brush_hardness as f32 / 100.0).clamp(0.0, 1.0);
    let continuous_hardness_slider = build_continuous_slider(
        pal,
        116.0,
        hard_ratio,
        true,
        hardness_slider_bounds,
        entity.clone(),
        hardness_slider_start,
        hardness_slider_move,
        hardness_slider_end,
    );

    let ent_view_toggle = entity.clone();
    let ent_brush_mode = entity.clone();
    let ent_brush_dec = entity.clone();
    let ent_brush_inc = entity.clone();
    let ent_hard_dec = entity.clone();
    let ent_hard_inc = entity.clone();
    let opacity_group = render_opacity_control(state, pal, opacity_slider_bounds, entity.clone());
    let ent_mask = entity.clone();
    let ent_compare = entity.clone();
    let ent_zoom_out = entity.clone();
    let ent_zoom_in = entity.clone();
    let ent_reset_view = entity.clone();
    let ent_save = entity;

    let is_paint_white = state.editor_brush_mode == BrushStrokeMode::RevealTop;

    div()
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
                                ent_view_toggle.update(cx, |this, cx| {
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
                            ent_save.update(cx, |this, cx| {
                                if let Err(e) = this.state.save_current_editor_page_async() {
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
                                    ent_brush_mode.update(cx, |this, cx| {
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
                            ent_brush_dec.update(cx, |this, cx| {
                                this.state.editor_adjust_brush(-2);
                                cx.notify();
                            });
                        }))
                        .child(continuous_brush_slider)
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            ent_brush_inc.update(cx, |this, cx| {
                                this.state.editor_adjust_brush(2);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .w(px(34.0))
                                .text_xs()
                                .font_family(crate::ui::theme::MONO_FONT)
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
                            ent_hard_dec.update(cx, |this, cx| {
                                this.state.editor_adjust_hardness(-10);
                                cx.notify();
                            });
                        }))
                        .child(continuous_hardness_slider)
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            ent_hard_inc.update(cx, |this, cx| {
                                this.state.editor_adjust_hardness(10);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .w(px(34.0))
                                .text_xs()
                                .font_family(crate::ui::theme::MONO_FONT)
                                .text_color(rgb(pal.text_main))
                                .child(format!("{}%", state.editor_brush_hardness)),
                        )
                        .child(
                            opacity_group
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(toggle_btn(
                            pal,
                            "蒙版",
                            state.show_mask_overlay,
                            move |win, cx| {
                                ent_mask.update(cx, |this, cx| {
                                    for old in this.state.editor_toggle_mask_overlay() {
                                        let _ = win.drop_image(old);
                                    }
                                    cx.notify();
                                });
                            },
                        ))
                        .child(toggle_btn(
                            pal,
                            state.editor_stage_layer.label(),
                            !state.editor_stage_layer.is_output(),
                            move |_win, cx| {
                                ent_compare.update(cx, |this, cx| {
                                    this.state.editor_cycle_stage_layer();
                                    cx.notify();
                                });
                            },
                        ))
                        .child(ctrl_btn(pal, "-", move |_win, cx| {
                            ent_zoom_out.update(cx, |this, cx| {
                                this.state.editor_zoom_by(1.0 / 1.18);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_family(crate::ui::theme::MONO_FONT)
                                .text_color(rgb(pal.text_main))
                                .w(px(42.0))
                                .flex()
                                .justify_center()
                                .child(format!("{}%", (state.editor_zoom * 100.0).round() as u32)),
                        )
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            ent_zoom_in.update(cx, |this, cx| {
                                this.state.editor_zoom_by(1.18);
                                cx.notify();
                            });
                        }))
                        .child(ctrl_btn(pal, "重置", move |_win, cx| {
                            ent_reset_view.update(cx, |this, cx| {
                                this.state.editor_reset_view();
                                cx.notify();
                            });
                        })),
                ),
        )
        .into_any_element()
}
