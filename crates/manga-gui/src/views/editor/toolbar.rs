use crate::app::MangaRemakeApp;
use crate::editor::{BrushStrokeMode, EditorViewMode, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS};
use crate::state::{AppState, PreviewData};
use crate::ui::controls::{accent_btn, ctrl_btn, toggle_btn, toggle_btn_dyn};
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
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editor = preview.editor.as_ref();
    let issue_pixels = editor.map(|e| e.issue_pixel_count).unwrap_or(0);
    let is_dirty = editor.is_some_and(|e| e.dirty);

    // Continuous brush size slider (4..=120 px)
    let brush_ratio = ((state.editor_brush_radius.saturating_sub(MIN_BRUSH_RADIUS)) as f32
        / ((MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32))
        .clamp(0.0, 1.0);
    let slider_w = 168.0_f32;
    let thumb_left = (brush_ratio * (slider_w - 12.0)).clamp(0.0, slider_w - 12.0);
    let sb_prepaint = brush_slider_bounds.clone();
    let sb_down = brush_slider_bounds.clone();
    let sb_move = brush_slider_bounds;
    let ent_sb_down = entity.clone();
    let ent_sb_move = entity.clone();
    let ent_sb_up = entity.clone();
    let ent_sb_up_out = entity.clone();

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
        })
        .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
            let _ = ent_sb_up_out.update(cx, |this, cx| {
                this.state.brush_slider_dragging = false;
                cx.notify();
            });
        });

    // Continuous brush hardness slider (0..=100%)
    let hard_ratio = (state.editor_brush_hardness as f32 / 100.0).clamp(0.0, 1.0);
    let hard_slider_w = 144.0_f32;
    let hard_thumb_left = (hard_ratio * (hard_slider_w - 12.0)).clamp(0.0, hard_slider_w - 12.0);
    let hb_prepaint = hardness_slider_bounds.clone();
    let hb_down = hardness_slider_bounds.clone();
    let hb_move = hardness_slider_bounds;
    let ent_hb_down = entity.clone();
    let ent_hb_move = entity.clone();
    let ent_hb_up = entity.clone();
    let ent_hb_up_out = entity.clone();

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
        })
        .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
            let _ = ent_hb_up_out.update(cx, |this, cx| {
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
        )
        .into_any_element()
}
