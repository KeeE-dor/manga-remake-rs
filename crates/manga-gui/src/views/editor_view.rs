use crate::app::{handle_editor_key_down, MangaRemakeApp};
use crate::editor::{BrushStrokeMode, EditorViewMode, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS};
use crate::state::AppState;
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{
    canvas, div, img, prelude::*, px, rgb, AnyElement, Bounds, Entity, FocusHandle, MouseButton,
    MouseDownEvent, MouseMoveEvent, Pixels, SharedString,
};
use std::cell::Cell;
use std::rc::Rc;

fn editor_stage_size(width: u32, height: u32, zoom_percent: u32, dual_mode: bool) -> (f32, f32) {
    let max_base_w = if dual_mode { 480.0 } else { 960.0 };
    let max_base_h = 720.0;
    let (base_w, base_h) = if width > 0 && height > 0 {
        let img_w = width as f32;
        let img_h = height as f32;
        let scale = (max_base_w / img_w).min(max_base_h / img_h);
        (img_w * scale, img_h * scale)
    } else {
        (480.0, 680.0)
    };
    let zoom = (zoom_percent.clamp(50, 400) as f32) / 100.0;
    ((base_w * zoom).max(1.0), (base_h * zoom).max(1.0))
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

pub fn render_editor_view(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    editor_focus: FocusHandle,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editable_rows = state.editable_rows();
    let queue_total = editable_rows.len();

    // Pre-warm thumbnails for queue head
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
        .w(px(240.0))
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
                    .child("先在「重嵌」页完成匹配或批量导出后，即可在此左右对照并用画笔修补（左键补汉化，右键恢复原图）"),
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
    let (stage_w, stage_h) =
        editor_stage_size(preview.width, preview.height, state.zoom_percent, dual_mode);

    let raw_ri = preview.raw_image.clone();
    let out_ri = if state.compare_raw_only {
        preview.raw_image.clone()
    } else {
        preview.out_image.clone()
    };
    let mask_ri = if state.show_mask_overlay && !state.compare_raw_only {
        preview.mask_image.clone()
    } else {
        None
    };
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

    let build_editable_stage = || {
        let bounds_for_prepaint = canvas_bounds.clone();
        let bounds_down_l = canvas_bounds.clone();
        let bounds_down_r = canvas_bounds.clone();
        let bounds_move = canvas_bounds.clone();
        let ent_l = entity.clone();
        let ent_r = entity.clone();
        let ent_m = entity.clone();
        let ent_ul = entity.clone();
        let ent_ur = entity.clone();

        div()
            .relative()
            .w(px(stage_w))
            .h(px(stage_h))
            .flex_shrink_0()
            .overflow_hidden()
            .bg(rgb(pal.bg_panel))
            .border_1()
            .border_color(rgb(pal.border))
            .cursor_crosshair()
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(if let Some(ri) = out_ri.clone() {
                        img(ri).w_full().h_full().into_any_element()
                    } else {
                        div()
                            .text_xs()
                            .text_color(rgb(pal.text_subtle))
                            .child("暂无成品图")
                            .into_any_element()
                    }),
            )
            .when_some(mask_ri.clone(), |el, ri| {
                el.child(div().absolute().inset_0().child(img(ri).w_full().h_full()))
            })
            .when_some(issue_ri.clone(), |el, ri| {
                el.child(div().absolute().inset_0().child(img(ri).w_full().h_full()))
            })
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
                        if !this.state.compare_raw_only {
                            this.state
                                .editor_begin_stroke(BrushStrokeMode::RestoreBase, ix, iy);
                            cx.notify();
                        }
                    });
                }
            })
            .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
                if let Some((ix, iy)) =
                    map_window_to_image(ev.position, bounds_move.get(), img_w, img_h)
                {
                    let _ = ent_m.update(cx, |this, cx| {
                        if this.state.editor_continue_stroke(ix, iy) {
                            cx.notify();
                        }
                    });
                }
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

    let brush_ratio = ((state.editor_brush_radius.saturating_sub(MIN_BRUSH_RADIUS)) as f32
        / ((MAX_BRUSH_RADIUS - MIN_BRUSH_RADIUS) as f32))
        .clamp(0.0, 1.0);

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
                                this.state.editor_adjust_brush(-4);
                                cx.notify();
                            });
                        }))
                        .child({
                            let steps: [u32; 7] = [6, 12, 20, 32, 48, 72, 108];
                            div()
                                .w(px(108.0))
                                .h(px(18.0))
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(2.0))
                                .children(steps.iter().map(|&sz| {
                                    let active = state.editor_brush_radius >= sz;
                                    let ent = entity.clone();
                                    div()
                                        .flex_1()
                                        .h(px(8.0))
                                        .rounded(px(2.0))
                                        .cursor_pointer()
                                        .bg(rgb(if active { pal.accent } else { pal.bg_card }))
                                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.editor_brush_radius = sz;
                                                cx.notify();
                                            });
                                        })
                                }))
                        })
                        .child(ctrl_btn(pal, "+", move |_win, cx| {
                            let _ = ent_brush_inc.update(cx, |this, cx| {
                                this.state.editor_adjust_brush(4);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .text_color(rgb(pal.text_main))
                                .child(format!(
                                    "{}px ({:.0}%)",
                                    state.editor_brush_radius,
                                    brush_ratio * 100.0
                                )),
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
                                    this.state.show_mask_overlay = !this.state.show_mask_overlay;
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
                        .child(ctrl_btn(pal, "缩放-", move |_win, cx| {
                            let _ = ent_zoom_out.update(cx, |this, cx| {
                                this.state.zoom_percent =
                                    this.state.zoom_percent.saturating_sub(25).max(50);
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
                        .child(ctrl_btn(pal, "缩放+", move |_win, cx| {
                            let _ = ent_zoom_in.update(cx, |this, cx| {
                                this.state.zoom_percent = (this.state.zoom_percent + 25).min(400);
                                cx.notify();
                            });
                        })),
                ),
        );

    let center_stage = if dual_mode {
        div()
            .flex_1()
            .h_full()
            .bg(rgb(pal.bg_input))
            .id("editor-dual-scroll")
            .overflow_scroll()
            .p(px(12.0))
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_row()
                    .items_start()
                    .justify_center()
                    .gap(px(14.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(pal.text_muted))
                                    .child("高清原图"),
                            )
                            .child(
                                div()
                                    .w(px(stage_w))
                                    .h(px(stage_h))
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .bg(rgb(pal.bg_panel))
                                    .border_1()
                                    .border_color(rgb(pal.border))
                                    .child(if let Some(ri) = raw_ri.clone() {
                                        img(ri).w_full().h_full().into_any_element()
                                    } else {
                                        div().into_any_element()
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(pal.accent_text_fg))
                                    .child("成品图（左键涂抹补汉化 · 右键涂抹恢复原图）"),
                            )
                            .child(build_editable_stage()),
                    ),
            )
            .into_any_element()
    } else {
        div()
            .flex_1()
            .h_full()
            .bg(rgb(pal.bg_input))
            .id("editor-single-scroll")
            .overflow_scroll()
            .p(px(12.0))
            .child(
                div()
                    .w_full()
                    .flex()
                    .justify_center()
                    .child(build_editable_stage()),
            )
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
