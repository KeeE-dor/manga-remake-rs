use crate::app::MangaRemakeApp;
use crate::state::AppState;

use crate::views::sidebar::ThemePalette;
use gpui::{div, img, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton};
fn preview_stage_size(width: u32, height: u32, zoom_percent: u32) -> (f32, f32) {
    const MAX_BASE_W: f32 = 1000.0;
    const MAX_BASE_H: f32 = 596.0;
    let (base_w, base_h) = if width > 0 && height > 0 {
        let img_w = width as f32;
        let img_h = height as f32;
        let scale = (MAX_BASE_W / img_w).min(MAX_BASE_H / img_h);
        (img_w * scale, img_h * scale)
    } else {
        (640.0, 480.0)
    };
    let zoom = (zoom_percent.clamp(50, 400) as f32) / 100.0;
    ((base_w * zoom).max(1.0), (base_h * zoom).max(1.0))
}

pub fn render_preview_modal(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> Option<AnyElement> {
    if !state.preview_open {
        return None;
    }
    let preview = state.preview.as_ref()?;
    let split_ratio = state.split_ratio.clamp(0.0, 1.0);
    let split_pct = split_ratio * 100.0;
    let (stage_w, stage_h) = preview_stage_size(preview.width, preview.height, state.zoom_percent);
    let split_x = stage_w * split_ratio;

    let raw_ri = preview.raw_image.clone();
    let out_ri = preview.out_image.clone();
    let mask_ri = if state.show_mask_overlay {
        preview.mask_image.clone()
    } else {
        None
    };

    let stage_summary = if preview.page_reports.is_empty() {
        None
    } else {
        Some(
            preview
                .page_reports
                .iter()
                .map(|r| format!("{}:{}({})", r.stage, r.actual_algorithm, r.device))
                .collect::<Vec<_>>()
                .join(" · "),
        )
    };

    let ent_mask = entity.clone();
    let ent_zoom_out = entity.clone();
    let ent_zoom_in = entity.clone();
    let ent_split_left = entity.clone();
    let ent_split_right = entity.clone();
    let ent_close = entity;

    Some(
        div()
            .absolute()
            .inset_0()
            .bg(rgba(0x000000b8))
            .flex()
            .items_center()
            .justify_center()
            .p(px(24.0))
            .child(
                div()
                    .w(px(1040.0))
                    .h(px(740.0))
                    .bg(rgb(pal.bg_app))
                    .rounded(px(14.0))
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .child(
                        div()
                            .px(px(16.0))
                            .py(px(16.0))
                            .bg(rgb(pal.bg_chrome))
                            .border_b_1()
                            .border_color(rgb(pal.border))
                            .flex()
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
                                                "卷帘对比 · {} ({}x{})",
                                                preview.title, preview.width, preview.height
                                            )),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_family("Consolas")
                                            .text_color(rgb(pal.text_subtle))
                                            .child(format!("{} ms", preview.elapsed_ms)),
                                    )
                                    .when_some(stage_summary, |el, summary| {
                                        el.child(
                                            div()
                                                .px(px(6.0))
                                                .py(px(2.0))
                                                .rounded(px(4.0))
                                                .bg(rgb(pal.bg_panel))
                                                .text_xs()
                                                .font_family("Consolas")
                                                .text_color(rgb(pal.text_muted))
                                                .child(summary),
                                        )
                                    })
                                    .when_some(preview.warning.as_ref(), |el, w| {
                                        el.child(
                                            div()
                                                .px(px(6.0))
                                                .py(px(2.0))
                                                .rounded(px(4.0))
                                                .bg(rgb(pal.heat_mid_bg))
                                                .text_xs()
                                                .text_color(rgb(pal.heat_mid_text))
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
                                        if state.show_mask_overlay {
                                            "红膜 Mask: 开"
                                        } else {
                                            "叠加红膜 Mask"
                                        },
                                        move |_win, cx| {
                                            let _ = ent_mask.update(cx, |this, cx| {
                                                this.state.show_mask_overlay =
                                                    !this.state.show_mask_overlay;
                                                cx.notify();
                                            });
                                        },
                                    ))
                                    .child(ctrl_btn(pal, "-", move |_win, cx| {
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
                                    .child(ctrl_btn(pal, "+", move |_win, cx| {
                                        let _ = ent_zoom_in.update(cx, |this, cx| {
                                            this.state.zoom_percent =
                                                (this.state.zoom_percent + 25).min(400);
                                            cx.notify();
                                        });
                                    }))
                                    .child(ctrl_btn(pal, "×", move |_win, cx| {
                                        let _ = ent_close.update(cx, |this, cx| {
                                            this.state.preview_open = false;
                                            this.state.preview = None;
                                            cx.notify();
                                        });
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .relative()
                            .bg(rgb(pal.bg_input))
                            .flex()
                            .id("preview-scroll")
                            .overflow_scroll()
                            .child(
                                div()
                                    .relative()
                                    .w(px(stage_w))
                                    .h(px(stage_h))
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .bg(rgb(pal.bg_panel))
                                    .child(
                                        div()
                                            .absolute()
                                            .top_0()
                                            .left_0()
                                            .w(px(stage_w))
                                            .h(px(stage_h))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(if let Some(ri) = out_ri {
                                                img(ri).w_full().h_full().into_any_element()
                                            } else {
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(pal.text_subtle))
                                                    .child("暂无成品图")
                                                    .into_any_element()
                                            }),
                                    )
                                    .when_some(mask_ri, |el, ri| {
                                        el.child(
                                            div()
                                                .absolute()
                                                .top_0()
                                                .left_0()
                                                .w(px(stage_w))
                                                .h(px(stage_h))
                                                .child(img(ri).w_full().h_full()),
                                        )
                                    })
                                    .child(
                                        div()
                                            .absolute()
                                            .top_0()
                                            .left_0()
                                            .w(px(split_x))
                                            .h(px(stage_h))
                                            .overflow_hidden()
                                            .border_r_2()
                                            .border_color(rgb(pal.accent))
                                            .bg(rgba(0x3b82f610))
                                            .child(
                                                div()
                                                    .absolute()
                                                    .top_0()
                                                    .left_0()
                                                    .w(px(stage_w))
                                                    .h(px(stage_h))
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .child(if let Some(ri) = raw_ri {
                                                        img(ri).w_full().h_full().into_any_element()
                                                    } else {
                                                        div()
                                                            .text_xs()
                                                            .text_color(rgb(pal.text_subtle))
                                                            .child("暂无原图")
                                                            .into_any_element()
                                                    }),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .absolute()
                                    .top(px(16.0))
                                    .left(px(16.0))
                                    .px(px(8.0))
                                    .py(px(4.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(pal.bg_chrome))
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .child("底图"),
                            )
                            .child(
                                div()
                                    .absolute()
                                    .top(px(16.0))
                                    .right(px(16.0))
                                    .px(px(8.0))
                                    .py(px(4.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(pal.bg_chrome))
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .child(if state.show_mask_overlay {
                                        "成品 + Mask"
                                    } else {
                                        "成品"
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .h(px(48.0))
                            .px(px(16.0))
                            .bg(rgb(pal.bg_chrome))
                            .border_t_1()
                            .border_color(rgb(pal.border))
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .font_family("Consolas")
                                    .text_color(rgb(pal.text_muted))
                                    .child(format!("卷帘 {split_pct:.0}%")),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(ctrl_btn(pal, "卷帘 ←", move |_win, cx| {
                                        let _ = ent_split_left.update(cx, |this, cx| {
                                            this.state.split_ratio =
                                                (this.state.split_ratio - 0.1).clamp(0.0, 1.0);
                                            cx.notify();
                                        });
                                    }))
                                    .child(
                                        div()
                                            .w(px(180.0))
                                            .h(px(6.0))
                                            .rounded(px(3.0))
                                            .bg(rgb(pal.bg_card))
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(gpui::relative(
                                                        state.split_ratio.clamp(0.0, 1.0),
                                                    ))
                                                    .bg(rgb(pal.accent)),
                                            ),
                                    )
                                    .child(ctrl_btn(pal, "卷帘 →", move |_win, cx| {
                                        let _ = ent_split_right.update(cx, |this, cx| {
                                            this.state.split_ratio =
                                                (this.state.split_ratio + 0.1).clamp(0.0, 1.0);
                                            cx.notify();
                                        });
                                    })),
                            ),
                    ),
            )
            .into_any_element(),
    )
}

fn ctrl_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(4.0))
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
