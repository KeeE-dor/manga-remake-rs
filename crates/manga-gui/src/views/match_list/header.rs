use super::row::small_btn;
use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity, MouseButton};

pub(super) fn render_header_row(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let threshold = state.config.similar_threshold;
    let ent_th_dec = entity.clone();
    let ent_th_inc = entity.clone();
    let ent_name = entity.clone();
    let ent_order = entity.clone();
    let ent_batch = entity.clone();
    let ent_rename = entity.clone();

    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(12.0))
                .child(
                    div()
                        .text_xl()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(pal.text_main))
                        .child("重嵌"),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(px(8.0))
                        .bg(rgb(pal.bg_panel))
                        .border_1()
                        .border_color(rgb(pal.border))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("匹配阈值"),
                        )
                        .child(
                            div()
                                .px(px(6.0))
                                .py(px(1.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child("-")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    ent_th_dec.update(cx, |this, cx| {
                                        this.state.config.similar_threshold =
                                            (this.state.config.similar_threshold - 0.05)
                                                .clamp(0.10, 0.99);
                                        this.save_config();
                                        cx.notify();
                                    });
                                }),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(pal.text_main))
                                .child(format!("{threshold:.2}")),
                        )
                        .child(
                            div()
                                .px(px(6.0))
                                .py(px(1.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child("+")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    ent_th_inc.update(cx, |this, cx| {
                                        this.state.config.similar_threshold =
                                            (this.state.config.similar_threshold + 0.05)
                                                .clamp(0.10, 0.99);
                                        this.save_config();
                                        cx.notify();
                                    });
                                }),
                        ),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .when(
                    !state.run_state.is_running && state.failed_page_count() > 0,
                    |el| {
                        let ent = entity.clone();
                        let count = state.failed_page_count();
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(7.0))
                                .rounded(px(8.0))
                                .cursor_pointer()
                                .bg(rgb(pal.heat_low_bg))
                                .text_xs()
                                .text_color(rgb(pal.heat_low_text))
                                .child(format!("仅重试失败页 ({count})"))
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    ent.update(cx, |this, cx| {
                                        this.state.retry_failed_pages(false);
                                        cx.notify();
                                    });
                                }),
                        )
                    },
                )
                .child({
                    let ent_match = entity.clone();
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_match.update(cx, |this, cx| {
                                this.state.run_match_job();
                                cx.notify();
                            });
                        })
                })
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("按名字匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_name.update(cx, |this, cx| {
                                this.state.run_by_name_match_async();
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("按页数匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_order.update(cx, |this, cx| {
                                this.state.run_by_order_match_async();
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("重命名导出")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_rename.update(cx, |this, cx| {
                                this.state.run_rename_job();
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(14.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.accent))
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.accent_text))
                        .child("批量重制")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_batch.update(cx, |this, cx| {
                                this.state.run_batch_job(false);
                                cx.notify();
                            });
                        }),
                ),
        )
        .into_any_element()
}

pub(super) fn render_tools_bar(
    state: &AppState,
    pal: &ThemePalette,
    matched_count: usize,
    total_count: usize,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let kept = state
        .match_items
        .iter()
        .filter(|i| state.included(i))
        .count();
    let rejected = state
        .match_items
        .iter()
        .filter(|i| state.excluded(i))
        .count();
    let sort_label = if state.sort_anomalies {
        "异常优先"
    } else if state.sort_scores.is_some() {
        "相似度"
    } else {
        "按页数"
    };
    let is_desc = if let Some(score_desc) = state.sort_scores {
        score_desc
    } else {
        state.sort_desc
    };
    let ent_sort_toggle = entity.clone();
    let ent_sort_dir = entity.clone();
    let ent_large = entity;

    div()
        .flex()
        .items_center()
        .gap(px(8.))
        .px(px(12.))
        .h(px(40.))
        .flex_shrink_0()
        .child(
            div()
                .w(px(108.0))
                .cursor_pointer()
                .px(px(10.))
                .py(px(4.))
                .rounded(px(6.))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(if state.sort_menu_open {
                    pal.accent
                } else {
                    pal.border
                }))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child(sort_label)
                .child(
                    div()
                        .text_color(rgb(pal.text_subtle))
                        .child(if state.sort_menu_open { "▴" } else { "▾" }),
                )
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent_sort_toggle.update(cx, |this, cx| {
                        this.state.sort_menu_open = !this.state.sort_menu_open;
                        cx.notify();
                    });
                }),
        )
        .child(
            div()
                .cursor_pointer()
                .px(px(9.))
                .py(px(4.))
                .rounded(px(6.))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child(if is_desc { "倒序 ↓" } else { "正序 ↑" })
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent_sort_dir.update(cx, |this, cx| {
                        if let Some(score_desc) = this.state.sort_scores {
                            this.state.sort_scores = Some(!score_desc);
                            this.state.sort_desc = !score_desc;
                        } else {
                            this.state.sort_desc = !this.state.sort_desc;
                        }
                        cx.notify();
                    });
                }),
        )
        .child(small_btn(
            pal,
            if state.large_pairs {
                "标准图"
            } else {
                "大图"
            },
            move |_, cx| {
                ent_large.update(cx, |this, cx| {
                    this.state.large_pairs = !this.state.large_pairs;
                    cx.notify();
                });
            },
        ))
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_subtle))
                .child(format!(
                    "已配对 {matched_count}/{total_count} · 将处理 {kept} · 已排除 {rejected}"
                )),
        )
        .into_any_element()
}

pub(super) fn render_table_header(pal: &ThemePalette) -> AnyElement {
    div()
        .h(px(36.0))
        .w_full()
        .px(px(16.0))
        .bg(rgb(pal.bg_panel))
        .border_b_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_row()
        .items_center()
        .text_xs()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(rgb(pal.text_subtle))
        .child(div().w(px(48.0)).child("#"))
        .child(div().flex_1().flex().justify_center().child("底图"))
        .child(
            div()
                .w(px(136.0))
                .flex()
                .justify_center()
                .child("相似度 / 复核"),
        )
        .child(div().flex_1().flex().justify_center().child("汉化图"))
        .child(div().w(px(112.0)).flex().justify_center().child("操作"))
        .into_any_element()
}
