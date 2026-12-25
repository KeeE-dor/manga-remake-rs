use super::row::small_btn;
use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity, MouseButton};
use manga_core::application::BatchLifecycleState;

pub(super) fn render_header_row(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let has_items = !state.match_items.is_empty();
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
                .when(has_items, |el| {
                    el.child(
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
                                            this.state.recompute_assignments_for_threshold();
                                            this.save_config();
                                            cx.notify();
                                        });
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_family(crate::ui::theme::MONO_FONT)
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
                                            this.state.recompute_assignments_for_threshold();
                                            this.save_config();
                                            cx.notify();
                                        });
                                    }),
                            ),
                    )
                }),
        )
        .when(has_items, |el| {
            let ent_match = entity.clone();
            el.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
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
                            .when(!state.batch_lifecycle.is_active(), |el| el.bg(rgb(pal.accent)))
                            .when(state.batch_lifecycle.is_active(), |el| el.px(px(0.0)).py(px(0.0)))
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .when(!state.batch_lifecycle.is_active(), |el| el.text_color(rgb(pal.accent_text)))
                            .child(if state.batch_lifecycle.is_active() {
                                render_batch_controls(state, pal, ent_batch.clone())
                            } else {
                                "批量重制".into_any_element()
                            })
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                ent_batch.update(cx, |this, cx| {
                                    if !this.state.batch_lifecycle.is_active() {
                                        this.state.run_batch_job(false);
                                    }
                                    cx.notify();
                                });
                            }),
                    ),
            )
        })
        .into_any_element()
}

fn render_batch_controls(
    state: &AppState,
    pal: &ThemePalette,
    ent_batch: Entity<MangaRemakeApp>,
) -> AnyElement {
    if state.batch_lifecycle.is_active() {
        let is_paused = matches!(
            state.batch_lifecycle,
            BatchLifecycleState::Paused | BatchLifecycleState::Pausing
        );
        let ent_pause = ent_batch.clone();
        let ent_cancel = ent_batch;
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.0))
            .child(
                div()
                    .px(px(14.0))
                    .py(px(7.0))
                    .rounded(px(8.0))
                    .cursor_pointer()
                    .bg(rgb(pal.danger))
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(pal.danger_text))
                    .child(if is_paused { "继续" } else { "暂停" })
                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                        ent_pause.update(cx, |this, cx| {
                            if matches!(
                                this.state.batch_lifecycle,
                                BatchLifecycleState::Paused | BatchLifecycleState::Pausing
                            ) {
                                this.state.resume_paused_job();
                            } else {
                                this.state.pause_batch_job();
                            }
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
                    .bg(rgb(pal.danger))
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(pal.danger_text))
                    .child("终止")
                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                        ent_cancel.update(cx, |this, cx| {
                            this.state.cancel_active_job();
                            cx.notify();
                        });
                    }),
            )
            .into_any_element()
    } else {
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
            })
            .into_any_element()
    }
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
    } else if state.sort_locked {
        "锁定优先"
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
    let selected_count = state.selected_rows.len();
    let batch_active = state.batch_lifecycle.is_active();
    let ent_sel_lock = entity.clone();
    let ent_sel_unlock = entity.clone();
    let ent_sel_unpair = entity.clone();
    let ent_sel_batch = entity.clone();
    let ent_sel_excl = entity.clone();
    let ent_sel_clear = entity.clone();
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
        .when(selected_count > 0, |el| {
            el.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .ml(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(pal.accent))
                            .child(format!("已选 {selected_count}")),
                    )
                    .child(small_btn(pal, "锁定", move |_, cx| {
                        ent_sel_lock.update(cx, |this, cx| {
                            this.state.lock_selected_rows(true);
                            cx.notify();
                        });
                    }))
                    .child(small_btn(pal, "解锁", move |_, cx| {
                        ent_sel_unlock.update(cx, |this, cx| {
                            this.state.lock_selected_rows(false);
                            cx.notify();
                        });
                    }))
                    .child(small_btn(pal, "解除配对", move |_, cx| {
                        ent_sel_unpair.update(cx, |this, cx| {
                            this.state.clear_selected_matches();
                            cx.notify();
                        });
                    }))
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(5.0))
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .when(!batch_active, |el| {
                                el.bg(rgb(pal.accent))
                                    .text_color(rgb(pal.accent_text))
                                    .cursor_pointer()
                            })
                            .when(batch_active, |el| {
                                el.bg(rgb(pal.bg_card))
                                    .border_1()
                                    .border_color(rgb(pal.border))
                                    .text_color(rgb(pal.text_subtle))
                                    .opacity(0.6)
                            })
                            .child("重嵌选中")
                            .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                if !batch_active {
                                    ent_sel_batch.update(cx, |this, cx| {
                                        this.state.run_batch_job_for_selected(false);
                                        cx.notify();
                                    });
                                }
                            }),
                    )
                    .child(small_btn(pal, "排除", move |_, cx| {
                        ent_sel_excl.update(cx, |this, cx| {
                            this.state.exclude_selected_rows(true);
                            cx.notify();
                        });
                    }))
                    .child(small_btn(pal, "清空选择", move |_, cx| {
                        ent_sel_clear.update(cx, |this, cx| {
                            this.state.clear_row_selection();
                            cx.notify();
                        });
                    })),
            )
        })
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
        .child(div().w(px(64.0)).child("#"))
        .child(div().flex_1().flex().justify_center().child("底图"))
        .child(
            div()
                .w(px(136.0))
                .flex()
                .justify_center()
                .child("相似度"),
        )
        .child(div().flex_1().flex().justify_center().child("汉化图"))
        .child(div().w(px(112.0)).flex().justify_center().child("操作"))
        .into_any_element()
}
