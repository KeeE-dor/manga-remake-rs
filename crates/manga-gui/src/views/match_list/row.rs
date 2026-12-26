use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{
    div, img, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton, SharedString,
};
use manga_core::domain::PageOutcomeStatus;
use manga_core::matcher::MatchSource;
use std::sync::Arc;

pub(super) fn render_match_row(
    state: &AppState,
    thumb_cache: &ThumbCache,
    pal: &ThemePalette,
    idx: usize,
    entity: Entity<MangaRemakeApp>,
) -> Option<AnyElement> {
    let item = state.match_items.get(idx)?;
    let threshold = state.config.similar_threshold;
    let excluded = state.excluded(item);
    let paired = item.match_page.is_some();
    let kept = item.is_locked() && paired && !excluded;

    let is_multi_selected = state.selected_rows.contains(&idx);
    let selected = state.selected_row == Some(idx) || is_multi_selected;
    let raw_thumb = thumb_cache.request(&item.raw_page);
    let top_thumb = item.match_page.as_ref().and_then(|m| thumb_cache.request(m));

    let raw_name: SharedString = item.raw_page.display_name.clone().into();
    let top_name: SharedString = item
        .match_page
        .as_ref()
        .map(|m| m.display_name.clone())
        .unwrap_or_else(|| "未匹配".to_string())
        .into();

    let row_failure = state
        .page_outcomes
        .get(&idx)
        .filter(|o| o.status == PageOutcomeStatus::Failed)
        .map(|o| o.message.clone().unwrap_or_else(|| "处理失败".to_string()));
    let (heat_bg, heat_fg) = if row_failure.is_some() || item.match_page.is_none() {
        (pal.heat_low_bg, pal.heat_low_text)
    } else if state.page_needs_review(idx) {
        (pal.heat_mid_bg, pal.heat_mid_text)
    } else {
        match (item.source, item.similarity) {
            (MatchSource::Auto, Some(sim)) if sim < threshold => {
                (pal.heat_low_bg, pal.heat_low_text)
            }
            (MatchSource::Auto, Some(sim)) if sim >= 0.85 => {
                (pal.heat_high_bg, pal.heat_high_text)
            }
            (MatchSource::Manual, _) => (pal.heat_high_bg, pal.heat_high_text),
            _ => (pal.heat_mid_bg, pal.heat_mid_text),
        }
    };

    let sim_badge_text = item
        .similarity
        .map(|v| format!("{:.1}%", v * 100.0))
        .unwrap_or_else(|| {
            if paired {
                if state.scoring_rows.contains(&idx) {
                    "计算中...".into()
                } else {
                    "无评分".into()
                }
            } else {
                "未匹配".into()
            }
        });
    let reason_tags: Vec<String> = state
        .page_review_reasons(idx)
        .into_iter()
        .filter(|r| matches!(r.as_str(), "空蒙版" | "蒙版差异过大"))
        .collect();
    let reason_badge = if reason_tags.is_empty() {
        None
    } else {
        Some(reason_tags.join(" · "))
    };
    let height = if state.large_pairs { 280.0 } else { 160.0 };
    let ent_sel = entity.clone();
    let ent_prev = entity.clone();
    let ent_ovr = entity.clone();
    let ent_clr = entity.clone();
    let ent_chk = entity.clone();
    let ent_lock = entity.clone();
    let ent_clear = entity;

    Some(
        div()
            .h(px(height + 54.0))
            .w_full()
            .px(px(12.0))
            .border_b_1()
            .border_color(if is_multi_selected {
                rgb(pal.accent)
            } else {
                rgb(pal.border_row)
            })
            .bg(if selected {
                rgb(pal.bg_hover)
            } else {
                rgba(0x00000000)
            })
            .flex()
            .flex_row()
            .items_center()
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, move |ev, _win, cx| {
                let ctrl = ev.modifiers.control || ev.modifiers.platform;
                let shift = ev.modifiers.shift;
                ent_sel.update(cx, |this, cx| {
                    if this.state.selected_row != Some(idx) {
                        this.state.selected_candidate = None;
                    }
                    let visible_order = crate::views::match_list::visible_pairs(&this.state);
                    this.state.handle_row_click(idx, ctrl, shift, &visible_order);
                    cx.notify();
                });
            })
            .child(
                div()
                    .w(px(64.0))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .w(px(14.0))
                            .h(px(14.0))
                            .flex_shrink_0()
                            .rounded(px(3.0))
                            .border_1()
                            .border_color(rgb(if is_multi_selected {
                                pal.accent
                            } else {
                                pal.border
                            }))
                            .bg(if is_multi_selected {
                                rgb(pal.accent)
                            } else {
                                rgba(0x00000000)
                            })
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .text_color(rgb(pal.accent_text))
                            .cursor_pointer()
                            .when(is_multi_selected, |el| el.child("✓"))
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                cx.stop_propagation();
                                ent_chk.update(cx, |this, cx| {
                                    this.state.toggle_row_checkbox(idx);
                                    cx.notify();
                                });
                            }),
                    )
                    .text_xs()
                    .font_family(crate::ui::theme::MONO_FONT)
                    .text_color(rgb(pal.text_subtle))
                    .child(format!("{:02}", idx + 1)),
            )
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.0))
                    .overflow_hidden()
                    .child(mini_thumb(pal, raw_thumb, height, true))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(raw_name),
                    ),
            )
            .child(
                div()
                    .w(px(136.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(2.0))
                    .when_some(reason_badge, |el, text| {
                        el.child(
                            div()
                                .px(px(6.0))
                                .py(px(1.0))
                                .rounded(px(5.0))
                                .bg(rgb(pal.heat_mid_bg))
                                .text_xs()
                                .text_color(rgb(pal.heat_mid_text))
                                .child(text),
                        )
                    })
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(6.0))
                            .bg(rgb(heat_bg))
                            .text_xs()
                            .font_family(crate::ui::theme::MONO_FONT)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(heat_fg))
                            .child(sim_badge_text),
                    )
                    .child(
                        div()
                            .text_xs()
                            .w_full()
                            .flex()
                            .flex_col()
                            .items_center()
                            .text_color(rgb(if excluded || row_failure.is_some() {
                                pal.heat_low_text
                            } else if kept {
                                pal.heat_high_text
                            } else {
                                pal.text_subtle
                            }))
                            .child(if excluded {
                                div().child("已排除").into_any_element()
                            } else if row_failure.is_some() {
                                {
                                    let first_line = row_failure
                                        .as_deref()
                                        .and_then(|msg| {
                                            msg.lines().map(str::trim).find(|l| !l.is_empty())
                                        })
                                        .unwrap_or("");
                                    let summary =
                                        crate::state::events::format_error_summary(first_line, 32);
                                    div()
                                        .w_full()
                                        .max_w(px(132.0))
                                        .flex()
                                        .flex_col()
                                        .items_center()
                                        .gap(px(2.0))
                                        .child("处理失败")
                                        .when(!summary.is_empty(), |el| {
                                            el.child(
                                                div()
                                                    .w_full()
                                                    .max_w(px(132.0))
                                                    .overflow_hidden()
                                                    .text_ellipsis()
                                                    .text_center()
                                                    .text_xs()
                                                    .text_color(rgb(pal.heat_low_text))
                                                    .child(summary),
                                            )
                                        })
                                        .into_any_element()
                                }
                            } else if kept {
                                div().child("已锁定").into_any_element()
                            } else {
                                div().into_any_element()
                            }),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.0))
                    .overflow_hidden()
                    .child(mini_thumb(pal, top_thumb, height, paired))
                    .child(
                        div()
                            .text_xs()
                            .text_color(if item.match_page.is_some() {
                                rgb(pal.text_main)
                            } else {
                                rgb(pal.text_subtle)
                            })
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(top_name),
                    ),
            )
            .child(
                div()
                    .w(px(112.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(4.0))
                    .child(small_btn(
                        pal,
                        if excluded { "恢复" } else { "排除" },
                        move |_, cx| {
                            ent_clr.update(cx, |this, cx| {
                                if excluded {
                                    this.state.restore_pair(idx);
                                } else {
                                    this.state.exclude_pair(idx);
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .when(paired, |el| {
                        el.child(small_btn(pal, "编辑", move |_win, cx| {
                            ent_prev.update(cx, |this, cx| {
                                this.state.open_editor_for_row(idx);
                                this.editor_needs_focus = true;
                                cx.notify();
                            });
                        }))
                    })
                    .child(small_btn(
                        pal,
                        if paired { "换图" } else { "手动配对" },
                        move |_, cx| {
                            ent_ovr.update(cx, |this, cx| {
                                this.state.begin_pairing(idx);
                                cx.notify();
                            });
                        },
                    ))
                    .when(paired, |el| {
                        el.child(small_btn(
                            pal,
                            if item.is_locked() { "解锁" } else { "锁定" },
                            move |_win, cx| {
                                ent_lock.update(cx, |this, cx| {
                                    this.state.toggle_lock_row(idx);
                                    cx.notify();
                                });
                            },
                        ))
                        .child(small_btn(pal, "解除配对", move |_win, cx| {
                            ent_clear.update(cx, |this, cx| {
                                this.state.clear_match_row(idx);
                                cx.notify();
                            });
                        }))
                    }),
            )
            .into_any_element(),
    )
}

fn mini_thumb(
    pal: &ThemePalette,
    render_img: Option<Arc<gpui::RenderImage>>,
    height: f32,
    paired: bool,
) -> impl IntoElement {
    let el = div()
        .w_full()
        .h(px(height))
        .flex_shrink_0()
        .rounded(px(6.0))
        .bg(rgb(pal.bg_input))
        .overflow_hidden()
        .flex()
        .items_center()
        .justify_center();

    if let Some(ri) = render_img {
        el.child(
            img(ri)
                .object_fit(gpui::ObjectFit::Contain)
                .w_full()
                .h_full(),
        )
    } else {
        el.child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_subtle))
                .child(if paired { "加载中…" } else { "无配对" }),
        )
    }
}

pub(super) fn small_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(8.0))
        .cursor_pointer()
        .bg(rgb(pal.bg_hover))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            cx.stop_propagation();
            on_click(win, cx);
        })
}
