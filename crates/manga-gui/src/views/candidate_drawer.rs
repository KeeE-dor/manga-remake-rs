use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{div, img, prelude::*, px, rgb, AnyElement, Entity, MouseButton, SharedString};

pub fn render_candidate_drawer(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let header_bar = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .px(px(12.0))
        .py(px(10.0))
        .border_b_1()
        .border_color(rgb(pal.border))
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_main))
                .child("候选图库（手动配对 / 换图）"),
        )
        .child({
            let ent = entity.clone();
            div()
                .px(px(6.0))
                .py(px(2.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child("×")
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    ent.update(cx, |this, cx| {
                        this.state.drawer_open = false;
                        this.save_config();
                        cx.notify();
                    });
                })
        });

    let body = render_candidates_panel(state, pal, thumb_cache, entity);

    div()
        .w(px(320.0))
        .h_full()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .bg(rgb(pal.bg_card))
        .rounded(px(14.0))
        .overflow_hidden()
        .child(header_bar)
        .child(body)
        .into_any_element()
}

fn render_candidates_panel(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let _ = thumb_cache;
    if state.candidate_pages.is_empty() {
        return div()
            .p(px(16.0))
            .text_xs()
            .text_color(rgb(pal.text_muted))
            .child("暂无候选上层图")
            .into_any_element();
    }
    let Some(row) = state.selected_row.filter(|&r| r < state.match_items.len()) else {
        return div()
            .p(px(16.0))
            .text_xs()
            .text_color(rgb(pal.text_muted))
            .child("请先在左侧选择底图")
            .into_any_element();
    };
    let item = &state.match_items[row];
    let order = state.candidate_order(row);
    let colors = pal.clone();
    let mut header = div()
        .p(px(10.))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .gap(px(6.))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(div().overflow_hidden().whitespace_nowrap().child(format!(
            "底图 #{} · {}",
            row + 1,
            item.raw_page.display_name
        )))
        .child(div().text_color(rgb(pal.text_subtle)).child(
            if order.iter().any(|v| v.1.is_some()) {
                "按相似度排列 · 点击汉化图配对"
            } else {
                "按页序排列 · 点击汉化图配对"
            },
        ));
    if let Some((cand, owners)) = state.selected_candidate.and_then(|c| {
        let owners = state.candidate_owners(c, row);
        (!owners.is_empty()).then_some((c, owners))
    }) {
        let reuse = entity.clone();
        let confirm = entity.clone();
        let cancel = entity.clone();
        let owner = owners[0];
        let single_owner = owners.len() == 1;
        let swap = item.match_page.is_some();
        let owners_label = owners
            .iter()
            .map(|o| format!("#{}", o + 1))
            .collect::<Vec<_>>()
            .join("、");
        let hint = if single_owner {
            format!(
                "此汉化图已配给第 {} 页：可直接「同时配对」复用，或{}。",
                owner + 1,
                if swap { "与该页交换" } else { "转移给当前页" }
            )
        } else {
            format!("此汉化图已配给 {owners_label}，可直接「同时配对」复用。")
        };
        let mut actions = div().flex().gap(px(8.)).child(
            div()
                .cursor_pointer()
                .rounded(px(6.))
                .p(px(6.))
                .bg(rgb(pal.accent))
                .text_color(rgb(pal.accent_text))
                .child("同时配对")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    reuse.update(cx, |this, cx| {
                        this.state.confirm_reuse(row, cand);
                        cx.notify();
                    });
                }),
        );
        if single_owner {
            actions = actions.child(
                div()
                    .cursor_pointer()
                    .rounded(px(6.))
                    .p(px(6.))
                    .bg(rgb(pal.bg_panel))
                    .border_1()
                    .border_color(rgb(pal.border))
                    .text_color(rgb(pal.text_main))
                    .child(if swap { "交换" } else { "转移" })
                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                        confirm.update(cx, |this, cx| {
                            this.state.confirm_transfer(row, cand, owner);
                            cx.notify();
                        });
                    }),
            );
        }
        actions = actions.child(
            div()
                .cursor_pointer()
                .p(px(6.))
                .child("取消")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    cancel.update(cx, |this, cx| {
                        this.state.selected_candidate = None;
                        cx.notify();
                    });
                }),
        );
        header = header
            .child(div().text_color(rgb(pal.heat_mid_text)).child(hint))
            .child(actions);
    }
    let list = gpui::uniform_list(
        SharedString::from(format!("candidates-{row}")),
        order.len(),
        move |range, _, cx| {
            let app = entity.read(cx);
            let state = &app.state;
            let pal = &colors;
            let thumb_cache = &app.thumb_cache;
            range
                .filter_map(|pos| {
                    let (idx, score) = *order.get(pos)?;
                    let page = state.candidate_pages.get(idx)?;
                    let current = state
                        .match_items
                        .get(row)?
                        .match_page
                        .as_ref()
                        .is_some_and(|p| p.path == page.path && p.region == page.region);
                    let selected = state.selected_candidate == Some(idx) || current;
                    let owners = state.candidate_owners(idx, row);
                    let usage = if current {
                        if owners.is_empty() {
                            "当前配对".to_owned()
                        } else {
                            let list = owners
                                .iter()
                                .map(|o| format!("#{}", o + 1))
                                .collect::<Vec<_>>()
                                .join(",");
                            format!("当前配对 · 同配 {list}")
                        }
                    } else if !owners.is_empty() {
                        let list = owners
                            .iter()
                            .map(|o| format!("#{}", o + 1))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("已配给 {list}")
                    } else {
                        "可配对".to_owned()
                    };
                    let score = score
                        .map(|v| format!("{:.1}%", v * 100.))
                        .unwrap_or_else(|| "无评分".to_owned());
                    let thumb = thumb_cache.request(page);
                    let label: SharedString =
                        format!("{score} · {usage} · {}", page.display_name).into();
                    let ent = entity.clone();

                    Some(
                        div()
                            .h(px(160.))
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .p(px(8.0))
                            .rounded(px(12.0))
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(if selected {
                                rgb(pal.accent)
                            } else {
                                rgb(pal.border)
                            })
                            .cursor_pointer()
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                ent.update(cx, |this, cx| {
                                    this.state.pick_candidate(row, idx);
                                    cx.notify();
                                });
                            })
                            .child(
                                div()
                                    .w_full()
                                    .h(px(108.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(pal.bg_input))
                                    .overflow_hidden()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(if let Some(ri) = thumb {
                                        img(ri)
                                            .object_fit(gpui::ObjectFit::Contain)
                                            .w_full()
                                            .h_full()
                                            .into_any_element()
                                    } else {
                                        div()
                                            .text_xs()
                                            .text_color(rgb(pal.text_subtle))
                                            .child("候选")
                                            .into_any_element()
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(label),
                            ),
                    )
                })
                .collect()
        },
    )
    .flex_1()
    .w_full();
    div()
        .flex()
        .flex_col()
        .flex_1()
        .overflow_hidden()
        .child(header)
        .child(list)
        .into_any_element()
}
