mod header;
mod row;

use crate::app::MangaRemakeApp;
use crate::state::{AppState, MatchFilter};
use crate::thumbs::ThumbCache;
use crate::views::render_vertical_scrollbar;
use crate::views::sidebar::ThemePalette;
use gpui::{
    div, prelude::*, px, rgb, AnyElement, Bounds, Entity, MouseButton, Pixels, SharedString,
    UniformListScrollHandle,
};
use header::{render_header_row, render_table_header, render_tools_bar};
use row::render_match_row;
use std::cell::Cell;
use std::rc::Rc;

pub(crate) fn visible_pairs(state: &AppState) -> Vec<usize> {
    let mut indices: Vec<_> = state
        .match_items
        .iter()
        .enumerate()
        .filter(|(idx, item)| match state.match_filter {
            MatchFilter::All => true,
            MatchFilter::Review => !state.excluded(item) && state.page_needs_review(*idx),
            MatchFilter::Excluded => state.excluded(item),
            MatchFilter::Matched => !state.excluded(item) && item.match_page.is_some(),
            MatchFilter::Unmatched => !state.excluded(item) && item.match_page.is_none(),
        })
        .map(|(idx, _)| idx)
        .collect();
    if state.sort_anomalies {
        indices.sort_by(|&a, &b| {
            let rev_a = state.page_needs_review(a);
            let rev_b = state.page_needs_review(b);
            let ord = rev_b
                .cmp(&rev_a)
                .then_with(|| {
                    let mae_a = state.page_alignment_metrics(a).map(|m| m.mae_after);
                    let mae_b = state.page_alignment_metrics(b).map(|m| m.mae_after);
                    match (mae_a, mae_b) {
                        (Some(x), Some(y)) => y.total_cmp(&x),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => std::cmp::Ordering::Equal,
                    }
                })
                .then_with(|| a.cmp(&b));
            if state.sort_desc {
                ord.reverse()
            } else {
                ord
            }
        });
    } else if state.sort_locked {
        indices.sort_by(|&a, &b| {
            let lock_a = state.match_items[a].is_locked();
            let lock_b = state.match_items[b].is_locked();
            let ord = lock_b.cmp(&lock_a).then_with(|| a.cmp(&b));
            if state.sort_desc {
                ord.reverse()
            } else {
                ord
            }
        });
    } else if let Some(desc) = state.sort_scores {
        indices.sort_by(|&a, &b| {
            match (
                state.match_items[a].similarity,
                state.match_items[b].similarity,
            ) {
                (Some(x), Some(y)) => {
                    if desc {
                        y.total_cmp(&x)
                    } else {
                        x.total_cmp(&y)
                    }
                }
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some(_), None) => std::cmp::Ordering::Less,
                _ => std::cmp::Ordering::Equal,
            }
        });
    } else if state.sort_desc {
        indices.reverse();
    }
    indices
}

pub fn render_match_list(
    state: &AppState,
    pal: &ThemePalette,
    _thumb_cache: &mut ThumbCache,
    scroll_handle: UniformListScrollHandle,
    scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    scrollbar_dragging: Rc<Cell<bool>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let total_count = state.match_items.len();
    let matched_count = state
        .match_items
        .iter()
        .filter(|i| i.match_page.is_some())
        .count();

    let has_items = !state.match_items.is_empty();
    let header_row = render_header_row(state, pal, entity.clone());
    let tools = render_tools_bar(state, pal, matched_count, total_count, entity.clone());
    let table_header = render_table_header(pal);

    let indices = visible_pairs(state);
    let list = if indices.is_empty() {
        None
    } else {
        let ent_list = entity.clone();
        let colors = pal.clone();
        let id = format!(
            "pairs-{}-{}-{:?}-{}-{:?}-{}",
            state.sort_anomalies,
            state.sort_locked,
            state.sort_scores,
            state.sort_desc,
            state.match_filter,
            state.large_pairs
        );
        let ent_sb = entity.clone();
        let list_el = gpui::uniform_list(SharedString::from(id), indices.len(), move |range, _, cx| {
            let app = ent_list.read(cx);
            let state = &app.state;
            let thumb_cache = &app.thumb_cache;
            let pal = &colors;
            range
                .filter_map(|pos| {
                    let idx = *indices.get(pos)?;
                    render_match_row(state, thumb_cache, pal, idx, ent_list.clone())
                })
                .collect()
        })
        .track_scroll(scroll_handle.clone())
        .flex_1()
        .h_full();
        let sb = render_vertical_scrollbar(
            scroll_handle,
            scrollbar_bounds,
            scrollbar_dragging,
            pal,
            ent_sb,
        );
        Some(
            div()
                .flex_1()
                .w_full()
                .overflow_hidden()
                .flex()
                .flex_row()
                .child(list_el)
                .child(sb)
                .into_any_element(),
        )
    };

    let empty_card = render_empty_state(state, pal, list.is_some(), entity.clone());
    let sort_dropdown = if has_items {
        render_sort_dropdown(state, pal, entity)
    } else {
        None
    };

    let table_card = div()
        .relative()
        .flex_1()
        .w_full()
        .bg(rgb(pal.bg_panel))
        .rounded(px(14.0))
        .flex()
        .flex_col()
        .overflow_hidden()
        .when(has_items, |el| el.child(tools).child(table_header))
        .child(list.unwrap_or(empty_card))
        .when_some(sort_dropdown, |el, menu| el.child(menu));

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .overflow_hidden()
        .child(header_row)
        .child(table_card)
        .into_any_element()
}

fn render_empty_state(
    state: &AppState,
    pal: &ThemePalette,
    has_list: bool,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    if !state.match_items.is_empty() && !has_list {
        return div()
            .p(px(24.))
            .text_color(rgb(pal.text_subtle))
            .child("当前筛选下没有页面")
            .into_any_element();
    }

    let ent_m = entity.clone();
    let ent_o = entity.clone();
    let ent_n = entity;

    div()
        .flex_1()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(12.0))
        .p(px(28.0))
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_main))
                .child("尚未加载匹配队列"),
        )
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child("在左下角选择底图与汉化文件夹后开始匹配"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .child(
                    div()
                        .px(px(18.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.accent))
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.accent_text))
                        .child("匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_m.update(cx, |this, cx| {
                                this.state.run_match_job();
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(16.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("按页数匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_o.update(cx, |this, cx| {
                                this.state.run_by_order_match_async();
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(16.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("按名字匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            ent_n.update(cx, |this, cx| {
                                this.state.run_by_name_match_async();
                                cx.notify();
                            });
                        }),
                ),
        )
        .into_any_element()
}

fn render_sort_dropdown(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> Option<AnyElement> {
    if !state.sort_menu_open {
        return None;
    }
    let sort_options: [(&str, u8); 4] = [
        ("按页数", 0),
        ("异常优先", 1),
        ("相似度", 2),
        ("锁定优先", 3),
    ];
    let active_mode: u8 = if state.sort_anomalies {
        1
    } else if state.sort_locked {
        3
    } else if state.sort_scores.is_some() {
        2
    } else {
        0
    };
    Some(
        div()
            .absolute()
            .top(px(38.0))
            .left(px(12.0))
            .w(px(108.0))
            .py(px(4.0))
            .rounded(px(8.0))
            .bg(rgb(pal.bg_card))
            .border_1()
            .border_color(rgb(pal.border))
            .shadow_md()
            .occlude()
            .flex()
            .flex_col()
            .children(sort_options.into_iter().map(|(label, mode)| {
                let is_active = active_mode == mode;
                let ent_opt = entity.clone();
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .cursor_pointer()
                    .bg(rgb(if is_active {
                        pal.accent
                    } else {
                        pal.bg_card
                    }))
                    .text_xs()
                    .text_color(rgb(if is_active {
                        pal.accent_text
                    } else {
                        pal.text_main
                    }))
                    .child(label)
                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                        ent_opt.update(cx, |this, cx| {
                            match mode {
                                0 => {
                                    this.state.sort_anomalies = false;
                                    this.state.sort_locked = false;
                                    this.state.sort_scores = None;
                                }
                                1 => {
                                    this.state.sort_anomalies = true;
                                    this.state.sort_locked = false;
                                    this.state.sort_scores = None;
                                }
                                3 => {
                                    this.state.sort_anomalies = false;
                                    this.state.sort_locked = true;
                                    this.state.sort_scores = None;
                                }
                                _ => {
                                    this.state.sort_anomalies = false;
                                    this.state.sort_locked = false;
                                    this.state.sort_scores = Some(this.state.sort_desc);
                                }
                            }
                            this.state.sort_menu_open = false;
                            cx.notify();
                        });
                    })
            }))
            .into_any_element(),
    )
}
