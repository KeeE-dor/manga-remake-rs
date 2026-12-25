use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::ui::scrollbar::render_vertical_scrollbar;
use crate::ui::theme::ThemePalette;
use gpui::{
    div, img, prelude::*, px, rgb, AnyElement, Bounds, Entity, MouseButton, Pixels, SharedString,
    UniformListScrollHandle,
};
use std::cell::Cell;
use std::rc::Rc;

pub(super) fn render_editor_queue(
    state: &AppState,
    queue_rows: Vec<usize>,
    pal: &ThemePalette,
    queue_scroll: UniformListScrollHandle,
    queue_scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    queue_scrollbar_dragging: Rc<Cell<bool>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let queue_total = queue_rows.len();
    let colors_q = pal.clone();
    let ent_q = entity.clone();
    let sort_anomalies = state.editor_sort_anomalies;
    let sort_desc = state.editor_sort_desc;
    let sort_menu_open = state.editor_sort_menu_open;
    let sort_label = if sort_anomalies { "异常优先" } else { "按页数" };
    let ent_sort_toggle = entity.clone();
    let ent_sort_dir = entity.clone();

    let sort_dropdown = if sort_menu_open {
        let sort_options = [("按页数", false), ("异常优先", true)];
        Some(
            div()
                .absolute()
                .top(px(68.0))
                .left(px(10.0))
                .w(px(116.0))
                .py(px(4.0))
                .rounded(px(8.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .shadow_md()
                .occlude()
                .flex()
                .flex_col()
                .children(sort_options.into_iter().map(|(label, anomalies)| {
                    let is_active = sort_anomalies == anomalies;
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
                            let _ = ent_opt.update(cx, |this, cx| {
                                this.state.editor_sort_anomalies = anomalies;
                                this.state.editor_sort_menu_open = false;
                                if anomalies {
                                    this.state.trigger_editor_anomaly_scan(false);
                                }
                                cx.notify();
                            });
                        })
                })),
        )
    } else {
        None
    };

    div()
        .relative()
        .w(px(256.0))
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
                .py(px(8.0))
                .border_b_1()
                .border_color(rgb(pal.border))
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.text_main))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .child(format!("页面 ({queue_total})"))
                        .when(state.editor_anomaly_scanning, |el| {
                            el.child(
                                div()
                                    .font_weight(gpui::FontWeight::NORMAL)
                                    .text_color(rgb(pal.text_subtle))
                                    .child("扫描异常中…"),
                            )
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .w(px(116.0))
                                .cursor_pointer()
                                .px(px(8.0))
                                .py(px(4.0))
                                .rounded(px(6.0))
                                .bg(rgb(pal.bg_panel))
                                .border_1()
                                .border_color(rgb(if sort_menu_open {
                                    pal.accent
                                } else {
                                    pal.border
                                }))
                                .flex()
                                .flex_row()
                                .items_center()
                                .justify_between()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(sort_label)
                                .child(
                                    div()
                                        .text_color(rgb(pal.text_subtle))
                                        .child(if sort_menu_open { "▴" } else { "▾" }),
                                )
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    let _ = ent_sort_toggle.update(cx, |this, cx| {
                                        this.state.editor_sort_menu_open =
                                            !this.state.editor_sort_menu_open;
                                        cx.notify();
                                    });
                                }),
                        )
                        .child(
                            div()
                                .cursor_pointer()
                                .px(px(8.0))
                                .py(px(4.0))
                                .rounded(px(6.0))
                                .bg(rgb(pal.bg_panel))
                                .border_1()
                                .border_color(rgb(pal.border))
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(if sort_desc { "倒序 ↓" } else { "正序 ↑" })
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    let _ = ent_sort_dir.update(cx, |this, cx| {
                                        this.state.editor_sort_desc = !this.state.editor_sort_desc;
                                        cx.notify();
                                    });
                                }),
                        ),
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
                .child(if state.editor_queue_loading {
                    "后台加载中..."
                } else {
                    "暂无页面"
                })
                .into_any_element()
        } else {
            let drag_flag = queue_scrollbar_dragging.clone();
            let issue_len = state.editor_issue_pixels.len();
            let scanning = state.editor_anomaly_scanning;
            let list_id = format!("editor-page-queue-{sort_anomalies}-{sort_desc}-{issue_len}-{scanning}");
            let list_el = gpui::uniform_list(
                SharedString::from(list_id),
                queue_rows.len(),
                move |range, _win, cx| {
                    let app = ent_q.read(cx);
                    let st = &app.state;
                    let pal = &colors_q;
                    let tc = &app.thumb_cache;
                    let is_dragging = drag_flag.get();
                    let active_row = st.selected_row.or_else(|| {
                        st.preview
                            .as_ref()
                            .and_then(|p| p.editor.as_ref().map(|e| e.row_idx))
                    });
                    let loaded_dirty_row = st
                        .preview
                        .as_ref()
                        .and_then(|p| p.editor.as_ref())
                        .filter(|e| e.dirty)
                        .map(|e| e.row_idx);
                    range
                        .filter_map(|pos| {
                            let row_idx = *queue_rows.get(pos)?;
                            let item = st.match_items.get(row_idx)?;
                            let is_current = active_row == Some(row_idx);
                            let is_saved = st.editor_row_has_saved_project(row_idx);
                            let has_issue = st.editor_row_issue_pixels(row_idx) > 0;
                            let (badge, badge_bg, badge_fg) = if loaded_dirty_row == Some(row_idx) {
                                ("未保存", pal.heat_mid_bg, pal.heat_mid_text)
                            } else if is_current {
                                ("当前", pal.accent, pal.accent_text)
                            } else if is_saved {
                                ("已保存", pal.heat_high_bg, pal.heat_high_text)
                            } else {
                                ("待修补", pal.bg_panel, pal.text_subtle)
                            };
                            let thumb = if is_dragging {
                                tc.get(&crate::thumbs::ThumbKey::from_page(&item.raw_page))
                            } else {
                                tc.request(&item.raw_page)
                            };
                            let ent_click = ent_q.clone();
                            Some(
                                div()
                                    .h(px(88.0))
                                    .px(px(10.0))
                                    .py(px(6.0))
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
                                    .gap(px(10.0))
                                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                        let _ = ent_click.update(cx, |this, cx| {
                                            let auto_save = this.state.editor_auto_save_on_switch;
                                            this.state.editor_navigate_to(row_idx, auto_save);
                                            cx.notify();
                                        });
                                    })
                                    .child(
                                        div()
                                            .w(px(56.0))
                                            .h(px(74.0))
                                            .flex_shrink_0()
                                            .rounded(px(5.0))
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
                                            .min_w_0()
                                            .overflow_hidden()
                                            .flex()
                                            .flex_col()
                                            .gap(px(5.0))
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
                                                    .flex()
                                                    .flex_row()
                                                    .items_center()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .px(px(6.0))
                                                    .py(px(1.0))
                                                    .rounded(px(4.0))
                                                    .bg(rgb(badge_bg))
                                                    .text_xs()
                                                    .text_color(rgb(badge_fg))
                                                    .child(badge)
                                                    )
                                                    .when(has_issue, |el| {
                                                        el.child(
                                                            div()
                                                                .px(px(6.0))
                                                                .py(px(1.0))
                                                                .rounded(px(4.0))
                                                                .bg(rgb(pal.heat_low_bg))
                                                                .text_xs()
                                                                .text_color(rgb(pal.heat_low_text))
                                                                .child("异常"),
                                                        )
                                                    }),
                                            ),
                                    ),
                            )
                        })
                        .collect()
                },
            )
            .track_scroll(queue_scroll.clone())
            .flex_1()
            .h_full();
            let sb = render_vertical_scrollbar(
                queue_scroll,
                queue_scrollbar_bounds,
                queue_scrollbar_dragging,
                pal,
                entity,
            );
            div()
                .flex_1()
                .w_full()
                .overflow_hidden()
                .flex()
                .flex_row()
                .child(list_el)
                .child(sb)
                .into_any_element()
        })
        .when_some(sort_dropdown, |el, menu| el.child(gpui::deferred(menu).with_priority(1)))
        .into_any_element()
}
