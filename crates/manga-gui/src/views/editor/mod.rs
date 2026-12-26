mod canvas;
mod queue;
mod toolbar;

pub(crate) use toolbar::{end_editor_slider_drag, handle_editor_slider_drag_move};

use crate::app::{handle_editor_key_down, MangaRemakeApp};
use crate::editor::EditorViewMode;
use crate::state::AppState;
use crate::ui::theme::ThemePalette;
use gpui::{
    div, prelude::*, px, rgb, AnyElement, Bounds, Entity, FocusHandle, Pixels,
    UniformListScrollHandle,
};
use std::cell::Cell;
use std::rc::Rc;

#[allow(clippy::too_many_arguments)]
pub fn render_editor_view(
    state: &AppState,
    pal: &ThemePalette,
    editor_focus: FocusHandle,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    left_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    right_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    brush_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    hardness_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    opacity_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    queue_scroll: UniformListScrollHandle,
    queue_scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    queue_scrollbar_dragging: Rc<Cell<bool>>,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let editable_rows = state.editable_rows();
    let queue_total = editable_rows.len();

    let right_queue = queue::render_editor_queue(
        state,
        editable_rows.clone(),
        pal,
        queue_scroll,
        queue_scrollbar_bounds,
        queue_scrollbar_dragging,
        entity.clone(),
    );

    let ent_key = entity.clone();
    let Some(preview) = state.preview.as_ref() else {
        let placeholder = div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(8.0))
            .bg(rgb(pal.bg_panel))
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(pal.text_main))
                    .child(if state.editor_queue_loading {
                        "正在后台加载目录与工程...".to_string()
                    } else if state.preview_loading {
                        if !state.batch_lifecycle.is_active() && !state.run_state.current_name.is_empty() {
                            format!("加载中：{} ...", state.run_state.current_name)
                        } else {
                            "加载中...".to_string()
                        }
                    } else if queue_total > 0 {
                        "待重嵌".to_string()
                    } else {
                        "暂无可编辑页面".to_string()
                    }),
            )
            .when(!state.preview_loading, |el| {
                el.child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_muted))
                        .child(if state.editor_queue_loading {
                            "加载完成后将自动呈现，期间可自由切换页面"
                        } else if queue_total > 0 {
                            "该页尚未重嵌，可点击下方按钮重嵌当前页或在「重嵌」页批量重制"
                        } else {
                            "在左下角选择底图与汉化文件夹即可开始编辑"
                        }),
                )
            })
            .when(
                !state.editor_queue_loading && queue_total > 0 && state.editor_active_row().is_some(),
                |el| {
                    let can_remake = state.can_remake_current_editor_page();
                    let label = if state.is_remaking_current_editor_page() {
                        "重嵌中..."
                    } else {
                        "重嵌当前页"
                    };
                    let ent_remake = entity.clone();
                    let mut btn = div()
                        .mt(px(4.0))
                        .px(px(12.0))
                        .py(px(6.0))
                        .rounded(px(6.0))
                        .bg(rgb(pal.bg_card))
                        .border_1()
                        .border_color(rgb(pal.border))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child(label);
                    if can_remake {
                        btn = btn.cursor_pointer().on_mouse_down(
                            gpui::MouseButton::Left,
                            move |_ev, _win, cx| {
                                ent_remake.update(cx, |this, cx| {
                                    this.state.remake_current_editor_page();
                                    cx.notify();
                                });
                            },
                        );
                    } else {
                        btn = btn.opacity(0.45);
                    }
                    el.child(btn)
                },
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
            .track_focus(&editor_focus)
            .on_key_down(move |ev, win, cx| {
                ent_key.update(cx, |this, cx| {
                    handle_editor_key_down(this, ev, win, cx);
                });
            })
            .child(placeholder)
            .child(right_queue)
            .into_any_element();
    };

    let editor = preview.editor.as_ref();
    let dual_mode = state.editor_view_mode == EditorViewMode::SideBySide;
    let cur_row_idx = editor.map(|e| e.row_idx);
    let cur_pos_in_queue = cur_row_idx
        .and_then(|r| editable_rows.iter().position(|&x| x == r))
        .unwrap_or(0);

    let top_bar = toolbar::render_editor_toolbar(
        state,
        preview,
        pal,
        dual_mode,
        queue_total,
        cur_pos_in_queue,
        brush_slider_bounds,
        hardness_slider_bounds,
        opacity_slider_bounds,
        entity.clone(),
    );

    let center_stage = canvas::render_editor_canvas(
        state,
        preview,
        pal,
        dual_mode,
        canvas_bounds,
        left_viewport_bounds,
        right_viewport_bounds,
        entity,
    );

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
        .on_key_down(move |ev, win, cx| {
            ent_key.update(cx, |this, cx| {
                handle_editor_key_down(this, ev, win, cx);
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
