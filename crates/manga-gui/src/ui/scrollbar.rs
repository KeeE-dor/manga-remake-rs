use crate::app::MangaRemakeApp;
use crate::ui::theme::ThemePalette;
use gpui::{
    canvas, div, point, prelude::*, px, rgb, AnyElement, Bounds, Entity, MouseButton,
    MouseDownEvent, MouseMoveEvent, Pixels, UniformListScrollHandle,
};
use std::cell::Cell;
use std::rc::Rc;

/// Reusable clickable & draggable vertical scrollbar for any `uniform_list`.
pub fn render_vertical_scrollbar(
    scroll_handle: UniformListScrollHandle,
    track_bounds: Rc<Cell<Bounds<Pixels>>>,
    dragging: Rc<Cell<bool>>,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let base = scroll_handle.0.borrow().base_handle.clone();
    let max_y = f32::from(base.max_offset().height);
    let cur_y = (-f32::from(base.offset().y)).clamp(0.0, max_y.max(0.0));
    let track_h = f32::from(track_bounds.get().size.height).max(1.0);
    let scrollable = max_y > 1.0;

    let thumb_h = if scrollable {
        ((track_h / (track_h + max_y)) * track_h).clamp(28.0, track_h)
    } else {
        track_h
    };
    let scroll_ratio = if scrollable {
        (cur_y / max_y).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let thumb_top = scroll_ratio * (track_h - thumb_h).max(0.0);

    let tb_prepaint = track_bounds.clone();
    let tb_down = track_bounds.clone();
    let tb_move = track_bounds;
    let drag_down = dragging.clone();
    let drag_move = dragging.clone();
    let drag_up = dragging.clone();
    let drag_up_out = dragging;
    let base_down = base.clone();
    let base_move = base;
    let ent_down = entity.clone();
    let ent_move = entity;

    let scroll_to_y = move |y: Pixels, b: Bounds<Pixels>, handle: &gpui::ScrollHandle| {
        let th = f32::from(b.size.height);
        let my = f32::from(handle.max_offset().height);
        if th <= 1.0 || my <= 1.0 {
            return;
        }
        let cur_thumb_h = ((th / (th + my)) * th).clamp(28.0, th);
        let usable = (th - cur_thumb_h).max(1.0);
        let rel = (f32::from(y) - f32::from(b.origin.y) - cur_thumb_h * 0.5) / usable;
        let ratio = rel.clamp(0.0, 1.0);
        handle.set_offset(point(px(0.0), px(-ratio * my)));
    };

    div()
        .relative()
        .w(px(10.0))
        .h_full()
        .flex_shrink_0()
        .bg(rgb(pal.bg_chrome))
        .border_l_1()
        .border_color(rgb(pal.border))
        .cursor_pointer()
        .when(scrollable, |el| {
            el.child(
                div()
                    .absolute()
                    .left(px(2.0))
                    .top(px(thumb_top))
                    .w(px(6.0))
                    .h(px(thumb_h))
                    .rounded(px(3.0))
                    .bg(rgb(pal.text_subtle)),
            )
        })
        .child(
            canvas(
                move |bounds, _win, _cx| {
                    tb_prepaint.set(bounds);
                },
                |_bounds, _state, _win, _cx| {},
            )
            .absolute()
            .inset_0(),
        )
        .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, _win, cx| {
            drag_down.set(true);
            scroll_to_y(ev.position.y, tb_down.get(), &base_down);
            let _ = ent_down.update(cx, |_this, cx| cx.notify());
        })
        .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
            if drag_move.get() {
                if ev.pressed_button != Some(MouseButton::Left) {
                    drag_move.set(false);
                    return;
                }
                scroll_to_y(ev.position.y, tb_move.get(), &base_move);
                let _ = ent_move.update(cx, |_this, cx| cx.notify());
            }
        })
        .on_mouse_up(MouseButton::Left, move |_ev, _win, _cx| {
            drag_up.set(false);
        })
        .on_mouse_up_out(MouseButton::Left, move |_ev, _win, _cx| {
            drag_up_out.set(false);
        })
        .into_any_element()
}
