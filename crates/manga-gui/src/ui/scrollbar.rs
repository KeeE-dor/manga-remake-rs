use crate::app::MangaRemakeApp;
use crate::ui::theme::ThemePalette;
use gpui::{
    canvas, div, point, prelude::*, px, rgb, AnyElement, Bounds, Entity, MouseButton,
    MouseDownEvent, Pixels, UniformListScrollHandle,
};
use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

const DRAG_NOTIFY_INTERVAL: Duration = Duration::from_millis(16);

#[cfg(target_os = "windows")]
mod win_capture {
    #[link(name = "user32")]
    extern "system" {
        fn GetActiveWindow() -> *mut std::ffi::c_void;
        fn SetCapture(hwnd: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn ReleaseCapture() -> i32;
    }

    pub fn capture() {
        unsafe {
            let hwnd = GetActiveWindow();
            if !hwnd.is_null() {
                SetCapture(hwnd);
            }
        }
    }

    pub fn release() {
        unsafe {
            ReleaseCapture();
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win_capture {
    pub fn capture() {}
    pub fn release() {}
}

thread_local! {
    static LAST_DRAG_NOTIFY: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Computes and applies the vertical scroll offset from a pointer Y position on the track.
/// Returns `true` when the offset actually changed by at least 1 logical pixel.
fn scroll_to_y(y: Pixels, b: Bounds<Pixels>, handle: &gpui::ScrollHandle) -> bool {
    let th = f32::from(b.size.height);
    let my = f32::from(handle.max_offset().height);
    if th <= 1.0 || my <= 1.0 {
        return false;
    }
    let cur_thumb_h = ((th / (th + my)) * th).clamp(64.0, th);
    let usable = (th - cur_thumb_h).max(1.0);
    let rel = (f32::from(y) - f32::from(b.origin.y) - cur_thumb_h * 0.5) / usable;
    let ratio = rel.clamp(0.0, 1.0);
    let new_y = -ratio * my;
    let old_y = f32::from(handle.offset().y);
    if (new_y - old_y).abs() < 1.0 {
        return false;
    }
    handle.set_offset(point(px(0.0), px(new_y)));
    true
}

/// Handles a window-level mouse move while dragging a vertical scrollbar,
/// tracking only the pointer Y coordinate regardless of horizontal X position.
/// Returns `true` if the UI should notify/repaint.
pub fn handle_scrollbar_drag_move(
    y: Pixels,
    pressed_button: Option<MouseButton>,
    bounds: Bounds<Pixels>,
    dragging: &Cell<bool>,
    scroll_handle: &UniformListScrollHandle,
) -> bool {
    if !dragging.get() {
        return false;
    }
    if pressed_button != Some(MouseButton::Left) {
        return end_scrollbar_drag(dragging);
    }
    let now = Instant::now();
    let ready = LAST_DRAG_NOTIFY.with(|cell| match cell.get() {
        Some(prev) => now.duration_since(prev) >= DRAG_NOTIFY_INTERVAL,
        None => true,
    });
    if !ready {
        return false;
    }
    let base = scroll_handle.0.borrow().base_handle.clone();
    if scroll_to_y(y, bounds, &base) {
        LAST_DRAG_NOTIFY.with(|cell| cell.set(Some(now)));
        return true;
    }
    false
}

/// Ends an active scrollbar drag. Returns `true` if it was dragging.
pub fn end_scrollbar_drag(dragging: &Cell<bool>) -> bool {
    if dragging.replace(false) {
        LAST_DRAG_NOTIFY.with(|cell| cell.set(None));
        win_capture::release();
        true
    } else {
        false
    }
}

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
    let is_dragging = dragging.get();

    let thumb_h = if scrollable {
        ((track_h / (track_h + max_y)) * track_h).clamp(64.0, track_h)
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
    let tb_down = track_bounds;
    let drag_down = dragging;
    let base_down = base;
    let ent_down = entity;
    let thumb_color = if is_dragging {
        pal.text_main
    } else {
        pal.text_muted
    };

    div()
        .relative()
        .w(px(16.0))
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
                    .left(px(3.0))
                    .top(px(thumb_top))
                    .w(px(10.0))
                    .h(px(thumb_h))
                    .rounded(px(5.0))
                    .bg(rgb(thumb_color)),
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
            win_capture::capture();
            LAST_DRAG_NOTIFY.with(|cell| cell.set(Some(Instant::now())));
            scroll_to_y(ev.position.y, tb_down.get(), &base_down);
            ent_down.update(cx, |_this, cx| cx.notify());
        })
        .into_any_element()
}
