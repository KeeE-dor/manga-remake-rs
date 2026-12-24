use crate::ui::theme::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, MouseButton};

pub fn ctrl_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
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

pub fn accent_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(rgb(pal.accent))
        .text_xs()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(rgb(pal.accent_text))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}

pub fn toggle_btn(
    pal: &ThemePalette,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    toggle_btn_dyn(pal, label.to_string(), active, on_click)
}

pub fn toggle_btn_dyn(
    pal: &ThemePalette,
    label: String,
    active: bool,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(rgb(if active { pal.accent } else { pal.bg_card }))
        .border_1()
        .border_color(rgb(if active { pal.accent } else { pal.border }))
        .text_xs()
        .text_color(rgb(if active {
            pal.accent_text
        } else {
            pal.text_main
        }))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}

pub fn stepper_control(
    pal: &ThemePalette,
    value_text: String,
    on_dec: impl Fn(&mut gpui::App) + 'static,
    on_inc: impl Fn(&mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .child(
            div()
                .px(px(9.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_panel))
                .border_1()
                .border_color(rgb(pal.border))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child("-")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| on_dec(cx)),
        )
        .child(
            div()
                .min_w(px(44.0))
                .flex()
                .justify_center()
                .text_xs()
                .font_family("Consolas")
                .text_color(rgb(pal.text_main))
                .child(value_text),
        )
        .child(
            div()
                .px(px(9.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_panel))
                .border_1()
                .border_color(rgb(pal.border))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child("+")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| on_inc(cx)),
        )
        .into_any_element()
}
