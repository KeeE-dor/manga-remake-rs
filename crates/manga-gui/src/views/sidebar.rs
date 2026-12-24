use crate::app::MangaRemakeApp;
use crate::state::{ActiveTab, AppState};
use crate::ui::anim::UiAnimations;
pub use crate::ui::theme::{palette_for, ThemePalette};
use gpui::{div, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton, SharedString};

pub fn render_sidebar(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let nav_items = [
        (ActiveTab::Remake, "重嵌"),
        (ActiveTab::Editor, "编辑"),
        (ActiveTab::Settings, "设置"),
    ];

    // Row height = 36px, gap = 8px -> stride = 44px.
    // Spring-animated pill stretches subtly while sliding fast ("Q弹" feel).
    let item_h = 36.0;
    let stride = 44.0;
    let pos = anim.sidebar_tab.pos;
    let stretch = anim.sidebar_tab.stretch(1.8, 12.0);
    let pill_top = pos * stride - stretch * 0.5;
    let pill_h = item_h + stretch;
    let bar_h = 16.0 + stretch * 0.7;

    let sliding_pill = div()
        .absolute()
        .left_0()
        .right_0()
        .top(px(pill_top))
        .h(px(pill_h))
        .rounded(px(8.0))
        .bg(rgb(pal.bg_hover))
        .flex()
        .items_center()
        .px(px(8.0))
        .child(
            div()
                .w(px(3.0))
                .h(px(bar_h))
                .rounded(px(2.0))
                .bg(rgb(pal.accent)),
        );

    let nav_list = div()
        .relative()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .child(sliding_pill)
        .children(nav_items.iter().map(|(tab, label)| {
            let active = state.active_tab == *tab;
            let t = *tab;
            let ent = entity.clone();
            div()
                .relative()
                .h(px(item_h))
                .px(px(8.0))
                .rounded(px(8.0))
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .bg(rgba(0x00000000))
                .child(div().w(px(3.0)).h(px(16.0)))
                .child(
                    div()
                        .text_xs()
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if active {
                            rgb(pal.accent_text_fg)
                        } else {
                            rgb(pal.text_muted)
                        })
                        .child(*label),
                )
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.set_tab(t);
                        this.kick_anim(cx);
                        cx.notify();
                    });
                })
        }));

    let raw_label: SharedString = if state.config.match_to_dir.as_os_str().is_empty() {
        "选底图".into()
    } else {
        state
            .config
            .match_to_dir
            .file_name()
            .map(|n| format!("底图: {}", n.to_string_lossy()))
            .unwrap_or_else(|| "选底图".to_string())
            .into()
    };

    let top_label: SharedString = if state.config.match_from_dir.as_os_str().is_empty() {
        "选汉化".into()
    } else {
        state
            .config
            .match_from_dir
            .file_name()
            .map(|n| format!("汉化: {}", n.to_string_lossy()))
            .unwrap_or_else(|| "选汉化".to_string())
            .into()
    };

    let footer = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .pt(px(16.0))
        .border_t_1()
        .border_color(rgb(pal.border))
        .child({
            let ent = entity.clone();
            div()
                .px(px(8.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_hover))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .overflow_hidden()
                .child(raw_label)
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.pick_folder_for_raw();
                        cx.notify();
                    });
                })
        })
        .child({
            let ent = entity.clone();
            div()
                .px(px(8.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_hover))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .overflow_hidden()
                .child(top_label)
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.pick_folder_for_top();
                        cx.notify();
                    });
                })
        });

    div()
        .w(px(176.0))
        .h_full()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .justify_between()
        .p(px(16.0))
        .bg(rgb(pal.bg_chrome))
        .border_r_1()
        .border_color(rgb(pal.border))
        .child(nav_list)
        .child(footer)
        .into_any_element()
}
