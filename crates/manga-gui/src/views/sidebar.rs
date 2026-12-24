use crate::app::MangaRemakeApp;
use crate::state::{ActiveTab, AppState, ThemeMode};
use gpui::{div, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton, SharedString};

#[derive(Clone)]
pub struct ThemePalette {
    pub bg_chrome: u32,
    pub bg_app: u32,
    pub bg_panel: u32,
    pub bg_card: u32,
    pub bg_hover: u32,
    pub bg_input: u32,
    pub border: u32,
    pub border_row: u32,
    pub text_main: u32,
    pub text_muted: u32,
    pub text_subtle: u32,
    pub accent: u32,
    pub accent_text: u32,
    pub accent_text_fg: u32,
    pub heat_high_bg: u32,
    pub heat_high_text: u32,
    pub heat_mid_bg: u32,
    pub heat_mid_text: u32,
    pub heat_low_bg: u32,
    pub heat_low_text: u32,
}

pub fn palette_for(mode: ThemeMode) -> ThemePalette {
    match mode {
        ThemeMode::Dark => ThemePalette {
            bg_chrome: 0x0f0f10,
            bg_app: 0x0f0f10,
            bg_panel: 0x171719,
            bg_card: 0x171719,
            bg_hover: 0x222225,
            bg_input: 0x222225,
            border: 0x242428,
            border_row: 0x242428,
            text_main: 0xfafafa,
            text_muted: 0xa1a1aa,
            text_subtle: 0x71717a,
            accent: 0x3b82f6,
            accent_text: 0xffffff,
            accent_text_fg: 0x60a5fa,
            heat_high_bg: 0x162922,
            heat_high_text: 0x6ee7b7,
            heat_mid_bg: 0x2b2316,
            heat_mid_text: 0xfcd34d,
            heat_low_bg: 0x2c1a1d,
            heat_low_text: 0xfda4af,
        },
        ThemeMode::Light => ThemePalette {
            bg_chrome: 0xf5f5f7,
            bg_app: 0xf5f5f7,
            bg_panel: 0xffffff,
            bg_card: 0xffffff,
            bg_hover: 0xefeff1,
            bg_input: 0xefeff1,
            border: 0xe5e7eb,
            border_row: 0xe5e7eb,
            text_main: 0x111827,
            text_muted: 0x4b5563,
            text_subtle: 0x8e95a2,
            accent: 0x3b82f6,
            accent_text: 0xffffff,
            accent_text_fg: 0x2563eb,
            heat_high_bg: 0x162922,
            heat_high_text: 0x6ee7b7,
            heat_mid_bg: 0x2b2316,
            heat_mid_text: 0xfcd34d,
            heat_low_bg: 0x2c1a1d,
            heat_low_text: 0xfda4af,
        },
    }
}

pub fn render_sidebar(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let nav_items = [
        (ActiveTab::Match, "匹配"),
        (ActiveTab::AutoRemake, "重制"),
        (ActiveTab::PatchMask, "贴图"),
        (ActiveTab::BatchRename, "命名"),
    ];

    let nav_list = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .children(nav_items.iter().map(|(tab, label)| {
            let active = state.active_tab == *tab;
            let t = *tab;
            let ent = entity.clone();
            div()
                .h(px(36.0))
                .px(px(8.0))
                .rounded(px(8.0))
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .bg(if active {
                    rgb(pal.bg_hover)
                } else {
                    rgba(0x00000000)
                })
                .child(
                    div()
                        .w(px(3.0))
                        .h(px(16.0))
                        .rounded(px(2.0))
                        .bg(if active {
                            rgb(pal.accent)
                        } else {
                            rgba(0x00000000)
                        }),
                )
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
        })
        .child({
            let ent = entity.clone();
            let gpu = state.config.use_gpu_directml;
            div()
                .px(px(8.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_hover))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .w(px(6.0))
                                .h(px(6.0))
                                .rounded_full()
                                .bg(if gpu {
                                    rgb(pal.accent)
                                } else {
                                    rgb(pal.text_subtle)
                                }),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(if gpu { "DirectML" } else { "CPU" }),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_muted))
                        .child("切换"),
                )
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.config.use_gpu_directml = !this.state.config.use_gpu_directml;
                        this.save_config();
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
