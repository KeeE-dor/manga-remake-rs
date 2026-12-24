use crate::app::MangaRemakeApp;
use crate::state::{AppState, SettingsSection};
use crate::views::candidate_drawer::render_params_panel;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity, MouseButton};

pub fn render_settings_view(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let tabs = [
        (SettingsSection::Models, "模型与设备状态"),
        (SettingsSection::Match, "目录与匹配"),
        (SettingsSection::AlignSegment, "对齐与分割"),
        (SettingsSection::Enhance, "校色与增强"),
        (SettingsSection::ExportRename, "导出与命名"),
    ];

    let header = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .text_xl()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(rgb(pal.text_main))
                .child("设置"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .children(tabs.iter().map(|&(sec, label)| {
                    let active = state.settings_section == sec;
                    let ent = entity.clone();
                    div()
                        .px(px(14.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(if active { pal.accent } else { pal.bg_card }))
                        .border_1()
                        .border_color(rgb(if active { pal.accent } else { pal.border }))
                        .text_xs()
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(rgb(if active {
                            pal.accent_text
                        } else {
                            pal.text_main
                        }))
                        .child(label)
                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                            let _ = ent.update(cx, |this, cx| {
                                this.state.settings_section = sec;
                                cx.notify();
                            });
                        })
                })),
        );

    let body = div()
        .flex_1()
        .w_full()
        .max_w(px(780.0))
        .bg(rgb(pal.bg_card))
        .rounded(px(14.0))
        .border_1()
        .border_color(rgb(pal.border))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(render_params_panel(state, pal, entity));

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap(px(14.0))
        .overflow_hidden()
        .child(header)
        .child(body)
        .into_any_element()
}
