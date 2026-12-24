use crate::app::MangaRemakeApp;
use crate::state::AppState;
use crate::views::candidate_drawer::render_params_panel;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity};

pub fn render_settings_view(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let header = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_xl()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(pal.text_main))
                        .child("设置"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_muted))
                        .child("模型状态、匹配、对齐与分割、校色增强、导出与批量命名参数（修改后自动保存生效）"),
                ),
        );

    let body = div()
        .flex_1()
        .w_full()
        .max_w(px(860.0))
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
