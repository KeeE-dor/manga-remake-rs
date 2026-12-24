use crate::state::{ActiveTab, AppState, DrawerMode, MatchFilter, ThemeMode};
use crate::thumbs::ThumbCache;
use crate::views::candidate_drawer::render_candidate_drawer;
use crate::views::match_list::render_match_list;
use crate::views::preview_modal::render_preview_modal;
use crate::views::sidebar::{palette_for, render_sidebar};
use gpui::{
    div, prelude::*, px, rgb, rgba, Bounds, Context, FocusHandle, KeyDownEvent, MouseButton,
    Pixels, Render, Window,
};
use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

pub struct MangaRemakeApp {
    pub state: AppState,
    pub thumb_cache: ThumbCache,
    pub editor_focus: FocusHandle,
    pub editor_canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
}

impl MangaRemakeApp {
    pub fn new(state: AppState, theme: ThemeMode, cx: &mut Context<Self>) -> Self {
        let mut app = Self {
            state,
            thumb_cache: ThumbCache::default(),
            editor_focus: cx.focus_handle(),
            editor_canvas_bounds: Rc::new(Cell::new(Bounds::default())),
        };
        app.state.theme = theme;

        cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(Duration::from_millis(50))
                .await;
            let ok = this.update(cx, |this, cx| {
                if this.poll_channels() {
                    cx.notify();
                }
            });
            if ok.is_err() {
                break;
            }
        })
        .detach();

        app
    }

    pub fn poll_channels(&mut self) -> bool {
        self.state.poll_channels() | self.thumb_cache.take_dirty()
    }

    pub fn save_config(&self) {
        self.state.save_settings();
    }

    pub fn set_tab(&mut self, tab: ActiveTab) {
        self.state.active_tab = tab;
        self.state.save_settings();
    }

    pub fn toggle_theme(&mut self) {
        self.state.theme = match self.state.theme {
            ThemeMode::Dark => ThemeMode::Light,
            ThemeMode::Light => ThemeMode::Dark,
        };
        self.state.save_settings();
    }
}

impl Render for MangaRemakeApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let pal = palette_for(self.state.theme);
        let entity = cx.entity();
        let theme_label = match self.state.theme {
            ThemeMode::Dark => "浅色",
            ThemeMode::Light => "深色",
        };

        let workspace_label = if self.state.config.match_to_dir.as_os_str().is_empty() {
            "未选工作区".to_string()
        } else {
            self.state
                .config
                .match_to_dir
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| self.state.config.match_to_dir.display().to_string())
        };

        let filters = [
            (MatchFilter::All, "全部"),
            (MatchFilter::Matched, "已匹配"),
            (MatchFilter::Unmatched, "未匹配"),
            (MatchFilter::Review, "待复核"),
            (MatchFilter::Excluded, "已排除"),
        ];

        let top_bar = div()
            .h(px(40.0))
            .w_full()
            .px(px(16.0))
            .bg(rgb(pal.bg_chrome))
            .border_b_1()
            .border_color(rgb(pal.border))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .w(px(6.0))
                            .h(px(6.0))
                            .rounded_full()
                            .bg(rgb(pal.accent_text_fg)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(pal.text_main))
                            .child("manga-remaker-ui"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(8.0))
                            .bg(rgb(pal.bg_panel))
                            .text_xs()
                            .text_color(rgb(pal.text_muted))
                            .child(workspace_label),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .p(px(2.0))
                            .rounded(px(8.0))
                            .bg(rgb(pal.bg_panel))
                            .children(filters.iter().map(|(f, label)| {
                                let active = self.state.match_filter == *f;
                                let target = *f;
                                let ent = entity.clone();
                                div()
                                    .px(px(8.0))
                                    .py(px(2.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .text_xs()
                                    .bg(if active {
                                        rgb(pal.bg_hover)
                                    } else {
                                        rgba(0x00000000)
                                    })
                                    .text_color(if active {
                                        rgb(pal.text_main)
                                    } else {
                                        rgb(pal.text_muted)
                                    })
                                    .child(*label)
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent.update(cx, |this, cx| {
                                            this.state.match_filter = target;
                                            this.state.show_all_matches =
                                                target != MatchFilter::Matched;
                                            cx.notify();
                                        });
                                    })
                            })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child({
                        let ent = entity.clone();
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_hover))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child(theme_label)
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent.update(cx, |this, cx| {
                                    this.toggle_theme();
                                    cx.notify();
                                });
                            })
                    })
                    .child({
                        let ent = entity.clone();
                        let open = self.state.drawer_open;
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_hover))
                            .text_xs()
                            .text_color(if open {
                                rgb(pal.accent_text_fg)
                            } else {
                                rgb(pal.text_main)
                            })
                            .child(if open { "收起检视" } else { "检视抽屉" })
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent.update(cx, |this, cx| {
                                    this.state.drawer_open = !this.state.drawer_open;
                                    this.save_config();
                                    cx.notify();
                                });
                            })
                    }),
            );

        let sidebar = render_sidebar(&self.state, &pal, entity.clone());
        let match_list =
            render_match_list(&self.state, &pal, &mut self.thumb_cache, entity.clone());

        let mut center_and_drawer = div()
            .flex_1()
            .h_full()
            .flex()
            .flex_row()
            .gap(px(16.0))
            .p(px(20.0))
            .bg(rgb(pal.bg_app))
            .overflow_hidden()
            .child(match_list);

        if self.state.drawer_open {
            let drawer =
                render_candidate_drawer(&self.state, &pal, &mut self.thumb_cache, entity.clone());
            center_and_drawer = center_and_drawer.child(drawer);
        }

        let workspace = div()
            .flex_1()
            .w_full()
            .flex()
            .flex_row()
            .overflow_hidden()
            .child(sidebar)
            .child(center_and_drawer);

        let ratio = if self.state.run_state.progress_total > 0 {
            (self.state.run_state.progress_done as f32 / self.state.run_state.progress_total as f32)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let out_mode_short = match self.state.effective_output() {
            manga_core::config::OutputMode::DirectImage => "直出图",
            manga_core::config::OutputMode::NativePsd => "原生 PSD",
            manga_core::config::OutputMode::LayeredFolder => "分层包",
            manga_core::config::OutputMode::PhotoshopCompat => "兼容 PS",
        };

        let status_bar = div()
            .h(px(32.0))
            .w_full()
            .px(px(16.0))
            .bg(rgb(pal.bg_chrome))
            .border_t_1()
            .border_color(rgb(pal.border))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(6.0))
                            .bg(if self.state.error_message.is_some()
                                || matches!(
                                    self.state.batch_lifecycle,
                                    manga_core::application::BatchLifecycleState::Failed
                                        | manga_core::application::BatchLifecycleState::PartialFailed
                                )
                            {
                                rgb(pal.heat_low_bg)
                            } else if self.state.run_state.is_running
                                || self.state.batch_lifecycle.is_active()
                            {
                                rgb(pal.heat_mid_bg)
                            } else {
                                rgb(pal.heat_high_bg)
                            })
                            .text_xs()
                            .text_color(if self.state.error_message.is_some()
                                || matches!(
                                    self.state.batch_lifecycle,
                                    manga_core::application::BatchLifecycleState::Failed
                                        | manga_core::application::BatchLifecycleState::PartialFailed
                                )
                            {
                                rgb(pal.heat_low_text)
                            } else if self.state.run_state.is_running
                                || self.state.batch_lifecycle.is_active()
                            {
                                rgb(pal.heat_mid_text)
                            } else {
                                rgb(pal.heat_high_text)
                            })
                            .child(
                                if self.state.batch_lifecycle
                                    != manga_core::application::BatchLifecycleState::Idle
                                {
                                    self.state.batch_lifecycle.label_zh()
                                } else if self.state.error_message.is_some() {
                                    "错误"
                                } else if self.state.run_state.is_running {
                                    "处理中"
                                } else {
                                    "就绪"
                                },
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("Consolas")
                            .text_color(rgb(pal.text_muted))
                            .child(if self.state.run_state.is_running {
                                format!(
                                    "{}/{} · {}",
                                    self.state.run_state.progress_done,
                                    self.state.run_state.progress_total,
                                    self.state.run_state.current_name
                                )
                            } else {
                                self.state
                                    .error_message
                                    .clone()
                                    .unwrap_or_else(|| self.state.status_message.clone())
                            }),
                    )
                    .when(self.state.run_state.is_running, |el| {
                        el.child(
                            div()
                                .w(px(120.0))
                                .h(px(4.0))
                                .rounded(px(2.0))
                                .bg(rgb(pal.bg_panel))
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .w(gpui::relative(ratio))
                                        .bg(rgb(pal.accent)),
                                ),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_family("Consolas")
                                    .text_color(rgb(pal.text_muted))
                                    .child(format!("{}", self.state.run_state.elapsed_ms)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(pal.text_subtle))
                                    .child(format!("ms · {out_mode_short}")),
                            ),
                    )
                    .when(
                        !self.state.run_state.is_running && self.state.failed_page_count() > 0,
                        |el| {
                            let ent = entity.clone();
                            let count = self.state.failed_page_count();
                            let force_no_mask = self.state.blank_patch();
                            el.child(
                                div()
                                    .px(px(8.0))
                                    .py(px(2.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(pal.heat_mid_bg))
                                    .text_xs()
                                    .text_color(rgb(pal.heat_mid_text))
                                    .child(format!("仅重试失败页 ({count})"))
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent.update(cx, |this, cx| {
                                            this.state.retry_failed_pages(force_no_mask);
                                            cx.notify();
                                        });
                                    }),
                            )
                        },
                    )
                    .when(
                        self.state.batch_lifecycle
                            == manga_core::application::BatchLifecycleState::Running,
                        |el| {
                            let ent = entity.clone();
                            el.child(
                                div()
                                    .px(px(8.0))
                                    .py(px(2.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(pal.bg_hover))
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .child("暂停")
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent.update(cx, |this, cx| {
                                            this.state.pause_batch_job();
                                            cx.notify();
                                        });
                                    }),
                            )
                        },
                    )
                    .when(
                        self.state.batch_lifecycle
                            == manga_core::application::BatchLifecycleState::Paused,
                        |el| {
                            let ent = entity.clone();
                            el.child(
                                div()
                                    .px(px(8.0))
                                    .py(px(2.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(pal.heat_high_bg))
                                    .text_xs()
                                    .text_color(rgb(pal.heat_high_text))
                                    .child("继续")
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent.update(cx, |this, cx| {
                                            this.state.resume_paused_job();
                                            cx.notify();
                                        });
                                    }),
                            )
                        },
                    )
                    .when(self.state.run_state.is_running, |el| {
                        let ent = entity.clone();
                        el.child(
                            div()
                                .px(px(8.0))
                                .py(px(2.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(pal.heat_low_bg))
                                .text_xs()
                                .text_color(rgb(pal.heat_low_text))
                                .child("停止")
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    let _ = ent.update(cx, |this, cx| {
                                        this.state.cancel_active_job();
                                        cx.notify();
                                    });
                                }),
                        )
                    }),
            );

        let mut root = div()
            .relative()
            .size_full()
            .font_family("Microsoft YaHei UI")
            .flex()
            .flex_col()
            .bg(rgb(pal.bg_app))
            .child(top_bar)
            .child(workspace)
            .child(status_bar);

        if let Some(modal) = render_preview_modal(
            &self.state,
            &pal,
            &mut self.thumb_cache,
            self.editor_focus.clone(),
            self.editor_canvas_bounds.clone(),
            entity,
        ) {
            if !self.editor_focus.is_focused(_window) {
                _window.focus(&self.editor_focus);
            }
            root = root.child(modal);
        }

        root
    }
}

pub fn handle_editor_key_down(
    app: &mut MangaRemakeApp,
    ev: &KeyDownEvent,
    cx: &mut Context<MangaRemakeApp>,
) {
    if !app.state.preview_open {
        return;
    }
    let key = ev.keystroke.key.as_str();
    let ctrl = ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform;
    match key {
        "[" => {
            app.state.editor_adjust_brush(-4);
            cx.notify();
        }
        "]" => {
            app.state.editor_adjust_brush(4);
            cx.notify();
        }
        "z" | "Z" if ctrl => {
            if app.state.editor_undo() {
                cx.notify();
            }
        }
        "\\" => {
            app.state.show_mask_overlay = !app.state.show_mask_overlay;
            cx.notify();
        }
        "r" | "R" if !ctrl => {
            app.state.show_issue_overlay = !app.state.show_issue_overlay;
            cx.notify();
        }
        "v" | "V" if !ctrl => {
            app.state.compare_raw_only = !app.state.compare_raw_only;
            cx.notify();
        }
        "escape" => {
            app.state.close_editor();
            cx.notify();
        }
        _ => {}
    }
}

pub fn set_drawer_mode(app: &mut MangaRemakeApp, mode: DrawerMode) {
    app.state.drawer_mode = mode;
    app.state.drawer_open = true;
}
