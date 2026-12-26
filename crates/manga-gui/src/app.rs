use crate::state::{ActiveTab, AppState, SettingsSection, ThemeMode};
use crate::thumbs::ThumbCache;
use crate::ui::anim::UiAnimations;
use crate::views::candidate_drawer::render_candidate_drawer;
use crate::views::editor::{
    end_editor_slider_drag, handle_editor_slider_drag_move, render_editor_view,
};
use crate::views::match_list::render_match_list;
use crate::views::settings_view::render_settings_view;
use crate::ui::scrollbar::{end_scrollbar_drag, handle_scrollbar_drag_move};
use crate::views::sidebar::{palette_for, render_sidebar};
use gpui::{
    canvas, div, prelude::*, px, rgb, Bounds, Context, DispatchPhase, FocusHandle, KeyDownEvent,
    MouseButton, MouseMoveEvent, MouseUpEvent, Pixels, Render, UniformListScrollHandle, Window,
};
use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

pub struct MangaRemakeApp {
    pub state: AppState,
    pub thumb_cache: ThumbCache,
    pub last_thumb_folder_key: (PathBuf, PathBuf),
    pub editor_focus: FocusHandle,
    pub editor_needs_focus: bool,
    pub editor_canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub editor_left_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub editor_right_viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub brush_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub hardness_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub opacity_slider_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub match_list_scroll: UniformListScrollHandle,
    pub match_scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub match_scrollbar_dragging: Rc<Cell<bool>>,
    pub editor_queue_scroll: UniformListScrollHandle,
    pub editor_scrollbar_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub editor_scrollbar_dragging: Rc<Cell<bool>>,
    pub anim: UiAnimations,
    pub anim_loop_active: bool,
}

pub fn sidebar_tab_index(tab: ActiveTab) -> usize {
    match tab {
        ActiveTab::Remake => 0,
        ActiveTab::Editor => 1,
        ActiveTab::Settings => 2,
    }
}

pub fn settings_tab_index(sec: SettingsSection) -> usize {
    match sec {
        SettingsSection::Models => 0,
        SettingsSection::AlignSegment => 1,
        SettingsSection::ExportRename => 2,
    }
}

impl MangaRemakeApp {
    pub fn new(state: AppState, theme: ThemeMode, cx: &mut Context<Self>) -> Self {
        let initial_sidebar = sidebar_tab_index(state.active_tab);
        let initial_settings = settings_tab_index(state.settings_section);
        let last_thumb_folder_key = (
            state.config.match_to_dir.clone(),
            state.config.match_from_dir.clone(),
        );
        let editor_needs_focus = state.active_tab == ActiveTab::Editor;
        let mut app = Self {
            state,
            thumb_cache: ThumbCache::default(),
            last_thumb_folder_key,
            editor_focus: cx.focus_handle(),
            editor_needs_focus,
            editor_canvas_bounds: Rc::new(Cell::new(Bounds::default())),
            editor_left_viewport_bounds: Rc::new(Cell::new(Bounds::default())),
            editor_right_viewport_bounds: Rc::new(Cell::new(Bounds::default())),
            brush_slider_bounds: Rc::new(Cell::new(Bounds::default())),
            hardness_slider_bounds: Rc::new(Cell::new(Bounds::default())),
            opacity_slider_bounds: Rc::new(Cell::new(Bounds::default())),
            match_list_scroll: UniformListScrollHandle::new(),
            match_scrollbar_bounds: Rc::new(Cell::new(Bounds::default())),
            match_scrollbar_dragging: Rc::new(Cell::new(false)),
            editor_queue_scroll: UniformListScrollHandle::new(),
            editor_scrollbar_bounds: Rc::new(Cell::new(Bounds::default())),
            editor_scrollbar_dragging: Rc::new(Cell::new(false)),
            anim: UiAnimations::new(initial_sidebar, initial_settings),
            anim_loop_active: false,
        };
        app.state.theme = theme;

        cx.spawn(async move |this, cx| loop {
            let is_busy = this.update(cx, |this, cx| {
                let mut dirty = this.poll_channels();
                if this.state.settle_editor_tiles_if_due() {
                    dirty = true;
                }
                if dirty {
                    cx.notify();
                }
                this.state.run_state.is_running
                    || this.state.model_download_active
                    || this.state.preview_loading
                    || this.state.editor_save_in_flight > 0
                    || this.state.has_active_editor_remake()
                    || this.state.editor_queue_loading
                    || !this.state.scoring_rows.is_empty()
            });
            let delay_ms = match is_busy {
                Ok(true) => 16,
                Ok(false) => 100,
                Err(_) => break,
            };
            cx.background_executor()
                .timer(Duration::from_millis(delay_ms))
                .await;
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

    pub fn kick_anim(&mut self, cx: &mut Context<Self>) {
        // Only spawn a one-shot timer when waiting out the silent 0.5s tooltip delay.
        // Active spring / dropdown / fade animations are driven directly by VSync in `render`.
        if let Some(wait) = self.anim.tooltip_wait_remaining() {
            if !self.anim_loop_active {
                self.anim_loop_active = true;
                let expected_id = self.anim.tooltip_id;
                cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(wait).await;
                    let _ = this.update(cx, |this, cx| {
                        this.anim_loop_active = false;
                        if this.anim.tooltip_id == expected_id && expected_id.is_some() {
                            cx.notify();
                        } else if this.anim.tooltip_wait_remaining().is_some() {
                            this.kick_anim(cx);
                        }
                    });
                })
                .detach();
            }
        }
    }

    pub fn set_tab(&mut self, tab: ActiveTab) {
        self.state.switch_tab(tab);
        if self.state.active_tab == ActiveTab::Editor {
            self.editor_needs_focus = true;
        }
        self.anim.set_sidebar_target(sidebar_tab_index(tab));
        self.anim.notify_dropdown_state(None);
        self.anim.clear_tooltip();
        self.state.save_settings();
    }
}

impl Render for MangaRemakeApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let folder_key = (
            self.state.config.match_to_dir.clone(),
            self.state.config.match_from_dir.clone(),
        );
        if self.last_thumb_folder_key != folder_key {
            self.last_thumb_folder_key = folder_key;
            self.thumb_cache.clear();
        }
        for img in self.state.runtime.pending_drop_images.drain(..) {
            let _ = window.drop_image(img);
        }
        for img in self.thumb_cache.take_evicted_images() {
            let _ = window.drop_image(img);
        }

        let target_sb = sidebar_tab_index(self.state.active_tab) as f32;
        if (self.anim.sidebar_tab.target - target_sb).abs() > 0.01 {
            self.anim.sidebar_tab.set_target(target_sb);
        }
        let target_st = settings_tab_index(self.state.settings_section) as f32;
        if (self.anim.settings_tab.target - target_st).abs() > 0.01 {
            self.anim.settings_tab.set_target(target_st);
        }
        if self.anim.needs_vsync_frame()
            && self.anim.step() {
                window.request_animation_frame();
            }
        let pal = palette_for(self.state.theme);
        let entity = cx.entity();

        let sidebar = render_sidebar(&self.state, &pal, &self.anim, entity.clone());

        let main_area = match self.state.active_tab {
            ActiveTab::Editor => {
                if self.editor_needs_focus {
                    self.editor_needs_focus = false;
                    window.focus(&self.editor_focus);
                }
                div()
                    .flex_1()
                    .h_full()
                    .p(px(12.0))
                    .bg(rgb(pal.bg_app))
                    .overflow_hidden()
                    .flex()
                    .child(render_editor_view(
                        &self.state,
                        &pal,
                        self.editor_focus.clone(),
                        self.editor_canvas_bounds.clone(),
                        self.editor_left_viewport_bounds.clone(),
                        self.editor_right_viewport_bounds.clone(),
                        self.brush_slider_bounds.clone(),
                        self.hardness_slider_bounds.clone(),
                        self.opacity_slider_bounds.clone(),
                        self.editor_queue_scroll.clone(),
                        self.editor_scrollbar_bounds.clone(),
                        self.editor_scrollbar_dragging.clone(),
                        entity.clone(),
                    ))
            }
            ActiveTab::Settings => div()
                .flex_1()
                .h_full()
                .p(px(20.0))
                .bg(rgb(pal.bg_app))
                .overflow_hidden()
                .flex()
                .child(render_settings_view(&self.state, &pal, &self.anim, entity.clone())),
            ActiveTab::Remake => {
                let match_list = render_match_list(
                    &self.state,
                    &pal,
                    &mut self.thumb_cache,
                    self.match_list_scroll.clone(),
                    self.match_scrollbar_bounds.clone(),
                    self.match_scrollbar_dragging.clone(),
                    entity.clone(),
                );
                let mut area = div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_row()
                    .gap(px(16.0))
                    .p(px(16.0))
                    .bg(rgb(pal.bg_app))
                    .overflow_hidden()
                    .child(match_list);
                if self.state.drawer_open {
                    let drawer = render_candidate_drawer(
                        &self.state,
                        &pal,
                        &mut self.thumb_cache,
                        entity.clone(),
                    );
                    area = area.child(drawer);
                }
                area
            }
        };

        let workspace = div()
            .flex_1()
            .w_full()
            .flex()
            .flex_row()
            .overflow_hidden()
            .child(sidebar)
            .child(main_area);

        let ratio = if self.state.run_state.progress_total > 0 {
            (self.state.run_state.progress_done as f32 / self.state.run_state.progress_total as f32)
                .clamp(0.0, 1.0)
        } else {
            0.0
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
                            .font_family(crate::ui::theme::MONO_FONT)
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
                                        ent.update(cx, |this, cx| {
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
                                        ent.update(cx, |this, cx| {
                                            this.state.pause_batch_job();
                                            cx.notify();
                                        });
                                    }),
                            )
                        },
                    )
                    .when(
                        self.state.batch_lifecycle
                            == manga_core::application::BatchLifecycleState::Paused || self.state.batch_lifecycle == manga_core::application::BatchLifecycleState::Pausing,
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
                                        ent.update(cx, |this, cx| {
                                            this.state.resume_paused_job();
                                            cx.notify();
                                        });
                                    }),
                            )
                        },
                    )
                    .when((self.state.run_state.is_running && !self.state.preview_loading) || self.state.batch_lifecycle.is_active(), |el| {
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
                                    ent.update(cx, |this, cx| {
                                        this.state.cancel_active_job();
                                        cx.notify();
                                    });
                                }),
                        )
                    })
                    .when_some(self.state.model_download_status.clone(), |el, label| {
                        el.child(
                            div()
                                .px(px(8.0))
                                .py(px(2.0))
                                .rounded(px(6.0))
                                .bg(rgb(pal.heat_mid_bg))
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(rgb(pal.heat_mid_text))
                                .child(label),
                        )
                    })
                    .when(self.state.has_active_editor_remake(), |el| {
                        let n = self.state.editor_remake_pending_count();
                        let label = if n > 1 {
                            format!("重嵌队列 ({n})")
                        } else {
                            "重嵌中".to_string()
                        };
                        el.child(
                            div()
                                .px(px(8.0))
                                .py(px(2.0))
                                .rounded(px(6.0))
                                .bg(rgb(pal.heat_mid_bg))
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(rgb(pal.heat_mid_text))
                                .child(label),
                        )
                    })
                    .when(self.state.editor_save_in_flight > 0, |el| {
                        let n = self.state.editor_save_in_flight;
                        let label = if n > 1 {
                            format!("导出中 ({n})")
                        } else {
                            "导出中".to_string()
                        };
                        el.child(
                            div()
                                .px(px(8.0))
                                .py(px(2.0))
                                .rounded(px(6.0))
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(rgb(pal.accent_text_fg))
                                .child(label),
                        )
                    }),
            );

        let ent_sb_move = entity.clone();
        let ent_sb_up = entity.clone();
        let ent_sb_up_out = entity;
        let ent_sb_move_win = ent_sb_move.clone();
        let ent_sb_up_win = ent_sb_move.clone();
        let match_drag_move = self.match_scrollbar_dragging.clone();
        let editor_drag_move = self.editor_scrollbar_dragging.clone();
        let match_drag_up = self.match_scrollbar_dragging.clone();
        let editor_drag_up = self.editor_scrollbar_dragging.clone();

        let sb_drag_listener = canvas(
            |_bounds, _win, _cx| (),
            move |_bounds, _state, win, _cx| {
                let ent_move = ent_sb_move_win.clone();
                let match_drag = match_drag_move.clone();
                let editor_drag = editor_drag_move.clone();
                win.on_mouse_event(move |ev: &MouseMoveEvent, phase, _win, cx| {
                    if phase != DispatchPhase::Capture {
                        return;
                    }
                    let slider_drag = {
                        let s = &ent_move.read(cx).state;
                        s.brush_slider_dragging
                            || s.hardness_slider_dragging
                            || s.opacity_slider_dragging
                    };
                    if !match_drag.get() && !editor_drag.get() && !slider_drag {
                        return;
                    }
                    ent_move.update(cx, |this, cx| {
                        let moved_match = handle_scrollbar_drag_move(
                            ev.position.y,
                            ev.pressed_button,
                            this.match_scrollbar_bounds.get(),
                            &this.match_scrollbar_dragging,
                            &this.match_list_scroll,
                        );
                        let moved_editor = handle_scrollbar_drag_move(
                            ev.position.y,
                            ev.pressed_button,
                            this.editor_scrollbar_bounds.get(),
                            &this.editor_scrollbar_dragging,
                            &this.editor_queue_scroll,
                        );
                        let moved_slider = handle_editor_slider_drag_move(
                            &mut this.state,
                            ev.position.x,
                            ev.pressed_button,
                            this.brush_slider_bounds.get(),
                            this.hardness_slider_bounds.get(),
                            this.opacity_slider_bounds.get(),
                        );
                        if moved_match || moved_editor || moved_slider {
                            cx.notify();
                        }
                    });
                });

                let ent_up = ent_sb_up_win.clone();
                let match_drag = match_drag_up.clone();
                let editor_drag = editor_drag_up.clone();
                win.on_mouse_event(move |ev: &MouseUpEvent, phase, _win, cx| {
                    if phase != DispatchPhase::Capture || ev.button != MouseButton::Left {
                        return;
                    }
                    let slider_drag = {
                        let s = &ent_up.read(cx).state;
                        s.brush_slider_dragging
                            || s.hardness_slider_dragging
                            || s.opacity_slider_dragging
                    };
                    if !match_drag.get() && !editor_drag.get() && !slider_drag {
                        return;
                    }
                    ent_up.update(cx, |this, cx| {
                        let ended = end_scrollbar_drag(&this.match_scrollbar_dragging)
                            | end_scrollbar_drag(&this.editor_scrollbar_dragging)
                            | end_editor_slider_drag(&mut this.state);
                        if ended {
                            cx.notify();
                        }
                    });
                });
            },
        )
        .absolute()
        .inset_0();


        div()
            .relative()
            .size_full()
            .font_family(crate::ui::theme::UI_FONT)
            .flex()
            .flex_col()
            .bg(rgb(pal.bg_app))
            .on_mouse_move(move |ev: &MouseMoveEvent, _win, cx| {
                ent_sb_move.update(cx, |this, cx| {
                    let moved_match = handle_scrollbar_drag_move(
                        ev.position.y,
                        ev.pressed_button,
                        this.match_scrollbar_bounds.get(),
                        &this.match_scrollbar_dragging,
                        &this.match_list_scroll,
                    );
                    let moved_editor = handle_scrollbar_drag_move(
                        ev.position.y,
                        ev.pressed_button,
                        this.editor_scrollbar_bounds.get(),
                        &this.editor_scrollbar_dragging,
                        &this.editor_queue_scroll,
                    );
                    let moved_slider = handle_editor_slider_drag_move(
                        &mut this.state,
                        ev.position.x,
                        ev.pressed_button,
                        this.brush_slider_bounds.get(),
                        this.hardness_slider_bounds.get(),
                        this.opacity_slider_bounds.get(),
                    );
                    if moved_match || moved_editor || moved_slider {
                        cx.notify();
                    }
                });
            })
            .on_mouse_up(MouseButton::Left, move |_ev, _win, cx| {
                ent_sb_up.update(cx, |this, cx| {
                    let ended = end_scrollbar_drag(&this.match_scrollbar_dragging)
                        | end_scrollbar_drag(&this.editor_scrollbar_dragging)
                        | end_editor_slider_drag(&mut this.state);
                    if ended {
                        cx.notify();
                    }
                });
            })
            .on_mouse_up_out(MouseButton::Left, move |_ev, _win, cx| {
                ent_sb_up_out.update(cx, |this, cx| {
                    let ended = end_scrollbar_drag(&this.match_scrollbar_dragging)
                        | end_scrollbar_drag(&this.editor_scrollbar_dragging)
                        | end_editor_slider_drag(&mut this.state);
                    if ended {
                        cx.notify();
                    }
                });
            })
            .child(workspace)
            .child(status_bar)
            .child(sb_drag_listener)
    }
}

pub fn handle_editor_key_down(
    app: &mut MangaRemakeApp,
    ev: &KeyDownEvent,
    win: &mut Window,
    cx: &mut Context<MangaRemakeApp>,
) {
    if app.state.active_tab != ActiveTab::Editor {
        return;
    }
    let key = ev.keystroke.key.as_str();
    let ctrl = ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform;
    let alt = ev.keystroke.modifiers.alt;
    match key {
        "left" | "up" if !ctrl && !alt => {
            if let Some(pos) = app.state.editor_step_page(-1) {
                app.editor_queue_scroll
                    .scroll_to_item(pos, gpui::ScrollStrategy::Center);
                cx.notify();
            }
        }
        "right" | "down" if !ctrl && !alt => {
            if let Some(pos) = app.state.editor_step_page(1) {
                app.editor_queue_scroll
                    .scroll_to_item(pos, gpui::ScrollStrategy::Center);
                cx.notify();
            }
        }
        "[" => {
            app.state.editor_adjust_brush(-4);
            cx.notify();
        }
        "]" => {
            app.state.editor_adjust_brush(4);
            cx.notify();
        }
        "s" | "S" if ctrl => {
            if let Err(e) = app.state.save_current_editor_page_async() {
                app.state.error_message = Some(e);
            }
            cx.notify();
        }
        "z" | "Z" if ctrl => {
            let (undone, dropped) = app.state.editor_undo();
            for old in dropped {
                let _ = win.drop_image(old);
            }
            if undone {
                cx.notify();
            }
        }
        "\\" => {
            for old in app.state.editor_toggle_mask_overlay() {
                let _ = win.drop_image(old);
            }
            cx.notify();
        }
        "0" => {
            app.state.editor_reset_view();
            cx.notify();
        }
        "r" | "R" if !ctrl => {
            if let Some(old) = app.state.editor_toggle_issue_overlay() {
                let _ = win.drop_image(old);
            }
            cx.notify();
        }
        "v" | "V" if !ctrl => {
            app.state.editor_cycle_stage_layer();
            cx.notify();
        }
        "escape" => {
            app.state.close_editor();
            cx.notify();
        }
        _ => {}
    }
}
