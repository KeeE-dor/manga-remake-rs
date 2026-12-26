use crate::app::{settings_tab_index, MangaRemakeApp};
use crate::state::{AppState, SettingsSection, ThemeMode};
use crate::ui::anim::{ease_out_cubic, UiAnimations};
use crate::ui::controls::stepper_control;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity, MouseButton};
use manga_core::config::{AlignMode, MatcherModel, OutputFormat, OutputMode};

const DROPDOWN_WIDTH: f32 = 168.0;
const SETTINGS_TAB_WIDTH: f32 = 88.0;
const SETTINGS_TAB_GAP: f32 = 12.0;

pub fn render_settings_view(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let tabs = [
        (SettingsSection::Models, "常规"),
        (SettingsSection::AlignSegment, "直覆与对齐"),
        (SettingsSection::ExportRename, "导出与命名"),
    ];

    // Smooth near-critically damped sliding underline indicator (no wobble/jitter).
    let tab_stride = SETTINGS_TAB_WIDTH + SETTINGS_TAB_GAP;
    let ind_w = 28.0;
    let ind_left = anim.settings_tab.pos * tab_stride + (SETTINGS_TAB_WIDTH - ind_w) * 0.5;

    let sliding_underline = div()
        .absolute()
        .bottom_0()
        .left(px(ind_left))
        .w(px(ind_w))
        .h(px(2.5))
        .rounded(px(2.0))
        .bg(rgb(pal.accent));

    // Borderless flexible horizontal navigation bar with sliding underline
    let nav_bar = div()
        .relative()
        .w_full()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(SETTINGS_TAB_GAP))
        .pb(px(10.0))
        .border_b_1()
        .border_color(rgb(pal.border))
        .child(sliding_underline)
        .children(tabs.iter().map(|&(sec, label)| {
            let active = state.settings_section == sec;
            let ent = entity.clone();
            div()
                .w(px(SETTINGS_TAB_WIDTH))
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .py(px(2.0))
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent.update(cx, |this, cx| {
                        this.state.settings_section = sec;
                        this.state.open_settings_dropdown = None;
                        this.state.hovered_setting_id = None;
                        this.anim.set_settings_target(settings_tab_index(sec));
                        this.anim.notify_dropdown_state(None);
                        this.anim.clear_tooltip();
                        this.kick_anim(cx);
                        cx.notify();
                    });
                })
                .child(
                    div()
                        .text_sm()
                        .whitespace_nowrap()
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(rgb(if active {
                            pal.text_main
                        } else {
                            pal.text_muted
                        }))
                        .child(label),
                )
        }));

    let content = match state.settings_section {
        SettingsSection::Models => {
            render_general_section(state, pal, anim, entity)
        }
        SettingsSection::AlignSegment => render_koharu_align_section(state, pal, anim, entity),
        SettingsSection::ExportRename => render_export_rename_section(state, pal, anim, entity),
    };

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .overflow_hidden()
        .child(nav_bar)
        .child(
            div()
                .id("settings-scroll-body")
                .flex_1()
                .w_full()
                .overflow_y_scroll()
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .pr(px(4.0))
                        .flex()
                        .flex_col()
                        .gap(px(20.0))
                        .pb(px(96.0))
                        .child(content),
                ),
        )
        .into_any_element()
}

fn render_general_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let theme_label = match state.theme {
        ThemeMode::Dark => "深色",
        ThemeMode::Light => "浅色",
    };

    let appearance_group = setting_group(
        pal,
        "外观与交互",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "theme",
                "界面主题",
                "在深色与浅色主题之间切换并自动保存配置",
                theme_label,
                true,
                entity.clone(),
                vec![
                    (
                        "深色",
                        state.theme == ThemeMode::Dark,
                        Box::new(|this| {
                            this.state.theme = ThemeMode::Dark;
                        }),
                    ),
                    (
                        "浅色",
                        state.theme == ThemeMode::Light,
                        Box::new(|this| {
                            this.state.theme = ThemeMode::Light;
                        }),
                    ),
                ],
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "auto_save_on_switch",
                "切页自动保存",
                "在编辑器切换页面时自动保存当前修改并更新成图",
                state.editor_auto_save_on_switch,
                false,
                entity.clone(),
                |this| {
                    this.state.editor_auto_save_on_switch =
                        !this.state.editor_auto_save_on_switch;
                },
            ),
        ],
    );

    #[cfg(target_os = "macos")]
    let gpu_desc = "开启后优先使用 Apple 硬件加速（ONNX CoreML / PyTorch MPS）加速推理；关闭则全程强制使用纯 CPU 运行。修改仅对新启动的批量任务生效（暂停继续不生效），切换设备后整批重制将从头开始";
    #[cfg(windows)]
    let gpu_desc = "开启后优先使用 GPU（ONNX DirectML / PyTorch CUDA）加速推理；关闭则全程强制使用纯 CPU 运行。修改仅对新启动的批量任务生效（暂停继续不生效），切换设备后整批重制将从头开始";
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let gpu_desc = "开启后优先使用 GPU（PyTorch CUDA）加速推理；关闭则全程强制使用纯 CPU 运行。修改仅对新启动的批量任务生效（暂停继续不生效），切换设备后整批重制将从头开始";

    let device_scan_group = setting_group(
        pal,
        "设备与扫描",
        vec![
            setting_toggle_row(
                state,
                pal,
                anim,
                "use_gpu_directml",
                "使用 GPU 加速",
                gpu_desc,
                state.config.use_gpu_directml,
                true,
                entity.clone(),
                |this| {
                    this.state.config.use_gpu_directml = !this.state.config.use_gpu_directml;
                },
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "match_to_son",
                "底图包含子目录",
                "开启后递归扫描底图（原图）文件夹内的子目录，自动跳过 remake 工程目录",
                state.config.match_to_son,
                true,
                entity.clone(),
                |this| {
                    this.state.config.match_to_son = !this.state.config.match_to_son;
                },
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "match_from_son",
                "顶图包含子目录",
                "开启后递归扫描顶图（汉化图）文件夹内的子目录，自动跳过 remake 工程目录",
                state.config.match_from_son,
                false,
                entity,
                |this| {
                    this.state.config.match_from_son = !this.state.config.match_from_son;
                },
            ),
        ],
    );

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(appearance_group)
        .child(device_scan_group)
        .into_any_element()
}

fn render_koharu_align_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let matcher_label = match state.config.matcher_model {
        MatcherModel::ResNet50 => "ResNet50",
        MatcherModel::Dinov2 => "DINOv2",
    };
    let align_label = match state.config.align_mode {
        AlignMode::Homography => "XFeat 透视",
        AlignMode::Tps => "XFeat TPS",
        AlignMode::DirectResize => "Resize",
    };

    let ent_mae_dec = entity.clone();
    let ent_mae_inc = entity.clone();

    setting_group(
        pal,
        "匹配与对齐",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "matcher_model",
                "匹配模型",
                "ResNet50 速度快、通用稳定（默认）；DINOv2 对裁边、水印和画质差异更鲁棒",
                matcher_label,
                true,
                entity.clone(),
                vec![
                    (
                        "ResNet50",
                        state.config.matcher_model == MatcherModel::ResNet50,
                        Box::new(|this| {
                            this.state.config.matcher_model = MatcherModel::ResNet50;
                        }),
                    ),
                    (
                        "DINOv2",
                        state.config.matcher_model == MatcherModel::Dinov2,
                        Box::new(|this| {
                            this.state.config.matcher_model = MatcherModel::Dinov2;
                            if manga_core::adapters::resolve_model_path("dinov2_vits14.onnx", None)
                                .is_none()
                            {
                                this.state
                                    .start_missing_models_download(vec!["dinov2_vits14.onnx".into()]);
                            }
                        }),
                    ),
                ],
            ),
            setting_select_row(
                state,
                pal,
                anim,
                "align_mode",
                "对齐模式",
                "存在白边差异或轻度歪斜选 XFeat 透视；局部形变选 XFeat TPS；裁切完全一致选 Resize",
                align_label,
                true,
                entity.clone(),
                vec![
                    (
                        "XFeat 透视",
                        state.config.align_mode == AlignMode::Homography,
                        Box::new(|this| {
                            this.state.config.align_mode = AlignMode::Homography;
                        }),
                    ),
                    (
                        "XFeat TPS",
                        state.config.align_mode == AlignMode::Tps,
                        Box::new(|this| {
                            this.state.config.align_mode = AlignMode::Tps;
                        }),
                    ),
                    (
                        "Resize",
                        state.config.align_mode == AlignMode::DirectResize,
                        Box::new(|this| {
                            this.state.config.align_mode = AlignMode::DirectResize;
                        }),
                    ),
                ],
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "fill_anomaly_mask",
                "异常涂白",
                "重嵌时自动将检出的疑似漏字/残留原文区域涂白覆盖（对齐失败页仍受保护）",
                state.config.fill_anomaly_mask,
                true,
                entity.clone(),
                |this| {
                    this.state.config.fill_anomaly_mask = !this.state.config.fill_anomaly_mask;
                },
            ),
            setting_row(
                state,
                pal,
                anim,
                "align_review_mae",
                "对齐复核 MAE 阈值",
                "对齐误差超过此值将标记为需复核，严重错位时自动保护原图不盲目覆盖",
                false,
                entity,
                stepper_control(
                    pal,
                    format!("{:.1}", state.config.align_review_mae_threshold),
                    move |cx| {
                        ent_mae_dec.update(cx, |this, cx| {
                            this.state.config.align_review_mae_threshold =
                                (this.state.config.align_review_mae_threshold - 2.0)
                                    .clamp(6.0, 60.0);
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        ent_mae_inc.update(cx, |this, cx| {
                            this.state.config.align_review_mae_threshold =
                                (this.state.config.align_review_mae_threshold + 2.0)
                                    .clamp(6.0, 60.0);
                            this.save_config();
                            cx.notify();
                        });
                    },
                ),
            ),
        ],
    )
}

fn render_export_rename_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let out_mode_label = match state.config.output_mode {
        OutputMode::DirectImage => "mrp",
        OutputMode::NativePsd => "psd",
        OutputMode::LayeredFolder => "分层包",
    };
    let fmt_label = match state.config.output_format {
        OutputFormat::Png => "PNG",
        OutputFormat::Jpg => "JPG",
        OutputFormat::Webp => "WebP",
    };

    let has_custom_out = state.rename_output_dir.is_some();
    let out_label = state
        .rename_output_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "默认（同级 *_renamed 目录）".to_string());
    let out_tooltip = format!("重命名导出文件夹路径：{out_label}");
    let pick_ent = entity.clone();
    let reset_ent = entity.clone();

    let export_group = setting_group(
        pal,
        "导出",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "output_mode",
                "导出模式",
                "mrp 输出无损成图与轻量工程；psd 输出原生分层 PSD；分层包输出独立图层目录",
                out_mode_label,
                true,
                entity.clone(),
                vec![
                    (
                        "mrp",
                        state.config.output_mode == OutputMode::DirectImage,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::DirectImage;
                        }),
                    ),
                    (
                        "psd",
                        state.config.output_mode == OutputMode::NativePsd,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::NativePsd;
                        }),
                    ),
                    (
                        "分层包",
                        state.config.output_mode == OutputMode::LayeredFolder,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::LayeredFolder;
                        }),
                    ),
                ],
            ),
            setting_select_row(
                state,
                pal,
                anim,
                "output_format",
                "图片导出格式",
                "推荐使用无损 PNG 保留网点细节，也可选 JPG 或 WebP",
                fmt_label,
                true,
                entity.clone(),
                vec![
                    (
                        "PNG",
                        state.config.output_format == OutputFormat::Png,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Png;
                        }),
                    ),
                    (
                        "JPG",
                        state.config.output_format == OutputFormat::Jpg,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Jpg;
                        }),
                    ),
                    (
                        "WebP",
                        state.config.output_format == OutputFormat::Webp,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Webp;
                        }),
                    ),
                ],
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "overwrite_existing_remake",
                "覆盖已重嵌文件",
                "开启后，每次批量重制都会从头重新处理并覆盖已存在的工程文件和成品图；关闭时自动跳过已完成页断点续跑。",
                state.config.overwrite_existing_remake,
                false,
                entity.clone(),
                |this| {
                    this.state.config.overwrite_existing_remake =
                        !this.state.config.overwrite_existing_remake;
                },
            ),
        ],
    );

    let rename_group = setting_group(
        pal,
        "批量命名",
        vec![
            setting_row(
                state,
                pal,
                anim,
                "rename_output_dir",
                "重命名导出文件夹",
                &out_tooltip,
                true,
                entity.clone(),
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .max_w(px(220.0))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_xs()
                            .text_color(rgb(pal.text_muted))
                            .child(out_label),
                    )
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(5.0))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(rgb(pal.border))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child("选择目录...")
                            .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                pick_ent.update(cx, |this, cx| {
                                    this.state.pick_folder_for_rename_output();
                                    cx.notify();
                                });
                            }),
                    )
                    .when(has_custom_out, |el| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("恢复默认")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    reset_ent.update(cx, |this, cx| {
                                        this.state.rename_output_dir = None;
                                        cx.notify();
                                    });
                                }),
                        )
                    })
                    .into_any_element(),
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "rename_copy",
                "复制未匹配底图",
                "开启后会将未匹配的底图一并复制至输出目录",
                state.config.rename_copy,
                false,
                entity,
                |this| {
                    this.state.config.rename_copy = !this.state.config.rename_copy;
                },
            ),
        ],
    );

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(export_group)
        .child(rename_group)
        .into_any_element()
}

/// Grouped settings container: small section heading + single rounded card with dividers.
fn setting_group(pal: &ThemePalette, title: &'static str, rows: Vec<AnyElement>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .child(
            div()
                .px(px(2.0))
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_muted))
                .child(title),
        )
        .child(
            div()
                .w_full()
                .rounded(px(12.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .flex()
                .flex_col()
                .children(rows),
        )
        .into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn setting_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    row_id: &'static str,
    title: &str,
    description: &str,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    control: AnyElement,
) -> AnyElement {
    let tooltip_visual = if state.open_settings_dropdown.is_none() {
        anim.tooltip_visual(row_id)
    } else {
        None
    };
    let desc_text = description.to_string();

    let mut row = div()
        .relative()
        .w_full()
        .px(px(18.0))
        .py(px(12.0))
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_row()
                .items_center()
                .child(
                    div()
                        .id(row_id)
                        .flex_shrink_0()
                        .text_sm()
                        .text_color(rgb(pal.text_main))
                        .on_hover(move |hovered, _, cx| {
                            entity.update(cx, |this, cx| {
                                if *hovered {
                                    if this.state.hovered_setting_id != Some(row_id) {
                                        this.state.hovered_setting_id = Some(row_id);
                                        this.anim.start_tooltip_hover(row_id);
                                        this.kick_anim(cx);
                                    }
                                } else if this.state.hovered_setting_id == Some(row_id) {
                                    this.state.hovered_setting_id = None;
                                    this.anim.stop_tooltip_hover(row_id);
                                    cx.notify();
                                }
                            });
                        })
                        .child(title.to_string()),
                ),
        )
        .child(div().flex_shrink_0().child(control))
        .when_some(tooltip_visual, move |el, opacity| {
            let tooltip = div()
                .absolute()
                .left(px(18.0))
                .top(px(-30.0))
                .max_w(px(440.0))
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .bg(rgb(0x18181b))
                .border_1()
                .border_color(rgb(0x3f3f46))
                .shadow_md()
                .opacity(opacity)
                .text_xs()
                .text_color(rgb(0xf4f4f5))
                .child(desc_text);
            el.child(gpui::deferred(tooltip).with_priority(2))
        });
    if has_divider {
        row = row.border_b_1().border_color(rgb(pal.border));
    }
    row.into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn setting_toggle_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    row_id: &'static str,
    title: &str,
    description: &str,
    on: bool,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    toggle: impl Fn(&mut MangaRemakeApp) + 'static,
) -> AnyElement {
    let ent_toggle = entity.clone();
    let switch = div()
        .w(px(40.0))
        .h(px(22.0))
        .rounded(px(11.0))
        .p(px(2.0))
        .cursor_pointer()
        .bg(rgb(if on { pal.accent } else { pal.bg_hover }))
        .flex()
        .items_center()
        .justify_end()
        .when(!on, |el| el.justify_start())
        .child(
            div()
                .w(px(18.0))
                .h(px(18.0))
                .rounded_full()
                .bg(rgb(0xffffff)),
        )
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            ent_toggle.update(cx, |this, cx| {
                toggle(this);
                this.save_config();
                cx.notify();
            });
        })
        .into_any_element();

    setting_row(
        state,
        pal,
        anim,
        row_id,
        title,
        description,
        has_divider,
        entity,
        switch,
    )
}

type SelectOption = (&'static str, bool, Box<dyn Fn(&mut MangaRemakeApp)>);

#[allow(clippy::too_many_arguments)]
fn setting_select_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    dropdown_id: &'static str,
    title: &str,
    description: &str,
    value_label: &str,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    options: Vec<SelectOption>,
) -> AnyElement {
    let is_open = state.open_settings_dropdown == Some(dropdown_id);
    let open_t = if is_open {
        anim.dropdown_progress(dropdown_id)
    } else {
        0.0
    };
    let eased = ease_out_cubic(open_t);
    let eased_opacity = eased.clamp(0.0, 1.0);
    let slide_y = -8.0 * (1.0 - eased);
    let full_menu_h = (options.len() as f32) * 32.0 + 10.0;
    let menu_max_h = (full_menu_h * eased.max(0.2)).max(12.0);

    let ent_toggle = entity.clone();
    let ent_menu = entity.clone();
    let dropdown = div()
        .relative()
        .w(px(DROPDOWN_WIDTH))
        .child(
            div()
                .w_full()
                .px(px(12.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_panel))
                .border_1()
                .border_color(rgb(if is_open { pal.accent } else { pal.border }))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(rgb(pal.text_main))
                        .child(value_label.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_subtle))
                        .child(if is_open { "▴" } else { "▾" }),
                )
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent_toggle.update(cx, |this, cx| {
                        let next = if is_open { None } else { Some(dropdown_id) };
                        this.state.open_settings_dropdown = next;
                        this.anim.notify_dropdown_state(next);
                        this.kick_anim(cx);
                        cx.notify();
                    });
                }),
        )
        .when(is_open, |el| {
            let pal = pal.clone();
            let menu = div()
                .absolute()
                .top(px(34.0 + slide_y))
                .left_0()
                .w(px(DROPDOWN_WIDTH))
                .max_h(px(menu_max_h))
                .overflow_hidden()
                .py(px(4.0))
                .rounded(px(8.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .shadow_md()
                .opacity(eased_opacity)
                .occlude()
                .flex()
                .flex_col()
                .children(options.into_iter().map(move |(opt_label, selected, on_select)| {
                    let ent_opt = ent_menu.clone();
                    let bg_hover = pal.bg_hover;
                    let bg_card = pal.bg_card;
                    let text_main = pal.text_main;
                    let accent_text_fg = pal.accent_text_fg;
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .cursor_pointer()
                        .bg(rgb(if selected { bg_hover } else { bg_card }))
                        .hover(move |s| s.bg(rgb(bg_hover)))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_xs()
                                .whitespace_nowrap()
                                .font_weight(if selected {
                                    gpui::FontWeight::SEMIBOLD
                                } else {
                                    gpui::FontWeight::NORMAL
                                })
                                .text_color(rgb(if selected { accent_text_fg } else { text_main }))
                                .child(opt_label),
                        )
                        .child(
                            div()
                                .w(px(12.0))
                                .text_xs()
                                .text_color(rgb(accent_text_fg))
                                .child(if selected { "✓" } else { "" }),
                        )
                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                            ent_opt.update(cx, |this, cx| {
                                on_select(this);
                                this.state.open_settings_dropdown = None;
                                this.anim.notify_dropdown_state(None);
                                this.save_config();
                                cx.notify();
                            });
                        })
                }));
            el.child(gpui::deferred(menu).with_priority(1))
        })
        .into_any_element();

    setting_row(
        state,
        pal,
        anim,
        dropdown_id,
        title,
        description,
        has_divider,
        entity,
        dropdown,
    )
}
