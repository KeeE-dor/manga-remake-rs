use crate::app::MangaRemakeApp;
use crate::state::{ActiveTab, AppState, DrawerMode};
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{div, img, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton, SharedString};
use manga_core::config::{AlignMode, MatcherModel, SegmentModel};

pub fn render_candidate_drawer(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let mode_bar = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .px(px(10.0))
        .py(px(8.0))
        .border_b_1()
        .border_color(rgb(pal.border))
        .child(
            div()
                .flex()
                .flex_row()
                .gap(px(2.0))
                .p(px(2.0))
                .rounded(px(6.0))
                .bg(rgb(pal.bg_input))
                .border_1()
                .border_color(rgb(pal.border))
                .child(mode_pill(
                    pal,
                    "参数配置",
                    state.drawer_mode == DrawerMode::Params,
                    entity.clone(),
                    DrawerMode::Params,
                ))
                .child(mode_pill(
                    pal,
                    "候选图库",
                    state.drawer_mode == DrawerMode::Candidates,
                    entity.clone(),
                    DrawerMode::Candidates,
                )),
        )
        .child({
            let ent = entity.clone();
            div()
                .px(px(6.0))
                .py(px(2.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child("×")
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.drawer_open = false;
                        this.save_config();
                        cx.notify();
                    });
                })
        });

    let body: AnyElement = match state.drawer_mode {
        DrawerMode::Params => render_params_panel(state, pal, entity),
        DrawerMode::Candidates => render_candidates_panel(state, pal, thumb_cache, entity),
    };

    div()
        .w(px(320.0))
        .h_full()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .bg(rgb(pal.bg_card))
        .rounded(px(14.0))
        .overflow_hidden()
        .child(mode_bar)
        .child(body)
        .into_any_element()
}

fn mode_pill(
    pal: &ThemePalette,
    label: &'static str,
    active: bool,
    entity: Entity<MangaRemakeApp>,
    mode: DrawerMode,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(3.0))
        .rounded(px(4.0))
        .cursor_pointer()
        .text_xs()
        .font_weight(if active {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::NORMAL
        })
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
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
            let _ = entity.update(cx, |this, cx| {
                this.state.drawer_mode = mode;
                cx.notify();
            });
        })
}

fn section_card(pal: &ThemePalette, title: &'static str) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .p(px(16.0))
        .bg(rgb(pal.bg_panel))
        .rounded(px(12.0))
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_muted))
                .child(title),
        )
}

fn switch_pill(
    pal: &ThemePalette,
    label: &'static str,
    enabled: bool,
    entity: Entity<MangaRemakeApp>,
    on_toggle: impl Fn(&mut MangaRemakeApp) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(rgb(pal.text_main)).child(label))
        .child(
            div()
                .w(px(32.0))
                .h(px(18.0))
                .p(px(2.0))
                .rounded(px(9.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .when(enabled, |d| d.justify_end())
                .when(!enabled, |d| d.justify_start())
                .bg(if enabled {
                    rgb(pal.accent)
                } else {
                    rgb(pal.bg_input)
                })
                .border_1()
                .border_color(rgb(pal.border))
                .child(
                    div()
                        .w(px(12.0))
                        .h(px(12.0))
                        .rounded(px(6.0))
                        .bg(rgb(0xffffff)),
                )
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = entity.update(cx, |this, cx| {
                        on_toggle(this);
                        this.save_config();
                        cx.notify();
                    });
                }),
        )
}

fn cycle_pill(
    pal: &ThemePalette,
    label: &'static str,
    value: &'static str,
    entity: Entity<MangaRemakeApp>,
    on_click: impl Fn(&mut MangaRemakeApp) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(rgb(pal.text_main)).child(label))
        .child(
            div()
                .px(px(7.0))
                .py(px(2.0))
                .rounded(px(999.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_hover))
                .border_1()
                .border_color(rgb(pal.border))
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child(value)
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    let _ = entity.update(cx, |this, cx| {
                        on_click(this);
                        this.save_config();
                        cx.notify();
                    });
                }),
        )
}

fn render_params_panel(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let model_label = match state.config.matcher_model {
        MatcherModel::ResNet50 => "ResNet50",
        MatcherModel::Dinov2 => "DINOv2",
    };
    let align_label = match state.config.align_mode {
        AlignMode::Homography => "XFeat 透视",
        AlignMode::Tps => "XFeat TPS",
        AlignMode::DirectResize => "Resize",
    };
    let seg_label = match state.config.segment_model {
        SegmentModel::ResNetUNet => "UNet",
        SegmentModel::ComicTextDetector => "CTD 双图",
        SegmentModel::HybridTextBubble => "Hybrid",
    };
    let blend_label = match state.config.blend_mode {
        manga_core::config::BlendMode::SoftAlpha => "Alpha",
        manga_core::config::BlendMode::Poisson => "Poisson",
    };
    let out_mode_label = match state.config.output_mode {
        manga_core::config::OutputMode::DirectImage => "成图 + 轻量工程 (.mrp)",
        manga_core::config::OutputMode::NativePsd => "原生 PSD",
        manga_core::config::OutputMode::LayeredFolder => "分层包",
        manga_core::config::OutputMode::PhotoshopCompat => "兼容 PS",
    };
    let fmt_label = match state.config.output_format {
        manga_core::config::OutputFormat::Png => "PNG",
        manga_core::config::OutputFormat::Jpg => "JPG",
        manga_core::config::OutputFormat::Webp => "WebP",
    };

    let blur_on = state.config.blur_filter.radius > 0;
    let levels_on = state.config.color_level.black > 0
        || state.config.color_level.white < 255
        || (state.config.color_level.gray - 1.0).abs() > 1e-4;
    let usm_on = state.config.usm_filter.quantity > 0.0;

    let cap_warnings = state.capability_unavailable_warnings();
    let mut panel = div()
        .id("drawer-params-scroll")
        .flex_1()
        .p(px(10.0))
        .flex()
        .flex_col()
        .gap(px(8.0))
        .overflow_y_scroll();

    if state.active_tab == ActiveTab::PatchMask {
        panel = panel.child(
            section_card(pal, "贴图 · 可编辑蒙版")
                .child(switch_pill(pal, "自动预涂蒙版", state.patch_prepaint, entity.clone(), |this| {
                    this.state.patch_prepaint = !this.state.patch_prepaint;
                }))
                .child(cycle_pill(pal, "输出模式", if state.patch_layers { "分层包" } else { "原生 PSD" }, entity.clone(), |this| {
                    this.state.patch_layers = !this.state.patch_layers;
                }))
                .child(div().text_xs().text_color(rgb(pal.text_muted)).child(
                    if state.patch_layers { "在 mask.png 上修改黑白选区" }
                    else { "选中上层图层的蒙版，白笔显示汉化，黑笔恢复原图" }
                )),
        );
    }

    {
        let mut status_card = section_card(pal, "模型与设备状态");
        for st in state.model_device_statuses() {
            let (badge_bg, badge_fg) = if !st.file_ready {
                (pal.heat_low_bg, pal.heat_low_text)
            } else if st.is_fallback {
                (pal.heat_mid_bg, pal.heat_mid_text)
            } else {
                (pal.heat_high_bg, pal.heat_high_text)
            };
            status_card = status_card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .child(st.label),
                            )
                            .child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(badge_bg))
                                    .text_xs()
                                    .font_family("Consolas")
                                    .text_color(rgb(badge_fg))
                                    .child(st.device_label),
                            ),
                    )
                    .when_some(st.device_warning, |el, warn| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.heat_mid_text))
                                .child(format!("回退提示: {warn}")),
                        )
                    }),
            );
        }
        panel = panel.child(status_card);
    }

    if cap_warnings.is_empty() {
        if let Some(msg) = state
            .config_warning
            .as_ref()
            .filter(|m| m.contains("已改用 Resize"))
        {
            panel = panel.child(
                div()
                    .text_xs()
                    .text_color(rgb(pal.text_muted))
                    .child(msg.clone()),
            );
        }
    }
    if !cap_warnings.is_empty() {
        panel = panel.child(
            div()
                .p(px(10.0))
                .rounded(px(10.0))
                .bg(rgb(pal.heat_mid_bg))
                .border_1()
                .border_color(rgb(pal.heat_mid_text))
                .text_xs()
                .text_color(rgb(pal.heat_mid_text))
                .child(format!(
                    "模型检查失败。{}",
                    cap_warnings.join("；")
                )),
        );
    }

    panel = panel
        .child(
            section_card(pal, "目录与匹配")
                .child(switch_pill(
                    pal,
                    "包含子目录",
                    state.config.match_from_son,
                    entity.clone(),
                    |this| {
                        this.state.config.match_from_son = !this.state.config.match_from_son;
                    },
                ))
                .child(switch_pill(
                    pal,
                    "匈牙利匹配",
                    state.config.use_hungarian_matching,
                    entity.clone(),
                    |this| {
                        this.state.config.use_hungarian_matching =
                            !this.state.config.use_hungarian_matching;
                    },
                ))
                .child(cycle_pill(
                    pal,
                    "匹配模型",
                    model_label,
                    entity.clone(),
                    |this| {
                        this.state.config.matcher_model = match this.state.config.matcher_model {MatcherModel::ResNet50=>MatcherModel::Dinov2,MatcherModel::Dinov2=>MatcherModel::ResNet50};
                        this.state.error_message = None;
                        this.state.status_message = "设置已更新".into();
                    },
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(format!("阈值 {:.2}", state.config.similar_threshold)),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(4.0))
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("-")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.similar_threshold =
                                                    (this.state.config.similar_threshold - 0.05)
                                                        .clamp(0.1, 0.99);
                                                this.state.recompute_assignments_for_threshold();
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                })
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("+")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.similar_threshold =
                                                    (this.state.config.similar_threshold + 0.05)
                                                        .clamp(0.1, 0.99);
                                                this.state.recompute_assignments_for_threshold();
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                }),
                        ),
                ),
        )
        .child(
            section_card(pal, "对齐与分割")
                .child(switch_pill(
                    pal,
                    "DirectML GPU",
                    state.config.use_gpu_directml,
                    entity.clone(),
                    |this| {
                        this.state.config.use_gpu_directml = !this.state.config.use_gpu_directml;
                    },
                ))
                .child(cycle_pill(
                    pal,
                    "对齐模式",
                    align_label,
                    entity.clone(),
                    |this| {
                        this.state.config.align_mode = match this.state.config.align_mode {AlignMode::DirectResize=>AlignMode::Homography, AlignMode::Homography=>AlignMode::Tps, AlignMode::Tps=>AlignMode::DirectResize};
                        this.state.error_message = None;
                        this.state.status_message = "设置已更新".into();
                    },
                ))
                .child(switch_pill(pal,"Koharu 高清直覆",state.config.koharu_layout && state.config.segment_model==SegmentModel::HybridTextBubble,entity.clone(),|this|{
                    let cfg=&mut this.state.config;
                    cfg.koharu_layout=!(cfg.koharu_layout && cfg.segment_model==SegmentModel::HybridTextBubble);
                    if cfg.koharu_layout {
                        cfg.segment_model=SegmentModel::HybridTextBubble;
                        cfg.extract_non_white_text_alpha=true;
                        cfg.preserve_bubble_border=true;
                    }
                }))
                .when(state.config.koharu_layout && state.config.segment_model==SegmentModel::HybridTextBubble,|el|el
                    .child(switch_pill(pal,"RoMa V2 分镜校准",state.config.roma_refine,entity.clone(),|this|{
                        this.state.config.roma_refine=!this.state.config.roma_refine;
                    }))
                    .child(div().text_xs().text_color(rgb(pal.text_main)).child("原像素直接覆盖 · 自动双尺度检测 · 跳过校色、超分和羽化")))
                .child(cycle_pill(
                    pal,
                    "分割模型",
                    seg_label,
                    entity.clone(),
                    |this| {
                        this.state.config.koharu_layout=false;
                        this.state.config.segment_model = match this.state.config.segment_model {
                            SegmentModel::ResNetUNet => SegmentModel::ComicTextDetector,
                            SegmentModel::ComicTextDetector => SegmentModel::HybridTextBubble,
                            SegmentModel::HybridTextBubble => SegmentModel::ResNetUNet,
                        };
                        this.state.error_message = None;
                        this.state.status_message = "设置已更新".into();
                    },
                ))
                .child(switch_pill(
                    pal,
                    "滑窗切片",
                    state.config.tiled_inference,
                    entity.clone(),
                    |this| {
                        this.state.config.tiled_inference = !this.state.config.tiled_inference;
                    },
                ))
                .child(switch_pill(
                    pal,
                    "补齐框外文字",
                    state.config.extract_non_white_text_alpha,
                    entity.clone(),
                    |this| {
                        this.state.config.extract_non_white_text_alpha =
                            !this.state.config.extract_non_white_text_alpha;
                    },
                ))
                .child({
                    let mut group = div().flex().flex_row().flex_wrap().gap(px(4.0));
                    for (label, seg_mode) in [
                        ("综合文字+气泡", SegmentModel::HybridTextBubble),
                        ("气泡分割 (UNet)", SegmentModel::ResNetUNet),
                        ("文字检测 (CTD)", SegmentModel::ComicTextDetector),
                    ] {
                        let active = state.config.segment_model == seg_mode;
                        let ent = entity.clone();
                        group = group.child(
                            div()
                                .px(px(7.0))
                                .py(px(3.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .border_1()
                                .border_color(rgb(if active { pal.accent } else { pal.border }))
                                .bg(rgb(if active { pal.accent } else { pal.bg_hover }))
                                .text_xs()
                                .text_color(rgb(if active {
                                    pal.accent_text
                                } else {
                                    pal.text_main
                                }))
                                .child(label)
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    let _ = ent.update(cx, |this, cx| {
                                        this.state.config.segment_model = seg_mode; this.state.config.koharu_layout=false;
                                        this.state.error_message = None;
                                        this.state.status_message = "设置已更新".into();
                                        this.save_config();
                                        cx.notify();
                                    });
                                }),
                        );
                    }
                    group
                })
                .child(switch_pill(
                    pal,
                    "保护气泡边框与原图线稿",
                    state.config.preserve_bubble_border,
                    entity.clone(),
                    |this| {
                        this.state.config.preserve_bubble_border =
                            !this.state.config.preserve_bubble_border;
                    },
                ))
                .child(switch_pill(
                    pal,
                    "局部非刚性网格微调",
                    state.config.enable_nonrigid_refine,
                    entity.clone(),
                    |this| {
                        this.state.config.enable_nonrigid_refine =
                            !this.state.config.enable_nonrigid_refine;
                    },
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(format!(
                                    "对齐复核 MAE 阈值 {:.1}",
                                    state.config.align_review_mae_threshold
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(4.0))
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("-")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.align_review_mae_threshold =
                                                    (this.state.config.align_review_mae_threshold
                                                        - 2.0)
                                                        .clamp(10.0, 60.0);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                })
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("+")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.align_review_mae_threshold =
                                                    (this.state.config.align_review_mae_threshold
                                                        + 2.0)
                                                        .clamp(10.0, 60.0);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(format!(
                                    "蒙版收缩 (px) {}",
                                    state.config.selection_contract
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(4.0))
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("-")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.selection_contract = this
                                                    .state
                                                    .config
                                                    .selection_contract
                                                    .saturating_sub(1)
                                                    .min(10);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                })
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("+")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.selection_contract = this
                                                    .state
                                                    .config
                                                    .selection_contract
                                                    .saturating_add(1)
                                                    .min(10);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child(format!(
                                    "蒙版羽化 (px) {:.1}",
                                    state.config.selection_feather
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(4.0))
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("-")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.selection_feather =
                                                    (this.state.config.selection_feather - 0.5)
                                                        .clamp(0.0, 10.0);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                })
                                .child({
                                    let ent = entity.clone();
                                    div()
                                        .px(px(7.0))
                                        .py(px(1.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(rgb(pal.bg_hover))
                                        .border_1()
                                        .border_color(rgb(pal.border))
                                        .text_xs()
                                        .child("+")
                                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                            let _ = ent.update(cx, |this, cx| {
                                                this.state.config.selection_feather =
                                                    (this.state.config.selection_feather + 0.5)
                                                        .clamp(0.0, 10.0);
                                                this.save_config();
                                                cx.notify();
                                            });
                                        })
                                }),
                        ),
                )
                .child(switch_pill(
                    pal,
                    "MangaJaNai 2×",
                    state.config.enable_bubble_upscale,
                    entity.clone(),
                    |this| {
                        this.state.config.enable_bubble_upscale = !this.state.config.enable_bubble_upscale;
                    },
                )),
        )
        .child(
            section_card(pal, "校色与超分")
                .child(switch_pill(
                    pal,
                    "自动灰度",
                    state.config.auto_gray,
                    entity.clone(),
                    |this| {
                        this.state.config.auto_gray = !this.state.config.auto_gray;
                    },
                ))
                .child(switch_pill(
                    pal,
                    "自动校色",
                    state.config.auto_color,
                    entity.clone(),
                    |this| {
                        this.state.config.auto_color = !this.state.config.auto_color;
                    },
                ))
                .child(switch_pill(
                    pal,
                    "表面模糊",
                    blur_on,
                    entity.clone(),
                    |this| {
                        this.state.config.blur_filter.radius =
                            if this.state.config.blur_filter.radius > 0 {
                                0
                            } else {
                                3
                            };
                    },
                ))
                .child(switch_pill(
                    pal,
                    "色阶调整",
                    levels_on,
                    entity.clone(),
                    |this| {
                        let active = this.state.config.color_level.black > 0
                            || this.state.config.color_level.white < 255
                            || (this.state.config.color_level.gray - 1.0).abs() > 1e-4;
                        if active {
                            this.state.config.color_level.black = 0;
                            this.state.config.color_level.white = 255;
                            this.state.config.color_level.gray = 1.0;
                        } else {
                            this.state.config.color_level.black = 8;
                            this.state.config.color_level.white = 248;
                            this.state.config.color_level.gray = 1.05;
                        }
                    },
                ))
                .child(switch_pill(
                    pal,
                    "USM 锐化",
                    usm_on,
                    entity.clone(),
                    |this| {
                        this.state.config.usm_filter.quantity =
                            if this.state.config.usm_filter.quantity > 0.0 {
                                0.0
                            } else {
                                0.8
                            };
                    },
                )),
        )
        .when(state.active_tab != ActiveTab::PatchMask, |el| el.child(
            section_card(pal, "融合与输出")
                .child(cycle_pill(
                    pal,
                    "融合模式",
                    blend_label,
                    entity.clone(),
                    |this| {
                        this.state.cycle_blend_mode();
                    },
                ))
                .child(cycle_pill(
                    pal,
                    "输出模式",
                    out_mode_label,
                    entity.clone(),
                    |this| {
                        this.state.cycle_output_mode();
                    },
                ))
                .child(cycle_pill(
                    pal,
                    "输出格式",
                    fmt_label,
                    entity.clone(),
                    |this| {
                        this.state.cycle_output_format();
                    },
                )),
        ));

    if state.active_tab == ActiveTab::BatchRename {
        let pick_ent = entity.clone();
        let reset_ent = entity.clone();
        let has_custom_out = state.rename_output_dir.is_some();
        let out_label = state
            .rename_output_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "自动（底图同级 *_renamed 新文件夹）".to_string());
        panel = panel.child(
            section_card(pal, "批量命名（上层图改名为底图名）")
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_subtle))
                        .child("将已配对的上层图改为对应底图的文件名（保留上层图后缀），复制到输出文件夹"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .child(format!("输出目录：{out_label}")),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(8.0))
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(pal.accent))
                                .text_xs()
                                .text_color(rgb(pal.accent_text))
                                .child("选择输出文件夹")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    let _ = pick_ent.update(cx, |this, cx| {
                                        this.state.pick_folder_for_rename_output();
                                        cx.notify();
                                    });
                                }),
                        )
                        .when(has_custom_out, |el| {
                            el.child(
                                div()
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(pal.bg_hover))
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .child("恢复默认")
                                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                        let _ = reset_ent.update(cx, |this, cx| {
                                            this.state.rename_output_dir = None;
                                            this.state.status_message =
                                                "已恢复默认命名输出目录".to_string();
                                            cx.notify();
                                        });
                                    }),
                            )
                        }),
                )
                .child(switch_pill(
                    pal,
                    "同时复制未匹配底图",
                    state.config.rename_copy,
                    entity,
                    |this| {
                        this.state.config.rename_copy = !this.state.config.rename_copy;
                    },
                )),
        );
    }

    panel.into_any_element()
}

fn render_candidates_panel(
    state: &AppState,
    pal: &ThemePalette,
    thumb_cache: &mut ThumbCache,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let _ = thumb_cache;
    if state.candidate_pages.is_empty() {
        return div().child("暂无候选上层图").into_any_element();
    }
    let Some(row) = state.selected_row.filter(|&r| r < state.match_items.len()) else {
        return div().child("请先在左侧选择底图").into_any_element();
    };
    let item = &state.match_items[row];
    let order = state.candidate_order(row);
    let colors = pal.clone();
    let mut header = div()
        .p(px(10.))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .gap(px(6.))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(div().overflow_hidden().whitespace_nowrap().child(format!(
            "底图 #{} · {}",
            row + 1,
            item.raw_page.display_name
        )))
        .child(div().text_color(rgb(pal.text_subtle)).child(
            if order.iter().any(|v| v.1.is_some()) {
                "按相似度排列 · 点击汉化图配对"
            } else {
                "按页序排列 · 点击汉化图配对"
            },
        ));
    if let Some((cand, owners)) = state.selected_candidate.and_then(|c| {
        let owners = state.candidate_owners(c, row);
        (!owners.is_empty()).then_some((c, owners))
    }) {
        let reuse = entity.clone();
        let confirm = entity.clone();
        let cancel = entity.clone();
        let owner = owners[0];
        let single_owner = owners.len() == 1;
        let swap = item.match_page.is_some();
        let owners_label = owners
            .iter()
            .map(|o| format!("#{}", o + 1))
            .collect::<Vec<_>>()
            .join("、");
        let hint = if single_owner {
            format!(
                "此汉化图已配给第 {} 页：可直接「同时配对」复用，或{}。",
                owner + 1,
                if swap { "与该页交换" } else { "转移给当前页" }
            )
        } else {
            format!("此汉化图已配给 {owners_label}，可直接「同时配对」复用。")
        };
        let mut actions = div().flex().gap(px(8.)).child(
            div()
                .cursor_pointer()
                .rounded(px(6.))
                .p(px(6.))
                .bg(rgb(pal.accent))
                .text_color(rgb(pal.accent_text))
                .child("同时配对")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    let _ = reuse.update(cx, |this, cx| {
                        this.state.confirm_reuse(row, cand);
                        cx.notify();
                    });
                }),
        );
        if single_owner {
            actions = actions.child(
                div()
                    .cursor_pointer()
                    .rounded(px(6.))
                    .p(px(6.))
                    .bg(rgb(pal.bg_panel))
                    .border_1()
                    .border_color(rgb(pal.border))
                    .text_color(rgb(pal.text_main))
                    .child(if swap { "交换" } else { "转移" })
                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                        let _ = confirm.update(cx, |this, cx| {
                            this.state.confirm_transfer(row, cand, owner);
                            cx.notify();
                        });
                    }),
            );
        }
        actions = actions.child(
            div()
                .cursor_pointer()
                .p(px(6.))
                .child("取消")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    let _ = cancel.update(cx, |this, cx| {
                        this.state.selected_candidate = None;
                        cx.notify();
                    });
                }),
        );
        header = header
            .child(div().text_color(rgb(pal.heat_mid_text)).child(hint))
            .child(actions);
    }
    let list = gpui::uniform_list(
        SharedString::from(format!("candidates-{row}")),
        order.len(),
        move |range, _, cx| {
            let app = entity.read(cx);
            let state = &app.state;
            let pal = &colors;
            let thumb_cache = &app.thumb_cache;
            range
                .filter_map(|pos| {
                    let (idx, score) = *order.get(pos)?;
                    let page = state.candidate_pages.get(idx)?;
                    let current = state
                        .match_items
                        .get(row)?
                        .match_page
                        .as_ref()
                        .is_some_and(|p| p.path == page.path && p.region == page.region);
                    let selected = state.selected_candidate == Some(idx) || current;
                    let owners = state.candidate_owners(idx, row);
                    let usage = if current {
                        if owners.is_empty() {
                            "当前配对".to_owned()
                        } else {
                            let list = owners
                                .iter()
                                .map(|o| format!("#{}", o + 1))
                                .collect::<Vec<_>>()
                                .join(",");
                            format!("当前配对 · 同配 {list}")
                        }
                    } else if !owners.is_empty() {
                        let list = owners
                            .iter()
                            .map(|o| format!("#{}", o + 1))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("已配给 {list}")
                    } else {
                        "可配对".to_owned()
                    };
                    let score = score
                        .map(|v| format!("{:.1}%", v * 100.))
                        .unwrap_or_else(|| "无评分".to_owned());
                    let thumb = thumb_cache.request(page);
                    let label: SharedString =
                        format!("{score} · {usage} · {}", page.display_name).into();
                    let ent = entity.clone();

                    Some(
                        div()
                            .h(px(160.))
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .p(px(8.0))
                            .rounded(px(12.0))
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(if selected {
                                rgb(pal.accent)
                            } else {
                                rgb(pal.border)
                            })
                            .cursor_pointer()
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent.update(cx, |this, cx| {
                                    this.state.pick_candidate(row, idx);
                                    cx.notify();
                                });
                            })
                            .child(
                                div()
                                    .w_full()
                                    .h(px(108.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(pal.bg_input))
                                    .overflow_hidden()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(if let Some(ri) = thumb {
                                        img(ri)
                                            .object_fit(gpui::ObjectFit::Contain)
                                            .w_full()
                                            .h_full()
                                            .into_any_element()
                                    } else {
                                        div()
                                            .text_xs()
                                            .text_color(rgb(pal.text_subtle))
                                            .child("候选")
                                            .into_any_element()
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(pal.text_main))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(label),
                            ),
                    )
                })
                .collect()
        },
    )
    .flex_1()
    .w_full();
    div()
        .flex()
        .flex_col()
        .flex_1()
        .overflow_hidden()
        .child(header)
        .child(list)
        .into_any_element()
}
