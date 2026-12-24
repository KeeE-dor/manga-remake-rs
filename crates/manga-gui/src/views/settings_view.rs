use crate::app::MangaRemakeApp;
use crate::state::{AppState, SettingsSection};
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton};
use manga_core::config::{AlignMode, BlendMode, MatcherModel, OutputFormat, OutputMode, SegmentModel};

pub fn render_settings_view(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let tabs = [
        (SettingsSection::Models, "模型与设备"),
        (SettingsSection::Match, "目录与匹配"),
        (SettingsSection::AlignSegment, "对齐与分割"),
        (SettingsSection::Enhance, "校色与增强"),
        (SettingsSection::ExportRename, "导出与命名"),
    ];

    // Bilibili-inspired borderless flexible horizontal navigation bar with crisp active underline
    let nav_bar = div()
        .w_full()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(28.0))
        .pb(px(10.0))
        .border_b_1()
        .border_color(rgb(pal.border))
        .children(tabs.iter().map(|&(sec, label)| {
            let active = state.settings_section == sec;
            let ent = entity.clone();
            div()
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(6.0))
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.settings_section = sec;
                        cx.notify();
                    });
                })
                .child(
                    div()
                        .text_sm()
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
                .child(
                    div()
                        .w(px(24.0))
                        .h(px(2.0))
                        .rounded(px(1.0))
                        .bg(if active {
                            rgb(pal.accent)
                        } else {
                            rgba(0x00000000)
                        }),
                )
        }));

    let content = match state.settings_section {
        SettingsSection::Models => render_models_section(state, pal, entity),
        SettingsSection::Match => render_match_section(state, pal, entity),
        SettingsSection::AlignSegment => render_align_segment_section(state, pal, entity),
        SettingsSection::Enhance => render_enhance_section(state, pal, entity),
        SettingsSection::ExportRename => render_export_rename_section(state, pal, entity),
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
                        .pb(px(24.0))
                        .child(content),
                ),
        )
        .into_any_element()
}

fn render_models_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let mut model_rows: Vec<AnyElement> = Vec::new();
    let statuses = state.model_device_statuses();
    let total = statuses.len();
    for (idx, st) in statuses.into_iter().enumerate() {
        let (badge_bg, badge_fg) = if !st.file_ready {
            (pal.heat_low_bg, pal.heat_low_text)
        } else if st.is_fallback {
            (pal.heat_mid_bg, pal.heat_mid_text)
        } else {
            (pal.heat_high_bg, pal.heat_high_text)
        };
        let subtitle = st.device_warning.unwrap_or_else(|| {
            if st.file_ready {
                "权重校验正常，按需加载运行".to_string()
            } else {
                "模型文件缺失或校验未通过，请检查 models 目录".to_string()
            }
        });
        model_rows.push(setting_row(
            pal,
            &st.label,
            &subtitle,
            idx + 1 < total,
            div()
                .px(px(10.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .bg(rgb(badge_bg))
                .text_xs()
                .font_family("Consolas")
                .text_color(rgb(badge_fg))
                .child(st.device_label)
                .into_any_element(),
        ));
    }

    let device_group = setting_group(
        pal,
        "推理加速",
        vec![setting_toggle_row(
            pal,
            "DirectML GPU 加速",
            "启用显卡加速 ONNX 模型推理；关闭则使用纯 CPU 运行",
            state.config.use_gpu_directml,
            false,
            entity,
            |this| {
                this.state.config.use_gpu_directml = !this.state.config.use_gpu_directml;
            },
        )],
    );

    let models_group = setting_group(pal, "已注册模型状态", model_rows);

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(device_group)
        .child(models_group)
        .into_any_element()
}

fn render_match_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let model_label = match state.config.matcher_model {
        MatcherModel::ResNet50 => "ResNet50",
        MatcherModel::Dinov2 => "DINOv2（推荐）",
    };
    let th = state.config.similar_threshold;
    let ent_dec = entity.clone();
    let ent_inc = entity.clone();

    let scan_group = setting_group(
        pal,
        "目录扫描",
        vec![setting_toggle_row(
            pal,
            "包含子目录",
            "递归扫描底图与汉化目录下的所有章节子文件夹",
            state.config.match_from_son,
            false,
            entity.clone(),
            |this| {
                this.state.config.match_from_son = !this.state.config.match_from_son;
            },
        )],
    );

    let match_group = setting_group(
        pal,
        "匹配算法与阈值",
        vec![
            setting_toggle_row(
                pal,
                "匈牙利全局一对一匹配",
                "开启时全局最优一对一分配；关闭时允许一张顶图自动匹配多张底图",
                state.config.use_hungarian_matching,
                true,
                entity.clone(),
                |this| {
                    this.state.config.use_hungarian_matching =
                        !this.state.config.use_hungarian_matching;
                },
            ),
            setting_select_row(
                pal,
                "特征提取模型",
                "DINOv2 对彩页、不同裁切和画质差异的语义匹配更稳健",
                model_label,
                true,
                entity,
                |this| {
                    this.state.config.matcher_model = match this.state.config.matcher_model {
                        MatcherModel::ResNet50 => MatcherModel::Dinov2,
                        MatcherModel::Dinov2 => MatcherModel::ResNet50,
                    };
                },
            ),
            setting_row(
                pal,
                "最低匹配阈值",
                "相似度低于此分数的页面将保持未匹配，避免错误配对",
                false,
                stepper_control(
                    pal,
                    format!("{th:.2}"),
                    move |cx| {
                        let _ = ent_dec.update(cx, |this, cx| {
                            this.state.config.similar_threshold =
                                (this.state.config.similar_threshold - 0.05).clamp(0.10, 0.99);
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        let _ = ent_inc.update(cx, |this, cx| {
                            this.state.config.similar_threshold =
                                (this.state.config.similar_threshold + 0.05).clamp(0.10, 0.99);
                            this.save_config();
                            cx.notify();
                        });
                    },
                ),
            ),
        ],
    );

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(scan_group)
        .child(match_group)
        .into_any_element()
}

fn render_align_segment_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let align_label = match state.config.align_mode {
        AlignMode::DirectResize => "DirectResize（仅缩放）",
        AlignMode::Homography => "XFeat 透视对齐",
        AlignMode::Tps => "XFeat TPS 非刚性",
    };
    let seg_label = match state.config.segment_model {
        SegmentModel::HybridTextBubble => "Hybrid（综合文字+气泡）",
        SegmentModel::ResNetUNet => "UNet 气泡分割",
        SegmentModel::ComicTextDetector => "CTD 文字检测",
    };
    let koharu_on =
        state.config.koharu_layout && state.config.segment_model == SegmentModel::HybridTextBubble;

    let ent_mae_dec = entity.clone();
    let ent_mae_inc = entity.clone();
    let ent_c_dec = entity.clone();
    let ent_c_inc = entity.clone();
    let ent_f_dec = entity.clone();
    let ent_f_inc = entity.clone();

    let highres_group = setting_group(
        pal,
        "高清直覆核心",
        vec![
            setting_toggle_row(
                pal,
                "Koharu 高清直覆",
                "直接用对齐后的汉化图像素覆盖原图，自动双尺度检测，跳过校色、超分与羽化",
                koharu_on,
                true,
                entity.clone(),
                |this| {
                    let cfg = &mut this.state.config;
                    cfg.koharu_layout =
                        !(cfg.koharu_layout && cfg.segment_model == SegmentModel::HybridTextBubble);
                    if cfg.koharu_layout {
                        cfg.segment_model = SegmentModel::HybridTextBubble;
                        cfg.extract_non_white_text_alpha = true;
                        cfg.preserve_bubble_border = true;
                    }
                },
            ),
            setting_toggle_row(
                pal,
                "RoMa V2 分镜精校准",
                "对每个分镜独立计算残余微移，仅在误差真实降低时生效（需开启 Koharu）",
                state.config.roma_refine,
                false,
                entity.clone(),
                |this| {
                    this.state.config.roma_refine = !this.state.config.roma_refine;
                },
            ),
        ],
    );

    let align_group = setting_group(
        pal,
        "几何对齐",
        vec![
            setting_select_row(
                pal,
                "对齐模式",
                "裁切完全一致选 Resize；存在白边差异或轻度歪斜选 XFeat 透视对齐",
                align_label,
                true,
                entity.clone(),
                |this| {
                    this.state.config.align_mode = match this.state.config.align_mode {
                        AlignMode::DirectResize => AlignMode::Homography,
                        AlignMode::Homography => AlignMode::Tps,
                        AlignMode::Tps => AlignMode::DirectResize,
                    };
                },
            ),
            setting_toggle_row(
                pal,
                "局部非刚性网格微调",
                "在全局对齐后做局部网格微调；开启 RoMa V2 时通常无需重复开启",
                state.config.enable_nonrigid_refine,
                true,
                entity.clone(),
                |this| {
                    this.state.config.enable_nonrigid_refine =
                        !this.state.config.enable_nonrigid_refine;
                },
            ),
            setting_row(
                pal,
                "对齐复核 MAE 阈值",
                "对齐误差超过此值将标记为需复核，严重错位时自动保护原图不盲目覆盖",
                false,
                stepper_control(
                    pal,
                    format!("{:.1}", state.config.align_review_mae_threshold),
                    move |cx| {
                        let _ = ent_mae_dec.update(cx, |this, cx| {
                            this.state.config.align_review_mae_threshold =
                                (this.state.config.align_review_mae_threshold - 2.0)
                                    .clamp(6.0, 60.0);
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        let _ = ent_mae_inc.update(cx, |this, cx| {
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
    );

    let seg_group = setting_group(
        pal,
        "文字分割与蒙版细节",
        vec![
            setting_select_row(
                pal,
                "分割模型",
                "Hybrid 同时结合文字检测与气泡分割，覆盖最全面",
                seg_label,
                true,
                entity.clone(),
                |this| {
                    this.state.config.segment_model = match this.state.config.segment_model {
                        SegmentModel::HybridTextBubble => SegmentModel::ResNetUNet,
                        SegmentModel::ResNetUNet => SegmentModel::ComicTextDetector,
                        SegmentModel::ComicTextDetector => SegmentModel::HybridTextBubble,
                    };
                },
            ),
            setting_toggle_row(
                pal,
                "滑窗切片补检",
                "高分辨率整页自动分块推理取并集，防止小字、注音和拟声词遗漏",
                state.config.tiled_inference,
                true,
                entity.clone(),
                |this| {
                    this.state.config.tiled_inference = !this.state.config.tiled_inference;
                },
            ),
            setting_toggle_row(
                pal,
                "补齐框外文字",
                "自动检测并覆盖气泡外的手写拟声词、旁白与小字",
                state.config.extract_non_white_text_alpha,
                true,
                entity.clone(),
                |this| {
                    this.state.config.extract_non_white_text_alpha =
                        !this.state.config.extract_non_white_text_alpha;
                },
            ),
            setting_toggle_row(
                pal,
                "保护气泡边框与画面线稿",
                "尽量保留高清原图的共有黑线与气泡外框，不发虚",
                state.config.preserve_bubble_border,
                true,
                entity.clone(),
                |this| {
                    this.state.config.preserve_bubble_border =
                        !this.state.config.preserve_bubble_border;
                },
            ),
            setting_row(
                pal,
                "蒙版收缩 (px)",
                "非高清直覆模式下的蒙版边缘收缩像素（直覆模式默认 0）",
                true,
                stepper_control(
                    pal,
                    format!("{}", state.config.selection_contract),
                    move |cx| {
                        let _ = ent_c_dec.update(cx, |this, cx| {
                            this.state.config.selection_contract =
                                this.state.config.selection_contract.saturating_sub(1);
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        let _ = ent_c_inc.update(cx, |this, cx| {
                            this.state.config.selection_contract =
                                (this.state.config.selection_contract + 1).min(20);
                            this.save_config();
                            cx.notify();
                        });
                    },
                ),
            ),
            setting_row(
                pal,
                "蒙版羽化 (px)",
                "非高清直覆模式下的蒙版边缘羽化半径（直覆模式默认 0.0）",
                true,
                stepper_control(
                    pal,
                    format!("{:.1}", state.config.selection_feather),
                    move |cx| {
                        let _ = ent_f_dec.update(cx, |this, cx| {
                            this.state.config.selection_feather =
                                (this.state.config.selection_feather - 0.5).max(0.0);
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        let _ = ent_f_inc.update(cx, |this, cx| {
                            this.state.config.selection_feather =
                                (this.state.config.selection_feather + 0.5).min(15.0);
                            this.save_config();
                            cx.notify();
                        });
                    },
                ),
            ),
            setting_toggle_row(
                pal,
                "MangaJaNai 2x 气泡超分",
                "仅非高清直覆模式下生效；高清直覆已保留原图画质建议关闭",
                state.config.enable_bubble_upscale,
                false,
                entity,
                |this| {
                    this.state.config.enable_bubble_upscale =
                        !this.state.config.enable_bubble_upscale;
                },
            ),
        ],
    );

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(highres_group)
        .child(align_group)
        .child(seg_group)
        .into_any_element()
}

fn render_enhance_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let blur_on = state.config.blur_filter.radius > 0;
    let levels_on = state.config.color_level.black > 0
        || state.config.color_level.white < 255
        || (state.config.color_level.gray - 1.0).abs() > 1e-4;
    let usm_on = state.config.usm_filter.quantity > 0.0;

    setting_group(
        pal,
        "图像校色与滤镜（开启 Koharu 高清直覆时自动跳过）",
        vec![
            setting_toggle_row(
                pal,
                "自动灰度",
                "将页面转为灰度图（含彩页的漫画请务必关闭）",
                state.config.auto_gray,
                true,
                entity.clone(),
                |this| {
                    this.state.config.auto_gray = !this.state.config.auto_gray;
                },
            ),
            setting_toggle_row(
                pal,
                "自动校色",
                "对齐上层汉化图与底图的明暗对比度",
                state.config.auto_color,
                true,
                entity.clone(),
                |this| {
                    this.state.config.auto_color = !this.state.config.auto_color;
                },
            ),
            setting_toggle_row(
                pal,
                "表面模糊",
                "轻度去噪平滑（可能影响网点颗粒感，高清原图建议关闭）",
                blur_on,
                true,
                entity.clone(),
                |this| {
                    this.state.config.blur_filter.radius =
                        if this.state.config.blur_filter.radius > 0 {
                            0
                        } else {
                            3
                        };
                },
            ),
            setting_toggle_row(
                pal,
                "色阶调整",
                "微调黑白场与中间调对比",
                levels_on,
                true,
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
            ),
            setting_toggle_row(
                pal,
                "USM 锐化",
                "增强文字与线条锐度",
                usm_on,
                false,
                entity,
                |this| {
                    this.state.config.usm_filter.quantity =
                        if this.state.config.usm_filter.quantity > 0.0 {
                            0.0
                        } else {
                            0.8
                        };
                },
            ),
        ],
    )
}

fn render_export_rename_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let blend_label = match state.config.blend_mode {
        BlendMode::SoftAlpha => "Alpha 直接混合",
        BlendMode::Poisson => "Poisson 泊松融合",
    };
    let out_mode_label = match state.config.output_mode {
        OutputMode::DirectImage => "成图 + 轻量工程 (.mrp)",
        OutputMode::NativePsd => "五层原生 PSD",
        OutputMode::LayeredFolder => "分层目录包",
        OutputMode::PhotoshopCompat => "Photoshop 兼容模式",
    };
    let fmt_label = match state.config.output_format {
        OutputFormat::Png => "PNG（无损）",
        OutputFormat::Jpg => "JPG",
        OutputFormat::Webp => "WebP",
    };

    let has_custom_out = state.rename_output_dir.is_some();
    let out_label = state
        .rename_output_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "默认（同级 *_renamed 目录）".to_string());
    let pick_ent = entity.clone();
    let reset_ent = entity.clone();

    let editor_group = setting_group(
        pal,
        "编辑",
        vec![setting_toggle_row(
            pal,
            "切页自动保存",
            "切换页面时自动保存当前修改并更新成图",
            state.editor_auto_save_on_switch,
            false,
            entity.clone(),
            |this| {
                this.state.editor_auto_save_on_switch = !this.state.editor_auto_save_on_switch;
            },
        )],
    );

    let export_group = setting_group(
        pal,
        "重制导出",
        vec![
            setting_select_row(
                pal,
                "导出模式",
                "同时输出无损成图与工程文件",
                out_mode_label,
                true,
                entity.clone(),
                |this| {
                    this.state.cycle_output_mode();
                },
            ),
            setting_select_row(
                pal,
                "成图格式",
                "推荐使用无损 PNG 保留网点细节",
                fmt_label,
                true,
                entity.clone(),
                |this| {
                    this.state.cycle_output_format();
                },
            ),
            setting_select_row(
                pal,
                "融合方式",
                "高清直覆模式下自动逐像素直覆",
                blend_label,
                false,
                entity.clone(),
                |this| {
                    this.state.cycle_blend_mode();
                },
            ),
        ],
    );

    let rename_group = setting_group(
        pal,
        "批量命名",
        vec![
            setting_row(
                pal,
                "命名输出文件夹",
                &out_label,
                true,
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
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
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("恢复默认")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    let _ = reset_ent.update(cx, |this, cx| {
                                        this.state.rename_output_dir = None;
                                        cx.notify();
                                    });
                                }),
                        )
                    })
                    .into_any_element(),
            ),
            setting_toggle_row(
                pal,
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
        .child(editor_group)
        .child(export_group)
        .child(rename_group)
        .into_any_element()
}

/// Arke-inspired grouped settings container: small section heading + single rounded card with dividers.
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
                .overflow_hidden()
                .flex()
                .flex_col()
                .children(rows),
        )
        .into_any_element()
}

fn setting_row(
    pal: &ThemePalette,
    title: &str,
    subtitle: &str,
    has_divider: bool,
    control: AnyElement,
) -> AnyElement {
    let mut row = div()
        .w_full()
        .px(px(18.0))
        .py(px(14.0))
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
                .flex_col()
                .gap(px(3.0))
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(pal.text_main))
                        .child(title.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_subtle))
                        .child(subtitle.to_string()),
                ),
        )
        .child(div().flex_shrink_0().child(control));
    if has_divider {
        row = row.border_b_1().border_color(rgb(pal.border));
    }
    row.into_any_element()
}

fn setting_toggle_row(
    pal: &ThemePalette,
    title: &str,
    subtitle: &str,
    on: bool,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    toggle: impl Fn(&mut MangaRemakeApp) + 'static,
) -> AnyElement {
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
            let _ = entity.update(cx, |this, cx| {
                toggle(this);
                this.save_config();
                cx.notify();
            });
        })
        .into_any_element();

    setting_row(pal, title, subtitle, has_divider, switch)
}

fn setting_select_row(
    pal: &ThemePalette,
    title: &str,
    subtitle: &str,
    value_label: &str,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    on_click: impl Fn(&mut MangaRemakeApp) + 'static,
) -> AnyElement {
    let dropdown = div()
        .min_w(px(150.0))
        .px(px(12.0))
        .py(px(6.0))
        .rounded(px(6.0))
        .cursor_pointer()
        .bg(rgb(pal.bg_panel))
        .border_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_main))
                .child(value_label.to_string()),
        )
        .child(div().text_xs().text_color(rgb(pal.text_subtle)).child("▾"))
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            let _ = entity.update(cx, |this, cx| {
                on_click(this);
                this.save_config();
                cx.notify();
            });
        })
        .into_any_element();

    setting_row(pal, title, subtitle, has_divider, dropdown)
}

fn stepper_control(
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
