use crate::app::MangaRemakeApp;
use crate::state::{ActiveTab, AppState, MatchFilter};
use crate::thumbs::ThumbCache;
use crate::views::sidebar::ThemePalette;
use gpui::{div, img, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton, SharedString};
use manga_core::config::{AlignMode, BlendMode, OutputMode};
use manga_core::domain::{AlignmentQualityGrade, PageOutcomeStatus};
use manga_core::matcher::MatchSource;

pub(crate) fn visible_pairs(state: &AppState) -> Vec<usize> {
    let mut indices: Vec<_> = state
        .match_items
        .iter()
        .enumerate()
        .filter(|(idx, item)| match state.match_filter {
            MatchFilter::All => true,
            MatchFilter::Review => {
                !state.excluded(item) && state.page_needs_review(*idx)
            }
            MatchFilter::Excluded => state.excluded(item),
            MatchFilter::Matched => !state.excluded(item) && item.match_page.is_some(),
            MatchFilter::Unmatched => !state.excluded(item) && item.match_page.is_none(),
        })
        .map(|(idx, _)| idx)
        .collect();
    if state.sort_anomalies {
        indices.sort_by(|&a, &b| {
            let rev_a = state.page_needs_review(a);
            let rev_b = state.page_needs_review(b);
            rev_b
                .cmp(&rev_a)
                .then_with(|| {
                    let mae_a = state.page_alignment_metrics(a).map(|m| m.mae_after);
                    let mae_b = state.page_alignment_metrics(b).map(|m| m.mae_after);
                    match (mae_a, mae_b) {
                        (Some(x), Some(y)) => y.total_cmp(&x),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => std::cmp::Ordering::Equal,
                    }
                })
                .then_with(|| a.cmp(&b))
        });
    } else if let Some(desc) = state.sort_scores {
        indices.sort_by(|&a, &b| {
            match (
                state.match_items[a].similarity,
                state.match_items[b].similarity,
            ) {
                (Some(x), Some(y)) => {
                    if desc {
                        y.total_cmp(&x)
                    } else {
                        x.total_cmp(&y)
                    }
                }
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some(_), None) => std::cmp::Ordering::Less,
                _ => std::cmp::Ordering::Equal,
            }
        });
    }
    indices
}

pub fn render_match_list(
    state: &AppState,
    pal: &ThemePalette,
    _thumb_cache: &mut ThumbCache,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let raw_count = state.raw_pages.len();
    let cand_count = state.candidate_pages.len();
    let total_count = state.match_items.len();
    let matched_count = state
        .match_items
        .iter()
        .filter(|i| i.match_page.is_some())
        .count();
    let match_rate = if total_count > 0 {
        (matched_count as f32 / total_count as f32) * 100.0
    } else {
        0.0
    };

    let raw_dir_name = state
        .config
        .match_to_dir
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "未选择".to_string());

    let align_short = match state.config.align_mode {
        AlignMode::Homography => "XFeat·H",
        AlignMode::Tps => "XFeat·TPS",
        AlignMode::DirectResize => "Resize",
    };
    let blend_short = match state.effective_blend() {
        BlendMode::Poisson => "Poisson",
        BlendMode::SoftAlpha => "Alpha",
    };
    let out_short = match state.effective_output() {
        OutputMode::DirectImage => "成图 + 轻量工程",
        OutputMode::NativePsd => "原生 PSD",
        OutputMode::LayeredFolder => "分层包",
        OutputMode::PhotoshopCompat => "兼容 PS",
    };

    let (page_title, primary_label) = match state.active_tab {
        ActiveTab::Match => ("匹配", "开始匹配"),
        ActiveTab::AutoRemake => ("重制", "批量导出（成图 + 工程）"),
        ActiveTab::PatchMask => ("贴图", match (state.patch_prepaint, state.patch_layers) {
            (true, false) => "导出预涂 PSD",
            (false, false) => "导出空白蒙版 PSD",
            (true, true) => "导出预涂分层包",
            (false, true) => "导出空白分层包",
        }),
        ActiveTab::BatchRename => ("命名", "重命名上层图并导出"),
    };

    let header_row = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .text_xl()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(rgb(pal.text_main))
                .child(page_title),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .when(
                    matches!(state.active_tab, ActiveTab::AutoRemake | ActiveTab::PatchMask)
                        && !state.run_state.is_running && state.failed_page_count() > 0,
                    |el| {
                        let ent = entity.clone();
                        let count = state.failed_page_count();
                        let force_no_mask = state.blank_patch();
                        el.child(
                            div()
                                .px(px(12.0))
                                .py(px(8.0))
                                .rounded(px(8.0))
                                .cursor_pointer()
                                .bg(rgb(pal.heat_low_bg))
                                .text_xs()
                                .text_color(rgb(pal.heat_low_text))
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
                .when(state.active_tab == ActiveTab::Match, |el| {
                    let ent_name = entity.clone();
                    let ent_order = entity.clone();
                    el.child(
                        div()
                            .px(px(12.0))
                            .py(px(8.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_hover))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child("按名字匹配")
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent_name.update(cx, |this, cx| {
                                    this.state.run_by_name_match();
                                    cx.notify();
                                });
                            }),
                    )
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(8.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_hover))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child("按页序配对")
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent_order.update(cx, |this, cx| {
                                    this.state.run_by_order_match();
                                    cx.notify();
                                });
                            }),
                    )
                })
                .when(
                    matches!(state.active_tab, ActiveTab::AutoRemake | ActiveTab::PatchMask)
                        && !state.blank_patch(),
                    |el| {
                        let ent = entity.clone();
                        let on = state.config.extract_non_white_text_alpha;
                        el.child(div()
                            .px(px(12.0)).py(px(8.0)).rounded(px(8.0)).cursor_pointer()
                            .bg(rgb(if on { pal.accent } else { pal.bg_hover }))
                            .text_xs().text_color(rgb(if on { pal.accent_text } else { pal.text_main }))
                            .child(if on { "补齐框外文字 · 开" } else { "补齐框外文字 · 关" })
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                let _ = ent.update(cx, |this, cx| {
                                    if this.state.run_state.is_running { return; }
                                    this.state.config.extract_non_white_text_alpha = !on;
                                    this.state.status_message = if on {
                                        "已关闭框外补检".into()
                                    } else {
                                        "已开启框外补检，请重新试做预览".into()
                                    };
                                    this.save_config();
                                    cx.notify();
                                });
                            }))
                    },
                )
                .when(
                    matches!(
                        state.active_tab,
                        ActiveTab::AutoRemake | ActiveTab::PatchMask
                    ),
                    |el| {
                        let ent = entity.clone();
                        let force_no_mask = state.blank_patch();
                        el.child(
                            div()
                                .px(px(16.0))
                                .py(px(8.0))
                                .rounded(px(8.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_main))
                                .child("图像编辑 / 预览")
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    let _ = ent.update(cx, |this, cx| {
                                        let row = this.state.selected_row.unwrap_or(0);
                                        this.state.run_preview_job(row, force_no_mask);
                                        cx.notify();
                                    });
                                }),
                        )
                    },
                )
                .child({
                    let ent = entity.clone();
                    let tab = state.active_tab;
                    div()
                        .px(px(16.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(rgb(pal.accent))
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.accent_text))
                        .child(primary_label)
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            let _ = ent.update(cx, |this, cx| {
                                match tab {
                                    ActiveTab::Match => this.state.run_match_job(),
                                    ActiveTab::AutoRemake => this.state.run_batch_job(false),
                                    ActiveTab::PatchMask => this.state.run_batch_job(this.state.blank_patch()),
                                    ActiveTab::BatchRename => this.state.run_rename_job(),
                                }
                                cx.notify();
                            });
                        })
                }),
        );

    let kpi_strip = div()
        .min_h(px(112.0))
        .w_full()
        .flex()
        .flex_row()
        .gap(px(16.0))
        .child(kpi_card(
            pal,
            "底图",
            format!("{raw_count}"),
            "页",
            raw_dir_name,
            None,
        ))
        .child(kpi_card(
            pal,
            "汉化",
            format!("{cand_count}"),
            "页",
            if state.config.match_from_son {
                "含子目录".to_string()
            } else {
                "单层目录".to_string()
            },
            None,
        ))
        .child(kpi_card(
            pal,
            "匹配率",
            format!("{match_rate:.1}"),
            "%",
            format!("{matched_count} / {total_count}"),
            Some((match_rate / 100.0).clamp(0.0, 1.0)),
        ))
        .child(kpi_card(
            pal,
            "对齐融合",
            align_short.to_string(),
            "",
            format!("{blend_short} · {out_short}"),
            None,
        ))
        .child(kpi_card(
            pal,
            "推理引擎",
            if state.config.use_gpu_directml {
                "DirectML".to_string()
            } else {
                "CPU".to_string()
            },
            "",
            format!(
                "{}/{} · {} ms",
                state.run_state.progress_done,
                state.run_state.progress_total,
                state.run_state.elapsed_ms
            ),
            None,
        ));

    let table_header = div()
        .h(px(36.0))
        .w_full()
        .px(px(16.0))
        .bg(rgb(pal.bg_panel))
        .border_b_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_row()
        .items_center()
        .text_xs()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(rgb(pal.text_subtle))
        .child(div().w(px(48.0)).child("#"))
        .child(div().flex_1().flex().justify_center().child("底图"))
        .child(
            div()
                .w(px(136.0))
                .flex()
                .justify_center()
                .child("相似度 / 复核"),
        )
        .child(div().flex_1().flex().justify_center().child("汉化图"))
        .child(div().w(px(112.0)).flex().justify_center().child("操作"));

    let indices = visible_pairs(state);
    let kept = state
        .match_items
        .iter()
        .filter(|i| match state.active_tab {
            ActiveTab::BatchRename => state.rename_included(i),
            _ => state.included(i),
        })
        .count();
    let rejected = state
        .match_items
        .iter()
        .filter(|i| state.excluded(i))
        .count();
    let mut tools = div()
        .flex()
        .items_center()
        .gap(px(8.))
        .px(px(12.))
        .h(px(40.))
        .flex_shrink_0();
    {
        let ent = entity.clone();
        tools = tools.child(
            div()
                .cursor_pointer()
                .text_xs()
                .px(px(8.))
                .py(px(4.))
                .rounded(px(6.))
                .bg(rgb(if state.sort_anomalies {
                    pal.accent
                } else {
                    pal.bg_hover
                }))
                .text_color(rgb(if state.sort_anomalies {
                    pal.accent_text
                } else {
                    pal.text_main
                }))
                .child("异常优先")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.sort_anomalies = !this.state.sort_anomalies;
                        if this.state.sort_anomalies {
                            this.state.sort_scores = None;
                        }
                        cx.notify();
                    });
                }),
        );
    }
    for (name, mode) in [
        ("页序", None),
        ("低分优先", Some(false)),
        ("高分优先", Some(true)),
    ] {
        let ent = entity.clone();
        tools = tools.child(
            div()
                .cursor_pointer()
                .text_xs()
                .px(px(8.))
                .py(px(4.))
                .rounded(px(6.))
                .bg(rgb(if !state.sort_anomalies && state.sort_scores == mode {
                    pal.accent
                } else {
                    pal.bg_hover
                }))
                .text_color(rgb(if !state.sort_anomalies && state.sort_scores == mode {
                    pal.accent_text
                } else {
                    pal.text_main
                }))
                .child(name)
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    let _ = ent.update(cx, |this, cx| {
                        this.state.sort_anomalies = false;
                        this.state.sort_scores = mode;
                        cx.notify();
                    });
                }),
        );
    }
    let ent = entity.clone();
    tools = tools
        .child(small_btn(
            pal,
            if state.large_pairs {
                "标准图"
            } else {
                "大图"
            },
            move |_, cx| {
                let _ = ent.update(cx, |this, cx| {
                    this.state.large_pairs = !this.state.large_pairs;
                    cx.notify();
                });
            },
        ))
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_subtle))
                .child(if state.active_tab == ActiveTab::BatchRename {
                    format!("导出 {kept} 页 · 已排除 {rejected} · 已有目录自动加序号")
                } else {
                    format!("将处理 {kept} · 已排除 {rejected}")
                }),
        );
    let list = if indices.is_empty() {
        None
    } else {
        let entity = entity.clone();
        let colors = pal.clone();
        let id = format!(
            "pairs-{}-{:?}-{:?}-{}",
            state.sort_anomalies, state.sort_scores, state.match_filter, state.large_pairs
        );
        Some(
            gpui::uniform_list(
                SharedString::from(id),
                indices.len(),
                move |range, _, cx| {
                    let app = entity.read(cx);
                    let state = &app.state;
                    let thumb_cache = &app.thumb_cache;
                    let pal = &colors;

                    let threshold = state.config.similar_threshold;
                    range
                        .filter_map(|pos| {
                            let idx = *indices.get(pos)?;
                            let item = state.match_items.get(idx)?;
                            let excluded = state.excluded(item);
                            let paired = item.match_page.is_some();
                            let kept = item.is_locked() && paired && !excluded;

                            let selected = state.selected_row == Some(idx);
                            let raw_thumb = thumb_cache.request(&item.raw_page);
                            let top_thumb = item
                                .match_page
                                .as_ref()
                                .and_then(|m| thumb_cache.request(m));

                            let raw_name: SharedString = item.raw_page.display_name.clone().into();
                            let top_name: SharedString = item
                                .match_page
                                .as_ref()
                                .map(|m| m.display_name.clone())
                                .unwrap_or_else(|| "未匹配".to_string())
                                .into();

                            let row_failure = state
                                .page_outcomes
                                .get(&idx)
                                .filter(|o| o.status == PageOutcomeStatus::Failed)
                                .map(|o| {
                                    o.message.clone().unwrap_or_else(|| "处理失败".to_string())
                                });
                            let (heat_bg, heat_fg) = if row_failure.is_some() {
                                (pal.heat_low_bg, pal.heat_low_text)
                            } else if item.match_page.is_none() {
                                (pal.heat_low_bg, pal.heat_low_text)
                            } else if state.page_needs_review(idx) {
                                (pal.heat_mid_bg, pal.heat_mid_text)
                            } else {
                                match (item.source, item.similarity) {
                                    (MatchSource::Auto, Some(sim)) if sim < threshold => {
                                        (pal.heat_low_bg, pal.heat_low_text)
                                    }
                                    (MatchSource::Auto, Some(sim)) if sim >= 0.85 => {
                                        (pal.heat_high_bg, pal.heat_high_text)
                                    }
                                    (MatchSource::Manual, _) => {
                                        (pal.heat_high_bg, pal.heat_high_text)
                                    }
                                    _ => (pal.heat_mid_bg, pal.heat_mid_text),
                                }
                            };

                            let sim_badge_text = item
                                .similarity
                                .map(|v| format!("{:.1}%", v * 100.0))
                                .unwrap_or_else(|| {
                                    if paired {
                                        "无评分".into()
                                    } else {
                                        "未匹配".into()
                                    }
                                });
                            let label = if excluded {
                                "已排除"
                            } else if row_failure.is_some() {
                                "处理失败"
                            } else if state.alignment_review(idx) {
                                "对齐需复核"
                            } else if kept {
                                "已锁定"
                            } else if state.page_needs_review(idx) {
                                "保留 · 建议复核"
                            } else if paired {
                                "默认保留"
                            } else {
                                "无配对"
                            };
                            let align_badge = state.page_alignment_metrics(idx).map(|m| {
                                let (text, bg, fg) = match m.quality_grade {
                                    AlignmentQualityGrade::Good => (
                                        format!("MAE {:.1}", m.mae_after),
                                        pal.heat_high_bg,
                                        pal.heat_high_text,
                                    ),
                                    AlignmentQualityGrade::Warning => (
                                        format!("MAE {:.1} · 复核", m.mae_after),
                                        pal.heat_mid_bg,
                                        pal.heat_mid_text,
                                    ),
                                    AlignmentQualityGrade::Poor => (
                                        format!("MAE {:.1} · 复核", m.mae_after),
                                        pal.heat_low_bg,
                                        pal.heat_low_text,
                                    ),
                                };
                                (text, bg, fg)
                            });
                            let reason_tags: Vec<String> = state
                                .page_review_reasons(idx)
                                .into_iter()
                                .filter(|r| {
                                    matches!(
                                        r.as_str(),
                                        "空蒙版" | "对齐回退" | "蒙版差异过大"
                                    )
                                })
                                .collect();
                            let reason_badge = if reason_tags.is_empty() {
                                None
                            } else {
                                Some(reason_tags.join(" · "))
                            };
                            let height = if state.large_pairs { 280.0 } else { 160.0 };
                            let ent_sel = entity.clone();
                            let ent_prev = entity.clone();
                            let ent_ovr = entity.clone();
                            let ent_clr = entity.clone();
                            let ent_clear = entity.clone();

                            Some(
                                div()
                                    .h(px(height + 54.0))
                                    .w_full()
                                    .px(px(12.0))
                                    .border_b_1()
                                    .border_color(rgb(pal.border_row))
                                    .bg(if selected {
                                        rgb(pal.bg_hover)
                                    } else {
                                        rgba(0x00000000)
                                    })
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .cursor_pointer()
                                    .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                        let _ = ent_sel.update(cx, |this, cx| {
                                            if this.state.selected_row != Some(idx) {
                                                this.state.selected_candidate = None;
                                            }
                                            this.state.selected_row = Some(idx);
                                            cx.notify();
                                        });
                                    })
                                    .child(
                                        div()
                                            .w(px(48.0))
                                            .text_xs()
                                            .font_family("Consolas")
                                            .text_color(rgb(pal.text_subtle))
                                            .child(format!("{:02}", idx + 1)),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap(px(8.0))
                                            .overflow_hidden()
                                            .child(mini_thumb(pal, raw_thumb, height, true))
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(pal.text_main))
                                                    .overflow_hidden()
                                                    .whitespace_nowrap()
                                                    .child(raw_name),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w(px(136.0))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .justify_center()
                                            .gap(px(2.0))
                                            .when_some(align_badge, |el, (text, bg, fg)| {
                                                el.child(
                                                    div()
                                                        .px(px(6.0))
                                                        .py(px(1.0))
                                                        .rounded(px(5.0))
                                                        .bg(rgb(bg))
                                                        .text_xs()
                                                        .font_family("Consolas")
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(rgb(fg))
                                                        .child(text),
                                                )
                                            })
                                            .when_some(reason_badge, |el, text| {
                                                el.child(
                                                    div()
                                                        .px(px(6.0))
                                                        .py(px(1.0))
                                                        .rounded(px(5.0))
                                                        .bg(rgb(pal.heat_mid_bg))
                                                        .text_xs()
                                                        .text_color(rgb(pal.heat_mid_text))
                                                        .child(text),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .px(px(8.0))
                                                    .py(px(2.0))
                                                    .rounded(px(6.0))
                                                    .bg(rgb(heat_bg))
                                                    .text_xs()
                                                    .font_family("Consolas")
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(heat_fg))
                                                    .child(sim_badge_text),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(if excluded {
                                                        pal.heat_low_text
                                                    } else if kept {
                                                        pal.heat_high_text
                                                    } else {
                                                        pal.text_subtle
                                                    }))
                                                    .child(label),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap(px(8.0))
                                            .overflow_hidden()
                                            .child(mini_thumb(pal, top_thumb, height, paired))
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(if item.match_page.is_some() {
                                                        rgb(pal.text_main)
                                                    } else {
                                                        rgb(pal.text_subtle)
                                                    })
                                                    .overflow_hidden()
                                                    .whitespace_nowrap()
                                                    .child(top_name),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w(px(112.0))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap(px(4.0))
                                            .child(small_btn(
                                                pal,
                                                if excluded { "恢复" } else { "排除" },
                                                move |_, cx| {
                                                    let _ = ent_clr.update(cx, |this, cx| {
                                                        if excluded {
                                                            this.state.restore_pair(idx);
                                                        } else {
                                                            this.state.exclude_pair(idx);
                                                        }
                                                        cx.notify();
                                                    });
                                                },
                                            ))
                                            .when(paired, |el| {
                                                el.child(small_btn(
                                                    pal,
                                                    "预览",
                                                    move |_win, cx| {
                                                        let _ = ent_prev.update(cx, |this, cx| {
                                                            if this.state.selected_row != Some(idx)
                                                            {
                                                                this.state.selected_candidate =
                                                                    None;
                                                            }
                                                            this.state.selected_row = Some(idx);
                                                            this.state.run_preview_job(idx, this.state.blank_patch());
                                                            cx.notify();
                                                        });
                                                    },
                                                ))
                                            })
                                            .child(small_btn(
                                                pal,
                                                if paired { "换图" } else { "手动配对" },
                                                move |_, cx| {
                                                    let _ = ent_ovr.update(cx, |this, cx| {
                                                        this.state.begin_pairing(idx);
                                                        cx.notify();
                                                    });
                                                },
                                            ))
                                            .child(small_btn(
                                                pal,
                                                "解除配对",
                                                move |_win, cx| {
                                                    let _ = ent_clear.update(cx, |this, cx| {
                                                        this.state.clear_match_row(idx);
                                                        cx.notify();
                                                    });
                                                },
                                            )),
                                    )
                                    .into_any_element(),
                            )
                        })
                        .collect()
                },
            )
            .flex_1()
            .w_full()
            .into_any_element(),
        )
    };
    let empty_card = div()
        .flex_1()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(12.0))
        .p(px(28.0))
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_main))
                .child("尚未加载匹配队列"),
        )
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child("选择底图与上层图目录后开始匹配，或使用右侧抽屉调整参数"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .gap(px(8.0))
                .child({
                    let ent = entity.clone();
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .border_1()
                        .border_color(rgb(pal.border))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("选择底图文件夹")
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
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .bg(rgb(pal.bg_hover))
                        .border_1()
                        .border_color(rgb(pal.border))
                        .text_xs()
                        .text_color(rgb(pal.text_main))
                        .child("选择上层图文件夹")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            let _ = ent.update(cx, |this, cx| {
                                this.state.pick_folder_for_top();
                                cx.notify();
                            });
                        })
                })
                .child({
                    let ent = entity;
                    div()
                        .px(px(14.0))
                        .py(px(7.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .bg(rgb(pal.accent))
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.accent_text))
                        .child("开始匹配")
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            let _ = ent.update(cx, |this, cx| {
                                this.state.run_match_job();
                                cx.notify();
                            });
                        })
                }),
        )
        .into_any_element();

    let empty_card = if !state.match_items.is_empty() && list.is_none() {
        div()
            .p(px(24.))
            .text_color(rgb(pal.text_subtle))
            .child("当前筛选下没有页面")
            .into_any_element()
    } else {
        empty_card
    };
    let table_card = div()
        .flex_1()
        .w_full()
        .bg(rgb(pal.bg_panel))
        .rounded(px(14.0))
        .flex()
        .flex_col()
        .overflow_hidden()
        .child(tools)
        .child(table_header)
        .child(list.unwrap_or(empty_card));

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .overflow_hidden()
        .child(header_row)
        .child(kpi_strip)
        .child(table_card)
        .into_any_element()
}

fn kpi_card(
    pal: &ThemePalette,
    label: &'static str,
    value: String,
    unit: &'static str,
    subtitle: String,
    progress: Option<f32>,
) -> impl IntoElement {
    div()
        .flex_1()
        .h_full()
        .p(px(16.0))
        .bg(rgb(pal.bg_card))
        .rounded(px(12.0))
        .flex()
        .flex_col()
        .gap(px(8.0))
        .child(div().text_xs().text_color(rgb(pal.text_muted)).child(label))
        .child(
            div()
                .flex()
                .flex_row()
                .items_end()
                .gap(px(4.0))
                .child(
                    div()
                        .text_2xl()
                        .line_height(px(28.0))
                        .font_family("Consolas")
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(pal.text_main))
                        .child(value),
                )
                .when(!unit.is_empty(), |el| {
                    el.child(
                        div()
                            .pb(px(3.0))
                            .text_xs()
                            .line_height(px(14.0))
                            .text_color(rgb(pal.text_subtle))
                            .child(unit),
                    )
                }),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_xs()
                        .font_family("Consolas")
                        .text_color(rgb(pal.text_subtle))
                        .overflow_hidden()
                        .child(subtitle),
                )
                .when_some(progress, |el, ratio| {
                    let clamped = ratio.clamp(0.0, 1.0);
                    el.child(
                        div()
                            .w_full()
                            .h(px(2.0))
                            .rounded(px(1.0))
                            .bg(rgb(pal.border))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .w(gpui::relative(clamped))
                                    .bg(rgb(pal.accent)),
                            ),
                    )
                }),
        )
}

fn mini_thumb(
    pal: &ThemePalette,
    render_img: Option<std::sync::Arc<gpui::RenderImage>>,
    height: f32,
    paired: bool,
) -> impl IntoElement {
    let el = div()
        .w_full()
        .h(px(height))
        .flex_shrink_0()
        .rounded(px(6.0))
        .bg(rgb(pal.bg_input))
        .overflow_hidden()
        .flex()
        .items_center()
        .justify_center();

    if let Some(ri) = render_img {
        el.child(
            img(ri)
                .object_fit(gpui::ObjectFit::Contain)
                .w_full()
                .h_full(),
        )
    } else {
        el.child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_subtle))
                .child(if paired { "加载中…" } else { "无配对" }),
        )
    }
}

fn small_btn(
    pal: &ThemePalette,
    label: &'static str,
    on_click: impl Fn(&mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(8.0))
        .cursor_pointer()
        .bg(rgb(pal.bg_hover))
        .text_xs()
        .text_color(rgb(pal.text_main))
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            on_click(win, cx);
        })
}
