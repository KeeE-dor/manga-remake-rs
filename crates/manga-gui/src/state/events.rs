use super::*;

pub(crate) fn format_error_summary(msg: &str, max_chars: usize) -> String {
    let cleaned = msg.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = cleaned.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else {
        truncated
    }
}

impl AppState {
    pub fn poll_events(&mut self) -> bool {
        self.poll_channels()
    }

    pub fn poll_channels(&mut self) -> bool {
        let mut changed = false;
        while let Ok(ev) = self.runtime.event_rx.try_recv() {
            match ev {
                WorkerEvent::FolderPicked { raw, result } => {
                    self.folder_pending = false;
                    changed = true;
                    match result {
                        Ok(Some(folder)) if !self.run_state.is_running => {
                            self.change_folder(folder, raw);
                            self.save_settings();
                            self.start_editor_queue_load_async();
                        }
                        Ok(Some(_)) => self.set_error("任务进行中，未更改目录"),
                        Ok(None) => (),
                        Err(e) => self.set_error(e),
                    }
                }
                WorkerEvent::RenameOutputFolderPicked(result) => {
                    self.folder_pending = false;
                    changed = true;
                    match result {
                        Ok(Some(folder)) if !self.run_state.is_running => {
                            self.rename_output_dir = Some(folder.clone());
                            self.clear_error();
                            self.status_message =
                                format!("已设置命名输出文件夹：{}", folder.display());
                            self.env_health_status_active = false;
                        }
                        Ok(_) => {}
                        Err(msg) => {
                            self.set_error(msg.clone());
                            self.status_message = format!("错误：{msg}");
                            self.env_health_status_active = false;
                        }
                    }
                }
                WorkerEvent::CapabilitiesProbed(caps) => {
                    self.runtime.capabilities = caps;
                    self.runtime.editor_worker_tx = None;
                    self.runtime.editor_worker_cfg_key = None;
                    self.runtime.editor_remake_tx = None;
                    self.runtime.editor_remake_cfg_key = None;
                    changed = true;
                }
                WorkerEvent::EnvHealthChecked(result) => {
                    if !self.run_state.is_running {
                        match result {
                            Ok(_) => {
                                let is_stale_env_err = self.error_message.is_some()
                                    && self.error_source == ErrorSource::EnvHealth;
                                if is_stale_env_err || self.error_message.is_none() {
                                    changed = true;
                                    if is_stale_env_err {
                                        self.clear_error();
                                    }
                                    if self.env_health_status_active {
                                        self.status_message =
                                            "环境就绪 · Koharu + RoMa 可用".to_string();
                                        self.env_health_status_active = true;
                                    }
                                }
                            }
                            Err(msg) => {
                                if self.model_download_status.is_none()
                                    && self.error_message.is_none()
                                {
                                    changed = true;
                                    #[cfg(target_os = "macos")]
                                    let err_msg = format!("未检测到 Koharu Python 环境，将自动使用纯本地 CTD 模式运行（如需完整 Koharu+RoMa 精度，可运行附带的 setup_macos_python.sh）：{msg}");
                                    #[cfg(not(target_os = "macos"))]
                                    let err_msg = format!("环境体检未通过：{msg}");
                                    self.error_message = Some(err_msg);
                                    self.error_source = ErrorSource::EnvHealth;
                                    #[cfg(target_os = "macos")]
                                    let status_msg = format!("纯本地 CTD 模式：{msg}");
                                    #[cfg(not(target_os = "macos"))]
                                    let status_msg = format!("环境缺失：{msg}");
                                    self.status_message = status_msg;
                                    self.env_health_status_active = true;
                                }
                            }
                        }
                    }
                }
                WorkerEvent::ModelDownloadProgress {
                    done,
                    total,
                    filename,
                } => {
                    changed = true;
                    let idx = done + 1;
                    self.model_download_status = Some(format!("下载模型 {idx}/{total}"));
                    self.status_message = format!("正在下载模型 ({idx}/{total})：{filename}");
                    self.env_health_status_active = false;
                }
                WorkerEvent::ModelDownloadFinished {
                    downloaded,
                    failed,
                    capabilities,
                } => {
                    changed = true;
                    self.runtime.capabilities = capabilities;
                    self.runtime.editor_worker_tx = None;
                    self.runtime.editor_worker_cfg_key = None;
                    self.runtime.editor_remake_tx = None;
                    self.runtime.editor_remake_cfg_key = None;
                    self.model_download_status = None;
                    self.model_download_active = false;
                    if failed.is_empty() {
                        self.clear_error();
                        self.status_message = format!("模型下载完成（共 {downloaded} 个）");
                    } else {
                        let failed_names: Vec<&str> = failed.iter().map(|(f, _)| f.as_str()).collect();
                        let first_detail = format!("{}: {}", failed[0].0, failed[0].1);
                        self.status_message = format!(
                            "模型下载部分失败（成功 {downloaded}，失败 {}：{}）",
                            failed.len(),
                            failed_names.join("、")
                        );
                        self.set_error(format!(
                            "模型下载失败（{} 个）：{}",
                            failed.len(),
                            first_detail
                        ));
                    }
                    self.env_health_status_active = false;
                    let health_tx = self.runtime.event_tx.clone();
                    let _ = std::thread::Builder::new()
                        .name("env-health-check".into())
                        .spawn(move || {
                            let res = manga_core::layout_worker::check_environment_health();
                            let _ = health_tx.send(WorkerEvent::EnvHealthChecked(res));
                        });
                }
                WorkerEvent::MatchProgress(prog) => {
                    changed = true;
                    self.run_state.progress_done = prog.done;
                    self.run_state.progress_total = prog.total;
                    self.run_state.current_name = prog.stage;
                }
                WorkerEvent::MatchFinished {
                    raw_pages,
                    candidate_pages,
                    items,
                    saved_rows,
                    similarity_matrix,
                    cache_hits,
                    cache_total,
                    elapsed_ms,
                } => {
                    changed = true;
                    self.raw_pages = raw_pages;
                    self.candidate_pages = candidate_pages;
                    self.cached_similarity_matrix = Some(similarity_matrix);
                    let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                    self.reset_batch_history();
                    self.reset_editor_remake_queue();
                    self.invalidate_editor_preview_all();
                    self.cancel_background_pair_scoring();
                    self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
                    self.editor_queue_loading = false;
                    self.editor_saved_rows = saved_rows;
                    self.selected_candidate = None;
                    self.selected_rows.clear();
                    self.selection_anchor = None;
                    self.match_items = items;
                    self.match_stats = MatchStats::from_items(&self.match_items);
                    self.selected_row = if self.match_items.is_empty() {
                        None
                    } else {
                        Some(0)
                    };
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    let cache_part = if cache_total > 0 {
                        format!(" · 缓存命中 {cache_hits}/{cache_total}")
                    } else {
                        String::new()
                    };
                    self.status_message = format!(
                        "匹配完成：{matched_cnt}/{} 页（自动 {} · 待复核 {} · 人工 {}{} · 耗时 {elapsed_ms} ms）",
                        self.match_items.len(),
                        self.match_stats.auto_accepted_count,
                        self.match_stats.needs_review_count,
                        self.match_stats.manual_count,
                        cache_part,
                    );
                    self.persist_match_state();
                }
                WorkerEvent::SimpleMatchFinished {
                    by_name,
                    raw_pages,
                    candidate_pages,
                    items,
                    saved_rows,
                    elapsed_ms,
                } => {
                    changed = true;
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                    let total = items.len();
                    self.raw_pages = raw_pages;
                    self.candidate_pages = candidate_pages;
                    self.reset_batch_history();
                    self.reset_editor_remake_queue();
                    self.invalidate_editor_preview_all();
                    self.editor_saved_rows = saved_rows;
                    self.selected_candidate = None;
                    self.selected_rows.clear();
                    self.selection_anchor = None;
                    self.match_items = items;
                    self.cached_similarity_matrix = None;
                    self.match_stats = MatchStats::from_items(&self.match_items);
                    self.selected_row = if self.match_items.is_empty() {
                        None
                    } else {
                        Some(0)
                    };
                    self.editor_queue_loading = false;
                    self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
                    self.status_message = if by_name {
                        format!(
                            "按名字匹配完成：{matched_cnt}/{total} 页（仅匹配同名文件，忽略后缀 · 耗时 {elapsed_ms} ms）"
                        )
                    } else {
                        format!(
                            "按页数匹配完成：{matched_cnt}/{total} 页（无模型分数，待人工复核 · 耗时 {elapsed_ms} ms）"
                        )
                    };
                    self.persist_match_state();
                    self.start_background_pair_scoring();
                }
                WorkerEvent::PairScoresUpdated { seq, scores } => {
                    if seq != self.score_seq {
                        continue;
                    }
                    let mut applied = false;
                    for (row_idx, raw_path, raw_region, match_path, match_region, score) in scores {
                        if let Some(item) = self.match_items.get_mut(row_idx) {
                            let raw_ok =
                                item.raw_page.path == raw_path && item.raw_page.region == raw_region;
                            let match_ok = item.match_page.as_ref().is_some_and(|mp| {
                                mp.path == match_path && mp.region == match_region
                            });
                            if raw_ok && match_ok {
                                item.similarity = Some(score);
                                self.scoring_rows.remove(&row_idx);
                                applied = true;
                            }
                        }
                    }
                    if applied {
                        changed = true;
                        self.persist_match_state();
                    }
                }
                WorkerEvent::PairScoresFinished { seq } => {
                    if seq == self.score_seq && !self.scoring_rows.is_empty() {
                        self.scoring_rows.clear();
                        changed = true;
                    }
                }
                WorkerEvent::BatchProgress { job_id, progress } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    self.run_state.progress_done = progress.done;
                    self.run_state.progress_total = progress.total;
                    self.run_state.current_name = progress.current_name;
                    self.run_state.elapsed_ms = progress.elapsed_ms;
                }
                WorkerEvent::BatchPageFinished {
                    job_id,
                    row_idx,
                    outcome,
                    reports,
                    mrp_saved,
                    issue_pixel_count,
                } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    self.page_outcomes.insert(row_idx, outcome);
                    if !reports.is_empty() {
                        self.page_reports.insert(row_idx, reports);
                    }
                    if let Some(px) = issue_pixel_count {
                        self.editor_issue_pixels.insert(row_idx, px);
                    }
                    if mrp_saved {
                        if let Some(item) = self.match_items.get(row_idx) {
                            let mrp_existing = resolve_existing_project_path(
                                &self.config.match_to_dir,
                                &item.raw_page,
                            );
                            let mrp_canonical =
                                project_path_for_page(&self.config.match_to_dir, &item.raw_page);
                            if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
                                if pending.get(&mrp_existing).is_some_and(|s| s.save_failed) {
                                    pending.remove(&mrp_existing);
                                }
                                if mrp_canonical != mrp_existing
                                    && pending.get(&mrp_canonical).is_some_and(|s| s.save_failed)
                                {
                                    pending.remove(&mrp_canonical);
                                }
                            }
                        }
                        self.editor_saved_rows.insert(row_idx);
                        self.bump_prefetch_gen();
                        self.evict_editor_prefetch_row(row_idx);
                        let stale_clean_preview = self
                            .preview
                            .as_ref()
                            .and_then(|p| p.editor.as_ref())
                            .is_some_and(|ed| ed.row_idx == row_idx && !ed.dirty);
                        if stale_clean_preview {
                            if let Some(old) = self.preview.take() {
                                self.queue_drop_preview(old);
                            }
                            self.preview_open = false;
                            if self.active_tab == ActiveTab::Editor {
                                self.open_editor_row_if_remade(row_idx);
                            }
                        } else if self.active_tab == ActiveTab::Editor
                            && self.preview.is_none()
                            && (self.selected_row == Some(row_idx) || self.selected_row.is_none())
                        {
                            self.open_editor_row_if_remade(row_idx);
                        }
                    }
                }
                WorkerEvent::BatchCancelled { job_id, elapsed_ms } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    if self.batch_lifecycle != BatchLifecycleState::Cancelling {
                        if let Ok(c) = self
                            .batch_lifecycle
                            .transition(BatchLifecycleState::Cancelling)
                        {
                            self.batch_lifecycle = c;
                        }
                    }
                    if let Ok(done) = self
                        .batch_lifecycle
                        .transition(BatchLifecycleState::Cancelled)
                    {
                        self.batch_lifecycle = done;
                    }
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    self.status_message = format!("任务已在安全边界取消（耗时 {elapsed_ms} ms）");
                }
                WorkerEvent::BatchFinished {
                    job_id,
                    results,
                    outcomes,
                    final_state,
                    elapsed_ms,
                } => {
                    if job_id != self.active_job_id {
                        continue;
                    }
                    changed = true;
                    let count = results.len();
                    let failed_cnt = outcomes
                        .iter()
                        .filter(|o| o.status == PageOutcomeStatus::Failed)
                        .count();
                    let empty = outcomes
                        .iter()
                        .filter(|o| {
                            o.message
                                .as_deref()
                                .is_some_and(|msg| msg.split("; ").any(|code| code == WARN_MASK_EMPTY))
                        })
                        .count();
                    self.last_results = results;
                    self.run_state.is_running = false;
                    self.run_state.elapsed_ms = elapsed_ms;
                    if let Ok(next) = self.batch_lifecycle.transition(final_state) {
                        self.batch_lifecycle = next;
                    } else {
                        self.batch_lifecycle = final_state;
                    }
                    let first_failure = outcomes
                        .iter()
                        .find(|o| o.status == PageOutcomeStatus::Failed)
                        .and_then(|o| o.message.as_deref())
                        .map(|m| format_error_summary(m, 80))
                        .filter(|s| !s.is_empty());
                    self.status_message = if failed_cnt > 0 {
                        if let Some(reason) = first_failure.as_deref() {
                            format!(
                                "批量部分失败：成功 {count} 页 · 失败 {failed_cnt} 页（耗时 {elapsed_ms} ms）· 原因：{reason}"
                            )
                        } else {
                            format!(
                                "批量部分失败：成功 {count} 页 · 失败 {failed_cnt} 页（耗时 {elapsed_ms} ms）"
                            )
                        }
                    } else {
                        format!("批量合成完成：{count} 页（总耗时 {elapsed_ms} ms）")
                    };
                    if empty > 0 {
                        self.status_message
                            .push_str(&format!(" · {empty} 页自动蒙版为空，保留底图，请复核"));
                    }
                    self.env_health_status_active = false;
                }
                WorkerEvent::PreviewFinished { seq, mut data } => {
                    if seq != self.preview_seq {
                        continue;
                    }
                    changed = true;
                    self.preview_loading = false;
                    let title = data.title.clone();
                    let elapsed_ms = data.elapsed_ms;
                    let preview_owned = self.preview_owns_running;
                    self.preview_owns_running = false;
                    if preview_owned && !self.batch_lifecycle.is_active() {
                        self.run_state.is_running = false;
                        self.run_state.elapsed_ms = elapsed_ms;
                        self.status_message = format!("预览就绪：{title}（{elapsed_ms} ms）");
                    }
                    let loaded_row = data.editor.as_ref().map(|ed| ed.row_idx);
                    let mut dropped_issue = None;
                    if let Some(ed) = data.editor.as_mut() {
                        if self.editor_left_show_top
                            || self.editor_stage_layer == crate::editor::EditorStageLayer::Top
                        {
                            ed.ensure_top_image();
                        }
                        if self.show_mask_overlay {
                            let _ = ed.sync_dirty_mask_tiles();
                        }
                        if self.show_issue_overlay {
                            dropped_issue = ed.sync_issue_overlay();
                        }
                        self.editor_issue_pixels
                            .insert(ed.row_idx, ed.issue_pixel_count);
                    }
                    if let Some(old) = dropped_issue {
                        self.runtime.pending_drop_images.push(old);
                    }
                    if let Some(old) = self.preview.replace(data) {
                        self.queue_drop_preview(old);
                    }
                    self.preview_open = true;
                    if let Some(row_idx) = loaded_row {
                        self.prefetch_adjacent_editor_page(row_idx);
                    }
                }
                WorkerEvent::PreviewPrefetched {
                    match_epoch,
                    prefetch_gen,
                    row_idx,
                    data,
                } => {
                    let is_current = self
                        .preview
                        .as_ref()
                        .and_then(|p| p.editor.as_ref())
                        .is_some_and(|e| e.row_idx == row_idx);
                    if match_epoch == self.match_epoch
                        && prefetch_gen == self.editor_prefetch_gen
                        && !self.is_editor_row_remaking(row_idx)
                        && !self.is_editor_row_queued_for_remake(row_idx)
                        && row_idx < self.match_items.len()
                        && !is_current
                    {
                        let mut idx = 0;
                        while idx < self.editor_prefetch_cache.len() {
                            if self.editor_prefetch_cache[idx].0 == row_idx {
                                if let Some((_, old)) = self.editor_prefetch_cache.remove(idx) {
                                    self.queue_drop_preview(old);
                                }
                            } else {
                                idx += 1;
                            }
                        }
                        while self.editor_prefetch_cache.len() >= 2 {
                            if let Some((_, old)) = self.editor_prefetch_cache.pop_front() {
                                self.queue_drop_preview(old);
                            }
                        }
                        self.editor_prefetch_cache.push_back((row_idx, data));
                    } else {
                        self.queue_drop_preview(data);
                    }
                    if !self.runtime.pending_drop_images.is_empty() {
                        changed = true;
                    }
                }
                WorkerEvent::EditorPageSaved {
                    save_seq,
                    match_epoch,
                    row_idx,
                    png_path,
                    mrp_path,
                    issue_pixel_count,
                    result,
                } => {
                    changed = true;
                    self.editor_save_in_flight = self.editor_save_in_flight.saturating_sub(1);
                    match result {
                        Ok(()) => {
                            if match_epoch == self.match_epoch {
                                self.editor_last_saved_path = Some(png_path);
                                self.editor_issue_pixels.insert(row_idx, issue_pixel_count);
                                if let Some(ed) =
                                    self.preview.as_mut().and_then(|p| p.editor.as_mut())
                                {
                                    if ed.row_idx == row_idx && ed.issue_overlay_dirty && !ed.dirty
                                    {
                                        ed.issue_pixel_count = issue_pixel_count;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            if match_epoch == self.match_epoch {
                                if let Some(ed) =
                                    self.preview.as_mut().and_then(|p| p.editor.as_mut())
                                {
                                    if ed.row_idx == row_idx && save_seq >= ed.last_save_seq {
                                        ed.mark_dirty_after_save_error();
                                    }
                                }
                                if !mrp_path.is_file() {
                                    self.editor_saved_rows.remove(&row_idx);
                                }
                            }
                            self.error_message = Some(err.clone());
                            self.status_message = format!("导出失败：{err}");
                        }
                    }
                    self.dispatch_next_editor_remake();
                }
                WorkerEvent::EditorRemakePageFinished {
                    gen,
                    row_idx,
                    png_path,
                    issue_pixel_count,
                    data,
                    result,
                } => {
                    if gen != self.editor_remake_gen {
                        if let Some(stale) = data {
                            self.queue_drop_preview(stale);
                        }
                        continue;
                    }
                    changed = true;
                    if self.editor_remake_active_row == Some(row_idx) {
                        self.editor_remake_active_row = None;
                    }
                    match result {
                        Ok(()) => {
                            self.editor_saved_rows.insert(row_idx);
                            self.editor_issue_pixels.insert(row_idx, issue_pixel_count);
                            self.editor_last_saved_path = Some(png_path);
                            self.bump_prefetch_gen();
                            self.evict_editor_prefetch_row(row_idx);
                            let mut finished_title = self
                                .match_items
                                .get(row_idx)
                                .map(|i| i.raw_page.display_name.clone())
                                .unwrap_or_default();
                            let mut elapsed_ms = 0u128;
                            if let Some(mut preview_data) = data {
                                finished_title = preview_data.title.clone();
                                elapsed_ms = preview_data.elapsed_ms;
                                if self.editor_active_row() == Some(row_idx) {
                                    let mut dropped_issue = None;
                                    if let Some(ed) = preview_data.editor.as_mut() {
                                        if self.editor_left_show_top
                                            || self.editor_stage_layer
                                                == crate::editor::EditorStageLayer::Top
                                        {
                                            ed.ensure_top_image();
                                        }
                                        if self.show_mask_overlay {
                                            let _ = ed.sync_dirty_mask_tiles();
                                        }
                                        if self.show_issue_overlay {
                                            dropped_issue = ed.sync_issue_overlay();
                                        }
                                    }
                                    if let Some(old) = dropped_issue {
                                        self.runtime.pending_drop_images.push(old);
                                    }
                                    if let Some(old) = self.preview.replace(preview_data) {
                                        self.queue_drop_preview(old);
                                    }
                                    self.preview_open = true;
                                    self.clear_preview_loading_state();
                                    self.preview_seq = self.preview_seq.wrapping_add(1);
                                    self.latest_preview_seq
                                        .store(self.preview_seq, Ordering::Relaxed);
                                    self.prefetch_adjacent_editor_page(row_idx);
                                } else {
                                    self.queue_drop_preview(preview_data);
                                }
                            }
                            self.clear_error();
                            let remaining = self.editor_remake_queue.len();
                            self.status_message = if remaining > 0 {
                                format!("重嵌完成：{finished_title}（{elapsed_ms} ms）· 队列剩余 {remaining} 页")
                            } else {
                                format!("重嵌完成：{finished_title}（{elapsed_ms} ms）")
                            };
                        }
                        Err(err) => {
                            if let Some(stale) = data {
                                self.queue_drop_preview(stale);
                            }
                            self.set_error(err.clone());
                            self.status_message = format!("重嵌失败：{err}");
                        }
                    }
                    self.dispatch_next_editor_remake();
                    if !self.has_active_editor_remake() && self.active_tab != ActiveTab::Editor {
                        self.release_idle_editor_workers();
                    }
                }
                WorkerEvent::EditorAnomaliesScanned { scan_seq, counts } => {
                    if scan_seq == self.editor_anomaly_scan_seq {
                        self.editor_issue_pixels.extend(counts);
                        self.editor_anomaly_scanning = false;
                        changed = true;
                    }
                }
                WorkerEvent::EditorQueueLoaded {
                    load_seq,
                    raw_pages,
                    candidate_pages,
                    items,
                    saved_rows,
                    excluded,
                } => {
                    if load_seq != self.editor_queue_load_seq {
                        continue;
                    }
                    self.editor_queue_loading = false;
                    if self.match_items.is_empty()
                        && !self.run_state.is_running
                        && !self.batch_lifecycle.is_active()
                    {
                        changed = true;
                        self.cancel_background_pair_scoring();
                        self.selected_rows.clear();
                        self.selection_anchor = None;
                        if items.is_empty() {
                            self.excluded.clear();
                            self.editor_saved_rows.clear();
                            self.status_message = "就绪 · 点击「匹配」开始配对".to_string();
                            self.env_health_status_active = true;
                        } else {
                            let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                            let total_cnt = items.len();
                            self.raw_pages = raw_pages;
                            self.candidate_pages = candidate_pages;
                            self.match_items = items;
                            self.excluded = excluded;
                            self.match_stats = MatchStats::from_items(&self.match_items);
                            self.editor_saved_rows = saved_rows;
                            self.selected_row = self
                                .editable_rows()
                                .iter()
                                .copied()
                                .find(|r| self.editor_saved_rows.contains(r))
                                .or_else(|| self.editable_rows().first().copied());
                            self.status_message =
                                format!("已恢复匹配记录: {matched_cnt}/{total_cnt} 页");
                            self.trigger_editor_anomaly_scan(false);
                            if self.active_tab == ActiveTab::Editor && self.preview.is_none() {
                                if let Some(row) = self.selected_row {
                                    self.open_editor_row_if_remade(row);
                                }
                            }
                        }
                    }
                }
                WorkerEvent::RenameFinished(report) => {
                    changed = true;
                    self.run_state.is_running = false;
                    self.run_state.progress_done = report.copied_count;
                    self.last_rename_report = Some(report.clone());
                    self.status_message = format!(
                        "重命名完成：已复制 {} 个文件至 {}",
                        report.copied_count,
                        report.output_dir.display()
                    );
                }
                WorkerEvent::JobError {
                    job_id,
                    preview_seq,
                    message,
                    fatal,
                } => {
                    if let Some(id) = job_id {
                        if id != self.active_job_id {
                            continue;
                        }
                    }
                    if let Some(seq) = preview_seq {
                        if seq != self.preview_seq {
                            continue;
                        }
                    }
                    let is_batch_error = job_id == Some(self.active_job_id)
                        || (fatal && job_id.is_none() && preview_seq.is_none());
                    changed = true;
                    let preview_owned = self.preview_owns_running;
                    self.preview_loading = false;
                    self.preview_owns_running = false;
                    if preview_seq.is_some() {
                        if preview_owned && !self.batch_lifecycle.is_active() {
                            self.run_state.is_running = false;
                        }
                    } else if !self.batch_lifecycle.is_active() || is_batch_error {
                        self.run_state.is_running = false;
                    }
                    if is_batch_error {
                        if let Ok(next) =
                            self.batch_lifecycle.transition(BatchLifecycleState::Failed)
                        {
                            self.batch_lifecycle = next;
                        }
                    }
                    self.set_error(message.clone());
                    self.status_message = format!("错误：{message}");
                    self.env_health_status_active = false;
                }
                WorkerEvent::Error(msg) => {
                    changed = true;
                    self.preview_loading = false;
                    self.preview_owns_running = false;
                    if !self.batch_lifecycle.is_active() {
                        self.run_state.is_running = false;
                    }
                    self.set_error(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    self.env_health_status_active = false;
                }
            }
        }
        changed
    }

    pub(super) fn change_folder(&mut self, folder: PathBuf, raw: bool) {
        if self.run_state.is_running {
            return;
        }
        let slot = if raw {
            &mut self.config.match_to_dir
        } else {
            &mut self.config.match_from_dir
        };
        if *slot == folder {
            return;
        }
        *slot = folder;
        self.raw_pages.clear();
        self.candidate_pages.clear();
        self.excluded.clear();
        self.match_items.clear();
        self.cached_similarity_matrix = None;
        self.match_stats = MatchStats::default();
        if let Some(old) = self.preview.take() {
            self.queue_drop_preview(old);
        }
        self.preview_open = false;
        self.reset_editor_remake_queue();
        self.match_epoch = self.match_epoch.wrapping_add(1);
        self.bump_prefetch_gen();
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.latest_preview_seq
            .store(self.preview_seq, Ordering::Relaxed);
        self.selected_row = None;
        self.selected_rows.clear();
        self.selection_anchor = None;
        self.selected_candidate = None;
        self.cancel_background_pair_scoring();
        self.reset_batch_history();
        self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
        self.editor_queue_loading = false;
        self.editor_saved_rows.clear();
        self.runtime.editor_worker_tx = None;
        self.runtime.editor_worker_cfg_key = None;
        if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
            pending.clear();
        }
        self.clear_prefetch_cache();
        self.status_message = "目录已变更，请重新匹配".into();
        self.env_health_status_active = false;
    }

    pub(super) fn reset_batch_history(&mut self) {
        self.last_job_plan = None;
        self.last_results.clear();
        self.page_reports.clear();
        self.page_outcomes.clear();
        self.editor_issue_pixels.clear();
        self.clear_prefetch_cache();
        self.editor_anomaly_scanning = false;
        self.editor_anomaly_scan_seq = self.editor_anomaly_scan_seq.wrapping_add(1);
    }

    // A modal Shell dialog pumps Windows messages. Never run it inside a GPUI entity update.
    fn spawn_folder_picker_thread(
        &mut self,
        thread_name: &'static str,
        pick: impl FnOnce() -> Option<PathBuf> + Send + 'static,
        build_event: impl FnOnce(Result<Option<PathBuf>, String>) -> WorkerEvent + Send + 'static,
    ) {
        if self.folder_pending || self.run_state.is_running {
            return;
        }
        self.folder_pending = true;
        let tx = self.runtime.event_tx.clone();
        if let Err(err) = std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(pick))
                    .map_err(|_| "无法打开文件夹选择器，请重试".to_owned());
                let _ = tx.send(build_event(result));
            })
        {
            self.folder_pending = false;
            self.error_message = Some(format!("无法启动目录选择器: {err}"));
        }
    }

    pub(super) fn request_folder(
        &mut self,
        raw: bool,
        pick: impl FnOnce() -> Option<PathBuf> + Send + 'static,
    ) {
        self.spawn_folder_picker_thread("folder-picker", pick, move |result| {
            WorkerEvent::FolderPicked { raw, result }
        });
    }

    pub fn pick_folder_for_raw(&mut self) {
        self.request_folder(true, || {
            rfd::FileDialog::new()
                .set_title("选择底图文件夹")
                .pick_folder()
        });
    }

    pub fn pick_folder_for_top(&mut self) {
        self.request_folder(false, || {
            rfd::FileDialog::new()
                .set_title("选择汉化图文件夹")
                .pick_folder()
        });
    }

    pub fn pick_folder_for_rename_output(&mut self) {
        if self.folder_pending || self.run_state.is_running {
            return;
        }
        self.error_message = None;
        self.spawn_folder_picker_thread(
            "folder-picker-rename",
            || {
                rfd::FileDialog::new()
                    .set_title("选择命名输出文件夹")
                    .pick_folder()
            },
            WorkerEvent::RenameOutputFolderPicked,
        );
    }

}
