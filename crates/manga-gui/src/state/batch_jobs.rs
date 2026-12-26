use super::*;

impl AppState {
    pub fn cancel_active_job(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.pause_flag.store(false, Ordering::Relaxed);
        self.pause_notify.1.notify_all();
        if matches!(
            self.batch_lifecycle,
            BatchLifecycleState::Queued
                | BatchLifecycleState::Running
                | BatchLifecycleState::Pausing
                | BatchLifecycleState::Paused
        ) {
            if let Ok(next) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Cancelling)
            {
                self.batch_lifecycle = next;
            }
        }
        self.status_message = "取消中（等待当前安全边界结束）...".to_string();
    }

    pub fn pause_batch_job(&mut self) {
        if self.batch_lifecycle == BatchLifecycleState::Running {
            self.pause_flag.store(true, Ordering::Relaxed);
            if let Ok(pausing) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Pausing)
            {
                self.batch_lifecycle = pausing;
            }
            if let Ok(paused) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Paused)
            {
                self.batch_lifecycle = paused;
            }
            self.status_message = "已暂停（当前页完成后暂停）".to_string();
        }
    }

    pub fn resume_paused_job(&mut self) {
        if matches!(
            self.batch_lifecycle,
            BatchLifecycleState::Paused | BatchLifecycleState::Pausing
        ) {
            self.pause_flag.store(false, Ordering::Relaxed);
            self.pause_notify.1.notify_all();
            if self.batch_lifecycle == BatchLifecycleState::Pausing {
                if let Ok(paused) = self
                    .batch_lifecycle
                    .transition(BatchLifecycleState::Paused)
                {
                    self.batch_lifecycle = paused;
                }
            }
            if let Ok(next) = self
                .batch_lifecycle
                .transition(BatchLifecycleState::Running)
            {
                self.batch_lifecycle = next;
                self.status_message = "已继续批量重制".to_string();
            }
        }
    }

    pub fn failed_page_count(&self) -> usize {
        self.page_outcomes
            .values()
            .filter(|o| o.status == PageOutcomeStatus::Failed && o.retryable)
            .count()
    }

    pub fn capability_unavailable_warnings(&self) -> Vec<String> {
        unavailable_capability_warnings_with_registry(&self.config, &self.capabilities)
    }

    pub fn retry_failed_pages(&mut self, _no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        let Some(plan) = self.last_job_plan.clone() else {
            self.error_message = Some("没有可重试的批次任务".to_string());
            return;
        };
        let outcomes: Vec<PageOutcome> = self.page_outcomes.values().cloned().collect();
        let failed_plans = select_failed_pages_for_retry(&plan, &outcomes);
        if failed_plans.is_empty() {
            self.status_message = "当前没有可重试的失败页".to_string();
            return;
        }
        let row_map: Vec<(usize, PagePlan)> = failed_plans
            .into_iter()
            .filter_map(|fp| {
                let pid = fp.raw.page_id();
                self.match_items
                    .iter()
                    .position(|it| page_id_from_ref(&it.raw_page) == pid)
                    .map(|row_idx| (row_idx, fp))
            })
            .collect();
        if row_map.is_empty() {
            self.status_message =
                "未找到匹配的失败页（列表可能已变更），请重新匹配或提交".to_string();
            return;
        }
        if plan.config_snapshot != self.render_config() {
            self.error_message = Some("配置已变更，请恢复原批次配置或重新提交".into());
            return;
        }
        let first_no_mask = row_map[0].1.no_mask;
        let has_mixed_no_mask = row_map.iter().any(|(_, fp)| fp.no_mask != first_no_mask);
        let retry_batch = if has_mixed_no_mask {
            row_map
                .into_iter()
                .filter(|(_, fp)| fp.no_mask == first_no_mask)
                .collect()
        } else {
            row_map
        };
        self.spawn_batch_pages(retry_batch, first_no_mask, true);
        if has_mixed_no_mask {
            self.status_message
                .push_str("（检测到混合蒙版模式，本轮仅重试同模式失败页）");
        }
    }


    pub fn run_batch_job(&mut self, no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        if !self.match_items.iter().any(|item| self.included(item)) {
            self.error_message = Some("没有可合成的已匹配页面".to_string());
            return;
        }
        if no_mask && matches!(self.effective_output(), OutputMode::DirectImage) {
            let msg = "空白蒙版工程（no_mask）禁止直接导出普通图片（会导出纯底图），请改用原生 PSD 或分层包导出"
                .to_string();
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        let mut active = self.config.clone();
        if no_mask {
            active.segment_model = SegmentModel::ResNetUNet;
            active.enable_bubble_upscale = false;
        }
        let blockers =
            unavailable_render_capability_warnings_with_registry(&active, &self.capabilities);
        if !blockers.is_empty() {
            let msg = format!("已阻止批量导出：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }

        let indexed_pages: Vec<(usize, PagePlan)> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(row_idx, item)| {
                if !self.included(item) {
                    return None;
                }
                item.match_page.as_ref().map(|m| {
                    (
                        row_idx,
                        PagePlan {
                            raw: PageRecord::from_page_ref(
                                &item.raw_page,
                                "raw",
                                item.raw_page.path.clone(),
                                item.raw_page.content_fingerprint.clone(),
                            ),
                            matched: Some(PageRecord::from_page_ref(
                                m,
                                "cand",
                                m.path.clone(),
                                m.content_fingerprint.clone(),
                            )),
                            decision: item.decision.clone(),
                            no_mask,
                        },
                    )
                })
            })
            .collect();
        self.spawn_batch_pages(indexed_pages, no_mask, false);
    }

    pub fn run_batch_job_for_selected(&mut self, no_mask: bool) {
        if self.run_state.is_running {
            return;
        }
        if !self
            .match_items
            .iter()
            .enumerate()
            .any(|(idx, item)| self.selected_rows.contains(&idx) && self.included(item))
        {
            self.error_message = Some("选中的页面中没有可重嵌的已配对页面".to_string());
            return;
        }
        if no_mask && matches!(self.effective_output(), OutputMode::DirectImage) {
            let msg = "空白蒙版工程（no_mask）禁止直接导出普通图片（会导出纯底图），请改用原生 PSD 或分层包导出"
                .to_string();
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        let mut active = self.config.clone();
        if no_mask {
            active.segment_model = SegmentModel::ResNetUNet;
            active.enable_bubble_upscale = false;
        }
        let blockers =
            unavailable_render_capability_warnings_with_registry(&active, &self.capabilities);
        if !blockers.is_empty() {
            let msg = format!("已阻止批量导出：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }

        let indexed_pages: Vec<(usize, PagePlan)> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(row_idx, item)| {
                if !self.selected_rows.contains(&row_idx) || !self.included(item) {
                    return None;
                }
                item.match_page.as_ref().map(|m| {
                    (
                        row_idx,
                        PagePlan {
                            raw: PageRecord::from_page_ref(
                                &item.raw_page,
                                "raw",
                                item.raw_page.path.clone(),
                                item.raw_page.content_fingerprint.clone(),
                            ),
                            matched: Some(PageRecord::from_page_ref(
                                m,
                                "cand",
                                m.path.clone(),
                                m.content_fingerprint.clone(),
                            )),
                            decision: item.decision.clone(),
                            no_mask,
                        },
                    )
                })
            })
            .collect();
        if indexed_pages.is_empty() {
            self.error_message = Some("选中的页面中没有可重嵌的已配对页面".to_string());
            return;
        }
        self.spawn_batch_pages(indexed_pages, no_mask, false);
    }

    fn spawn_batch_pages(
        &mut self,
        indexed_pages: Vec<(usize, PagePlan)>,
        no_mask: bool,
        is_retry: bool,
    ) {
        let page_plans: Vec<PagePlan> = indexed_pages.iter().map(|(_, p)| p.clone()).collect();
        if page_plans.iter().any(|p| {
            !p.raw.path.starts_with(&self.config.match_to_dir)
                || p.raw
                    .path
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
        }) {
            self.error_message = Some("输入路径与当前目录不符，请重新匹配".into());
            return;
        }
        let frozen_plan =
            match self.freeze_job_plan(if is_retry { "retry" } else { "batch" }, page_plans) {
                Ok(p) => p,
                Err(msg) => {
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    return;
                }
            };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let cfg = cfg_v2.to_legacy();
        let persisted_path = frozen_plan.output_root.join(".manga_batch_state.json");
        let persisted_record_init = PersistedJobRecord::from_plan(&frozen_plan);
        if !is_retry {
            self.last_job_plan = Some(frozen_plan.clone());
            self.page_outcomes.clear();
            self.page_reports.clear();
        }
        self.save_settings();
        self.error_message = None;
        self.active_job_id = self.active_job_id.wrapping_add(1);
        let job_id = self.active_job_id;
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.pause_flag.store(false, Ordering::Relaxed);
        self.pause_notify.1.notify_all();
        if self.batch_lifecycle.is_terminal() {
            if let Ok(idle) = self.batch_lifecycle.transition(BatchLifecycleState::Idle) {
                self.batch_lifecycle = idle;
            }
        }
        if let Ok(queued) = self.batch_lifecycle.transition(BatchLifecycleState::Queued) {
            self.batch_lifecycle = queued;
        }
        if let Ok(running) = self
            .batch_lifecycle
            .transition(BatchLifecycleState::Running)
        {
            self.batch_lifecycle = running;
        }
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: indexed_pages.len(),
            current_name: String::new(),
            elapsed_ms: 0,
        };
        self.status_message = if is_retry {
            format!("正在仅重试 {} 个失败页...", indexed_pages.len())
        } else if no_mask {
            "正在执行贴图蒙版批量合成...".to_string()
        } else {
            "正在执行自动重置批量合成...".to_string()
        };

        let tx = self.event_tx.clone();
        let cancel = self.cancel_flag.clone();
        let pause = self.pause_flag.clone();
        let pause_notify = self.pause_notify.clone();
        let session_manager = Arc::clone(&self.session_manager);
        let capabilities = self.capabilities.clone();
        let plan_for_worker = frozen_plan;

        std::thread::spawn(move || {
            let start = Instant::now();
            let mut engine =
                match capabilities.build_render_engine(&session_manager, &cfg_v2, no_mask, None) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::JobError {
                            job_id: Some(job_id),
                            preview_seq: None,
                            message: format!("渲染引擎初始化失败: {e}"),
                            fatal: is_fatal_batch_error(&e),
                        });
                        return;
                    }
                };
            let ctx = RunContext::with_cancel(cancel.clone());
            let total = indexed_pages.len();
            let mut results = Vec::with_capacity(total);
            let mut outcomes = Vec::with_capacity(total);
            let mut persisted = persisted_record_init;
            let weights = if no_mask {
                Some("blank".to_string())
            } else {
                manga_core::adapters::resolve_model_path("bubble_unet.onnx", None)
                    .and_then(|p| manga_core::split::compute_file_fingerprint(&p).ok())
            };
            let mut files=Vec::new();
            if !matches!(cfg.align_mode,AlignMode::DirectResize) {files.extend(["xfeat_backbone.onnx","xfeat_backbone.onnx.data"]);}
            if !no_mask {
                if cfg.segment_model!=SegmentModel::ResNetUNet {files.push("ctd.onnx");}
                if cfg.enable_bubble_upscale {files.push("mangajanai_x2.onnx");}
                if cfg.koharu_layout {files.push("koharu.safetensors");if cfg.roma_refine {files.push("roma.pt");}}
            }
            let optional_weights:Vec<_>=files.into_iter().map(|name|(name,
                manga_core::adapters::resolve_model_path(name,None).and_then(|p|manga_core::split::compute_file_fingerprint(&p).ok()))).collect();
            let mut cfg_for_fp = cfg_v2.clone();
            cfg_for_fp.output.overwrite_existing_remake = false;
            persisted.config_fingerprint =
                compute_config_fingerprint(&cfg_for_fp, &weights, &optional_weights);
            if !(cfg.overwrite_existing_remake && !is_retry) {
                if let Ok(Some(old)) =
                    manga_core::application::load_persisted_job_record(&persisted_path)
                {
                    if old.config_fingerprint == persisted.config_fingerprint
                        && old.algorithm_signature == persisted.algorithm_signature
                        && weights.is_some()
                    {
                        persisted.pages = old.pages;
                    }
                }
            }
            let mut has_failed = false;
            let ext = match cfg.output_format {
                OutputFormat::Png => "png",
                OutputFormat::Jpg => "jpg",
                OutputFormat::Webp => "webp",
            };

            // Bounded pre-decode buffer so disk decode overlaps with GPU/CPU rendering.
            let (sender, receiver) = flume::bounded(2);
            let decode_ctx = RunContext::with_cancel(cancel.clone());
            let queue = indexed_pages.clone();
            let prior = persisted.clone();
            let root = plan_for_worker.output_root.clone();
            let decode_raw_root = cfg.match_to_dir.clone();
            let skip_existing_mrp = !cfg.overwrite_existing_remake && !is_retry;
            let stop = cancel.clone();
            let paused = pause.clone();
            let decode_pause_notify = pause_notify.clone();
            let decode_handle = std::thread::spawn(move || {
                use manga_core::application::checkpoint::{reusable, verify_sources};
                for (_, page) in queue {
                    if paused.load(Ordering::Relaxed) {
                        let (lock, cvar) = &*decode_pause_notify;
                        if let Ok(mut guard) = lock.lock() {
                            while paused.load(Ordering::Relaxed)
                                && !stop.load(Ordering::Relaxed)
                                && !sender.is_disconnected()
                            {
                                let (g, _) = cvar
                                    .wait_timeout(guard, std::time::Duration::from_millis(250))
                                    .unwrap_or_else(|e| e.into_inner());
                                guard = g;
                            }
                        }
                    }
                    if stop.load(Ordering::Relaxed) || sender.is_disconnected() {
                        break;
                    }
                    let decoded = verify_sources(&page).and_then(|_| {
                        if skip_existing_mrp {
                            if prior.pages.iter().any(|e| reusable(&page, &root, e)) {
                                return Ok(None);
                            }
                            let raw_ref = PageRef {
                                path: page.raw.path.clone(),
                                region: page.raw.region,
                                display_name: page.raw.display_name.clone(),
                                source_root_id: page.raw.source_root_id.clone(),
                                relative_path: page
                                    .raw
                                    .path
                                    .strip_prefix(&decode_raw_root)
                                    .map(Path::to_path_buf)
                                    .unwrap_or_else(|_| PathBuf::from(&page.raw.display_name)),
                                content_fingerprint: page.raw.content_fingerprint.clone(),
                            };
                            if resolve_existing_project_path(&decode_raw_root, &raw_ref).is_file() {
                                return Ok(None);
                            }
                        }
                        manga_core::application::render::decode_pair(&page, &decode_ctx).map(Some)
                    });
                    if sender.send(decoded).is_err() {
                        break;
                    }
                }
            });

            enum WriteTask {
                ReusedPage {
                    idx: usize,
                    row_idx: usize,
                    page_plan: PagePlan,
                    page_id: manga_core::domain::PageId,
                },
                RenderedPage {
                    idx: usize,
                    row_idx: usize,
                    page_plan: PagePlan,
                    page_id: manga_core::domain::PageId,
                    layers: manga_core::domain::PageLayers,
                    page_start: Instant,
                },
                RenderFailedPage {
                    idx: usize,
                    row_idx: usize,
                    page_plan: PagePlan,
                    page_id: manga_core::domain::PageId,
                    error_code: ErrorCode,
                    message: String,
                    fatal: bool,
                    elapsed_ms: u128,
                },
            }

            let (writer_tx, writer_rx) = flume::bounded::<WriteTask>(2);
            let writer_ctx = RunContext::with_cancel(cancel.clone());
            let writer_cfg = cfg.clone();
            let writer_plan = plan_for_worker.clone();
            let writer_persisted_path = persisted_path.clone();
            let writer_tx_ev = tx.clone();
            let writer_ext = ext;
            let writer_handle = std::thread::spawn(move || -> Option<(Vec<PageOutcome>, Vec<PageResult>, bool)> {
                let exporter = manga_core::bootstrap::output_exporter(&writer_cfg);
                for task in writer_rx {
                    match task {
                        WriteTask::ReusedPage {
                            idx,
                            row_idx,
                            page_plan,
                            page_id,
                        } => {
                            let raw_ref = PageRef {
                                path: page_plan.raw.path.clone(),
                                region: page_plan.raw.region,
                                display_name: page_plan.raw.display_name.clone(),
                                source_root_id: page_plan.raw.source_root_id.clone(),
                                relative_path: page_plan
                                    .raw
                                    .path
                                    .strip_prefix(&writer_cfg.match_to_dir)
                                    .map(Path::to_path_buf)
                                    .unwrap_or_else(|_| PathBuf::from(&page_plan.raw.display_name)),
                                content_fingerprint: page_plan.raw.content_fingerprint.clone(),
                            };
                            let existing_mrp =
                                resolve_existing_project_path(&writer_cfg.match_to_dir, &raw_ref);
                            let mrp_saved = existing_mrp.is_file();
                            let (outcome, reports, output_path, reuse_note) =
                                if let Some(entry) =
                                    persisted.pages.iter().find(|e| e.page_id == page_id)
                                {
                                    let mut outcome = entry.outcome.clone();
                                    let reports: Vec<StageReport> = entry
                                        .reports_json
                                        .as_deref()
                                        .and_then(|json| serde_json::from_str(json).ok())
                                        .unwrap_or_default();
                                    if reports.is_empty()
                                        && outcome.message.as_deref().is_some_and(|msg| {
                                            msg.split("; ").any(warning_requires_review)
                                        })
                                    {
                                        outcome.status = PageOutcomeStatus::NeedsReview;
                                    }
                                    (
                                        outcome,
                                        reports,
                                        entry.output_paths[0].clone(),
                                        "断点校验通过，已复用",
                                    )
                                } else {
                                    let out_png = manga_core::project::output_png_path_for_page(
                                        &writer_cfg.match_to_dir,
                                        &raw_ref,
                                    );
                                    let path = if out_png.is_file() {
                                        out_png
                                    } else {
                                        existing_mrp
                                    };
                                    let outcome = PageOutcome {
                                        page_id: page_id.clone(),
                                        status: PageOutcomeStatus::Succeeded,
                                        output_paths: vec![path.clone()],
                                        error_code: None,
                                        message: None,
                                        retryable: false,
                                        elapsed_ms: 0,
                                    };
                                    (outcome, Vec::new(), path, "已存在重嵌工程，已跳过")
                                };
                            results.push(PageResult {
                                display_name: page_plan.raw.display_name.clone(),
                                output_path,
                                elapsed_ms: 0,
                                warning: Some(reuse_note.into()),
                            });
                            outcomes.push(outcome.clone());
                            let _ = writer_tx_ev.send(WorkerEvent::BatchPageFinished {
                                job_id,
                                row_idx,
                                outcome,
                                reports,
                                mrp_saved,
                                issue_pixel_count: None,
                            });
                            let _ = writer_tx_ev.send(WorkerEvent::BatchProgress {
                                job_id,
                                progress: BatchProgress {
                                    done: idx + 1,
                                    total,
                                    current_name: page_plan.raw.display_name.clone(),
                                    elapsed_ms: start.elapsed().as_millis(),
                                },
                            });
                        }
                        WriteTask::RenderFailedPage {
                            idx,
                            row_idx,
                            page_plan,
                            page_id,
                            error_code,
                            message,
                            fatal,
                            elapsed_ms,
                        } => {
                            let outcome = PageOutcome {
                                page_id: page_id.clone(),
                                status: PageOutcomeStatus::Failed,
                                output_paths: Vec::new(),
                                error_code: Some(error_code),
                                message: Some(message.clone()),
                                retryable: !fatal,
                                elapsed_ms,
                            };
                            persisted.upsert_page(PersistedPageEntry {
                                reports_json: None,
                                page_id,
                                input_fingerprint: resolve_page_input_fingerprint(
                                    &writer_plan,
                                    &page_plan,
                                ),
                                outcome: outcome.clone(),
                                output_paths: Vec::new(),
                            });
                            if let Err(err) =
                                save_persisted_job_record(&writer_persisted_path, &persisted)
                            {
                                let _ = writer_tx_ev.send(WorkerEvent::JobError {
                                    job_id: Some(job_id),
                                    preview_seq: None,
                                    message: err.to_string(),
                                    fatal: true,
                                });
                                return None;
                            }
                            outcomes.push(outcome.clone());
                            let _ = writer_tx_ev.send(WorkerEvent::BatchPageFinished {
                                job_id,
                                row_idx,
                                outcome,
                                reports: Vec::new(),
                                mrp_saved: false,
                                issue_pixel_count: None,
                            });
                            has_failed = true;
                            if fatal {
                                let _ = writer_tx_ev.send(WorkerEvent::JobError {
                                    job_id: Some(job_id),
                                    preview_seq: None,
                                    message: format!("整批致命错误，已停批: {message}"),
                                    fatal: true,
                                });
                                return None;
                            }
                            let _ = writer_tx_ev.send(WorkerEvent::BatchProgress {
                                job_id,
                                progress: BatchProgress {
                                    done: idx + 1,
                                    total,
                                    current_name: page_plan.raw.display_name.clone(),
                                    elapsed_ms: start.elapsed().as_millis(),
                                },
                            });
                        }
                        WriteTask::RenderedPage {
                            idx,
                            row_idx,
                            page_plan,
                            page_id,
                            layers,
                            page_start,
                        } => {
                            let warnings: Vec<String> = layers
                                .reports
                                .iter()
                                .flat_map(|r| r.warning_codes.iter().cloned())
                                .collect();
                            let mut warning = if warnings.is_empty() {
                                None
                            } else {
                                Some(warnings.join("; "))
                            };

                            let display_name = &page_plan.raw.display_name;
                            let target = OutputPlan {
                                page_id: page_id.clone(),
                                output_root: writer_plan.output_root.clone(),
                                relative_path: page_plan
                                    .raw
                                    .path
                                    .strip_prefix(&writer_cfg.match_to_dir)
                                    .map(Path::to_path_buf)
                                    .unwrap_or_else(|_| PathBuf::from(&page_plan.raw.display_name)),
                                format_ext: writer_ext.into(),
                                jpeg_quality: writer_cfg.jpeg_quality,
                                conflict_policy: if writer_cfg.overwrite_existing_remake {
                                    ConflictPolicy::Overwrite
                                } else {
                                    ConflictPolicy::FailOnConflict
                                },
                            };
                            let export_res = exporter
                                .export(&layers, &target, &writer_ctx)
                                .map_err(|err| err.to_string())
                                .and_then(|manifest| {
                                    manifest
                                        .written_files
                                        .first()
                                        .cloned()
                                        .map(|first| (first, manifest.written_files))
                                        .ok_or_else(|| "导出器未返回任何文件".to_string())
                                });
                            match export_res {
                                Ok((output_path, files)) => {
                                    let mut mrp_saved = false;
                                    let mut saved_issue_pixel_count = None;
                                    if matches!(writer_cfg.output_mode, OutputMode::DirectImage) {
                                        let raw_ref = PageRef {
                                            path: page_plan.raw.path.clone(),
                                            region: page_plan.raw.region,
                                            display_name: page_plan.raw.display_name.clone(),
                                            source_root_id: page_plan.raw.source_root_id.clone(),
                                            relative_path: target.relative_path.clone(),
                                            content_fingerprint: page_plan
                                                .raw
                                                .content_fingerprint
                                                .clone(),
                                        };
                                        let mrp_path = project_path_for_page(
                                            &writer_cfg.match_to_dir,
                                            &raw_ref,
                                        );
                                        let (w, h) = layers.base.dimensions();
                                        let mask_for_mrp = layers
                                            .mask
                                            .clone()
                                            .unwrap_or_else(|| GrayImage::from_pixel(w, h, Luma([0])));
                                        let issue_pixel_count =
                                            if let Some(ref text) = layers.review_text {
                                                if text.dimensions() == (w, h) {
                                                    let issue_mask =
                                                        manga_core::overlay_quality::audit_issue_mask(
                                                            &layers.base,
                                                            &layers.top,
                                                            &mask_for_mrp,
                                                            text,
                                                        );
                                                    Some(
                                                        issue_mask
                                                            .as_raw()
                                                            .iter()
                                                            .filter(|&&v| v > 0)
                                                            .count(),
                                                    )
                                                } else {
                                                    Some(0)
                                                }
                                            } else {
                                                Some(0)
                                            };
                                        let meta = ProjectMeta {
                                            version: 1,
                                            raw_path: page_plan.raw.path.clone(),
                                            raw_region: page_plan.raw.region,
                                            top_path: page_plan
                                                .matched
                                                .as_ref()
                                                .map(|m| m.path.clone()),
                                            width: w,
                                            height: h,
                                            saved_png_path: Some(output_path.clone()),
                                            edited: false,
                                            issue_pixel_count,
                                        };
                                        match save_lightweight_project(
                                            &mrp_path,
                                            &meta,
                                            &layers.top,
                                            &mask_for_mrp,
                                            layers.review_text.as_ref(),
                                        ) {
                                            Ok(()) => {
                                                mrp_saved = true;
                                                saved_issue_pixel_count = issue_pixel_count;
                                            }
                                            Err(err) => {
                                                let mrp_warn =
                                                    format!("轻量工程保存失败: {err}");
                                                warning = match warning {
                                                    Some(existing) => {
                                                        Some(format!("{existing}; {mrp_warn}"))
                                                    }
                                                    None => Some(mrp_warn),
                                                };
                                            }
                                        }
                                    }
                                    let elapsed_ms = page_start.elapsed().as_millis();
                                    let outcome = PageOutcome {
                                        page_id: page_id.clone(),
                                        status: if layers.reports.iter().any(|r| {
                                            r.warning_codes
                                                .iter()
                                                .any(|w| warning_requires_review(w))
                                                || r.alignment_metrics.as_ref().is_some_and(|m| {
                                                    m.quality_grade != AlignmentQualityGrade::Good
                                                })
                                        }) {
                                            PageOutcomeStatus::NeedsReview
                                        } else {
                                            PageOutcomeStatus::Succeeded
                                        },
                                        output_paths: files.clone(),
                                        error_code: None,
                                        message: warning.clone(),
                                        retryable: false,
                                        elapsed_ms,
                                    };
                                    persisted.upsert_page(PersistedPageEntry {
                                        reports_json: serde_json::to_string(&layers.reports).ok(),
                                        page_id,
                                        input_fingerprint:
                                            manga_core::application::checkpoint::receipt(
                                                &page_plan,
                                                &writer_plan.output_root,
                                                &files,
                                            ),
                                        outcome: outcome.clone(),
                                        output_paths: files.clone(),
                                    });
                                    if let Err(err) = save_persisted_job_record(
                                        &writer_persisted_path,
                                        &persisted,
                                    ) {
                                        let _ = writer_tx_ev.send(WorkerEvent::JobError {
                                            job_id: Some(job_id),
                                            preview_seq: None,
                                            message: err.to_string(),
                                            fatal: true,
                                        });
                                        return None;
                                    }
                                    outcomes.push(outcome.clone());
                                    results.push(PageResult {
                                        display_name: display_name.clone(),
                                        output_path,
                                        elapsed_ms,
                                        warning,
                                    });
                                    let _ = writer_tx_ev.send(WorkerEvent::BatchPageFinished {
                                        job_id,
                                        row_idx,
                                        outcome,
                                        reports: layers.reports,
                                        mrp_saved,
                                        issue_pixel_count: saved_issue_pixel_count,
                                    });
                                    let _ = writer_tx_ev.send(WorkerEvent::BatchProgress {
                                        job_id,
                                        progress: BatchProgress {
                                            done: idx + 1,
                                            total,
                                            current_name: display_name.clone(),
                                            elapsed_ms: start.elapsed().as_millis(),
                                        },
                                    });
                                }
                                Err(e) => {
                                    let elapsed_ms = page_start.elapsed().as_millis();
                                    let outcome = PageOutcome {
                                        page_id: page_id.clone(),
                                        status: PageOutcomeStatus::Failed,
                                        output_paths: Vec::new(),
                                        error_code: Some(ErrorCode::Io),
                                        message: Some(e.clone()),
                                        retryable: true,
                                        elapsed_ms,
                                    };
                                    persisted.upsert_page(PersistedPageEntry {
                                        reports_json: None,
                                        page_id,
                                        input_fingerprint: resolve_page_input_fingerprint(
                                            &writer_plan,
                                            &page_plan,
                                        ),
                                        outcome: outcome.clone(),
                                        output_paths: Vec::new(),
                                    });
                                    if let Err(err) = save_persisted_job_record(
                                        &writer_persisted_path,
                                        &persisted,
                                    ) {
                                        let _ = writer_tx_ev.send(WorkerEvent::JobError {
                                            job_id: Some(job_id),
                                            preview_seq: None,
                                            message: err.to_string(),
                                            fatal: true,
                                        });
                                        return None;
                                    }
                                    outcomes.push(outcome.clone());
                                    has_failed = true;
                                    let _ = writer_tx_ev.send(WorkerEvent::BatchPageFinished {
                                        job_id,
                                        row_idx,
                                        outcome,
                                        reports: layers.reports,
                                        mrp_saved: false,
                                        issue_pixel_count: None,
                                    });
                                    let _ = writer_tx_ev.send(WorkerEvent::BatchProgress {
                                        job_id,
                                        progress: BatchProgress {
                                            done: idx + 1,
                                            total,
                                            current_name: display_name.clone(),
                                            elapsed_ms: start.elapsed().as_millis(),
                                        },
                                    });
                                }
                            }
                        }
                    }
                }
                Some((outcomes, results, has_failed))
            });

            struct DecodeGuard<T> {
                rx: Option<flume::Receiver<T>>,
                handle: Option<std::thread::JoinHandle<()>>,
            }
            impl<T> Drop for DecodeGuard<T> {
                fn drop(&mut self) {
                    self.rx.take();
                    if let Some(h) = self.handle.take() {
                        let _ = h.join();
                    }
                }
            }
            let decode_guard = DecodeGuard {
                rx: Some(receiver),
                handle: Some(decode_handle),
            };
            let receiver = decode_guard.rx.as_ref().expect("decode receiver present");

            for (idx, (row_idx, page_plan)) in indexed_pages.iter().enumerate() {
                if pause.load(Ordering::Relaxed) {
                    let (lock, cvar) = &*pause_notify;
                    if let Ok(mut guard) = lock.lock() {
                        while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                }
                if cancel.load(Ordering::Relaxed) {
                    drop(writer_tx);
                    let _ = writer_handle.join();
                    let _ = tx.send(WorkerEvent::BatchCancelled {
                        job_id,
                        elapsed_ms: start.elapsed().as_millis(),
                    });
                    return;
                }
                let page_id = page_plan.raw.page_id();
                let page_start = Instant::now();
                let decoded = match receiver.recv() {
                    Ok(d) => d,
                    Err(_) if cancel.load(Ordering::Relaxed) => {
                        drop(writer_tx);
                        let _ = writer_handle.join();
                        let _ = tx.send(WorkerEvent::BatchCancelled {
                            job_id,
                            elapsed_ms: start.elapsed().as_millis(),
                        });
                        return;
                    }
                    Err(_) => {
                        drop(writer_tx);
                        let _ = writer_handle.join();
                        let _ = tx.send(WorkerEvent::JobError {
                            job_id: Some(job_id),
                            preview_seq: None,
                            message: "解码线程异常退出".into(),
                            fatal: true,
                        });
                        return;
                    }
                };
                let pair = match decoded {
                    Ok(None) => {
                        if writer_tx
                            .send(WriteTask::ReusedPage {
                                idx,
                                row_idx: *row_idx,
                                page_plan: page_plan.clone(),
                                page_id,
                            })
                            .is_err()
                        {
                            drop(writer_tx);
                            let _ = writer_handle.join();
                            return;
                        }
                        continue;
                    }
                    Ok(Some(pair)) => Ok(pair),
                    Err(e) => Err(e),
                };
                let layers = match pair.and_then(|(base, top)| {
                    engine.render_page(&base, &top, page_plan, &cfg_v2, &ctx)
                }) {
                    Ok(l) => l,
                    Err(e) => {
                        let elapsed_ms = page_start.elapsed().as_millis();
                        if e.code == ErrorCode::Cancelled {
                            drop(writer_tx);
                            let _ = writer_handle.join();
                            let _ = tx.send(WorkerEvent::BatchCancelled {
                                job_id,
                                elapsed_ms: start.elapsed().as_millis(),
                            });
                            return;
                        }
                        let fatal = is_fatal_batch_error(&e);
                        let send_err = writer_tx
                            .send(WriteTask::RenderFailedPage {
                                idx,
                                row_idx: *row_idx,
                                page_plan: page_plan.clone(),
                                page_id,
                                error_code: e.code,
                                message: e.message,
                                fatal,
                                elapsed_ms,
                            })
                            .is_err();
                        if fatal || send_err {
                            drop(writer_tx);
                            let _ = writer_handle.join();
                            return;
                        }
                        continue;
                    }
                };
                if writer_tx
                    .send(WriteTask::RenderedPage {
                        idx,
                        row_idx: *row_idx,
                        page_plan: page_plan.clone(),
                        page_id,
                        layers,
                        page_start,
                    })
                    .is_err()
                {
                    drop(writer_tx);
                    let _ = writer_handle.join();
                    return;
                }
            }
            drop(writer_tx);
            let (outcomes, results, has_failed) = match writer_handle.join() {
                Ok(Some(summary)) => summary,
                Ok(None) => return,
                Err(_) => {
                    let _ = tx.send(WorkerEvent::JobError {
                        job_id: Some(job_id),
                        preview_seq: None,
                        message: "写盘线程异常退出".into(),
                        fatal: true,
                    });
                    return;
                }
            };
            let final_state = if has_failed {
                BatchLifecycleState::PartialFailed
            } else {
                BatchLifecycleState::Completed
            };
            let _ = tx.send(WorkerEvent::BatchFinished {
                job_id,
                results,
                outcomes,
                final_state,
                elapsed_ms: start.elapsed().as_millis(),
            });
        });
    }

    pub fn rename_included(&self, item: &MatchItem) -> bool {
        !self.excluded(item)
            && (item.match_page.is_some() || (self.config.rename_copy && !item.is_locked()))
    }

    pub fn run_rename_job(&mut self) {
        if self.run_state.is_running {
            return;
        }
        let items: Vec<RenameItem> = self
            .match_items
            .iter()
            .filter(|item| self.rename_included(item))
            .map(|item| RenameItem {
                raw: item.raw_page.clone(),
                matched: item.match_page.clone(),
            })
            .collect();

        if items.is_empty() {
            self.error_message = Some("没有可重命名的页面记录".to_string());
            return;
        }
        let keep_unmatched = self.config.rename_copy;
        let raw_dir = self.config.match_to_dir.clone();
        let top_dir = self.config.match_from_dir.clone();
        let custom_output_dir = self.rename_output_dir.clone();
        if let Some(ref custom_dir) = custom_output_dir {
            let norm = |p: &Path| {
                let s = p
                    .canonicalize()
                    .unwrap_or_else(|_| p.to_path_buf())
                    .to_string_lossy()
                    .into_owned();
                #[cfg(windows)]
                {
                    s.to_ascii_lowercase()
                }
                #[cfg(not(windows))]
                {
                    s
                }
            };
            let target_key = norm(custom_dir);
            if target_key == norm(&raw_dir) || target_key == norm(&top_dir) {
                let msg = "命名输出文件夹不能与底图或上层图目录相同，请选择另一个文件夹".to_string();
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        }
        self.last_rename_report = None;
        self.save_settings();
        self.error_message = None;
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: items.len(),
            current_name: "重命名整理".to_string(),
            elapsed_ms: 0,
        };
        let tx = self.event_tx.clone();

        std::thread::spawn(move || {
            let output_root = match custom_output_dir {
                Some(dir) => match std::fs::create_dir_all(&dir) {
                    Ok(()) => dir,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!(
                            "无法创建命名输出目录：{e}"
                        )));
                        return;
                    }
                },
                None => match reserve_rename_dir(&raw_dir) {
                    Ok(dir) => dir,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!(
                            "无法创建命名输出目录：{e}"
                        )));
                        return;
                    }
                },
            };
            match execute_rename_pages(
                &items,
                &output_root,
                keep_unmatched,
                ConflictPolicy::FailOnConflict,
            ) {
                Ok(report) => {
                    let _ = tx.send(WorkerEvent::RenameFinished(report));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("重命名失败: {e}")));
                }
            }
        });
    }
}

fn compute_config_fingerprint(
    cfg_for_fp: &impl serde::Serialize,
    weights: &Option<String>,
    optional_weights: &[(&str, Option<String>)],
) -> String {
    #[derive(serde::Serialize)]
    struct FingerprintPayload<'a, C: serde::Serialize> {
        version: &'static str,
        cfg: &'a C,
        weights: &'a Option<String>,
        optional_weights: &'a [(&'a str, Option<String>)],
    }
    let payload = FingerprintPayload {
        version: "v7",
        cfg: cfg_for_fp,
        weights,
        optional_weights,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    format!("v7:{}", manga_core::adapters::sha256_hex(&bytes))
}

#[cfg(test)]
mod fingerprint_tests {
    use super::compute_config_fingerprint;

    #[test]
    fn test_config_fingerprint_canonical_sha256() {
        let cfg = serde_json::json!({ "alpha": 1, "beta": true });
        let w = Some("abc123".to_string());
        let opt = [("ctd.onnx", Some("def456".to_string()))];
        let fp1 = compute_config_fingerprint(&cfg, &w, &opt);
        let fp2 = compute_config_fingerprint(&cfg, &w, &opt);
        assert_eq!(fp1, fp2);
        assert!(fp1.starts_with("v7:"));
        assert_eq!(fp1.len(), 3 + 64);

        let w_diff = Some("different".to_string());
        let fp3 = compute_config_fingerprint(&cfg, &w_diff, &opt);
        assert_ne!(fp1, fp3);
    }
}
