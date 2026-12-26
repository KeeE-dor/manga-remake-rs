use super::*;

impl AppState {
    pub fn run_preview_job(&mut self, row_idx: usize, no_mask: bool) {
        self.run_preview_job_inner(row_idx, no_mask, false, true);
    }

    pub fn editor_active_row(&self) -> Option<usize> {
        self.selected_row.or_else(|| {
            self.preview
                .as_ref()
                .and_then(|p| p.editor.as_ref().map(|e| e.row_idx))
        })
    }

    pub(crate) fn release_idle_editor_workers(&mut self) {
        self.runtime.editor_worker_tx = None;
        self.runtime.editor_worker_cfg_key = None;
        if !self.has_active_editor_remake() {
            self.runtime.editor_remake_tx = None;
            self.runtime.editor_remake_cfg_key = None;
        }
    }

    pub fn has_active_editor_remake(&self) -> bool {
        self.editor_remake_active_row.is_some() || !self.editor_remake_queue.is_empty()
    }

    pub fn editor_remake_pending_count(&self) -> usize {
        usize::from(self.editor_remake_active_row.is_some()) + self.editor_remake_queue.len()
    }

    pub fn is_editor_row_remaking(&self, row_idx: usize) -> bool {
        self.editor_remake_active_row == Some(row_idx)
    }

    pub fn is_editor_row_queued_for_remake(&self, row_idx: usize) -> bool {
        self.editor_remake_queue.contains(&row_idx)
    }

    pub fn editor_remake_button_label(&self) -> &'static str {
        if let Some(row_idx) = self.editor_active_row() {
            if self.is_editor_row_remaking(row_idx) {
                return "重嵌中...";
            }
            if self.is_editor_row_queued_for_remake(row_idx) {
                return "排队中...";
            }
        }
        "重嵌当前页"
    }

    pub(crate) fn has_non_preview_running_job(&self) -> bool {
        self.run_state.is_running && !self.preview_owns_running
    }

    fn has_in_flight_save_for(&self, mrp_path: &std::path::Path) -> bool {
        self.runtime
            .editor_pending_saves
            .lock()
            .is_ok_and(|pending| pending.get(mrp_path).is_some_and(|s| !s.save_failed))
    }

    pub fn can_remake_current_editor_page(&self) -> bool {
        if self.batch_lifecycle.is_active() || self.has_non_preview_running_job() {
            return false;
        }
        let Some(row_idx) = self.editor_active_row() else {
            return false;
        };
        if self.is_editor_row_remaking(row_idx) || self.is_editor_row_queued_for_remake(row_idx) {
            return false;
        }
        self.match_items
            .get(row_idx)
            .is_some_and(|item| item.match_page.is_some())
    }

    pub fn reset_editor_remake_queue(&mut self) {
        self.editor_remake_gen = self.editor_remake_gen.wrapping_add(1);
        self.editor_remake_active_row = None;
        self.editor_remake_queue.clear();
        self.runtime.editor_remake_tx = None;
        self.runtime.editor_remake_cfg_key = None;
    }

    pub(crate) fn clear_preview_loading_state(&mut self) {
        if self.preview_loading {
            self.preview_loading = false;
            if self.preview_owns_running && !self.batch_lifecycle.is_active() {
                self.run_state.is_running = false;
            }
            self.preview_owns_running = false;
        }
    }

    pub(crate) fn bump_prefetch_gen(&mut self) {
        self.editor_prefetch_gen = self.editor_prefetch_gen.wrapping_add(1);
    }

    pub(crate) fn invalidate_editor_preview_all(&mut self) {
        self.match_epoch = self.match_epoch.wrapping_add(1);
        self.bump_prefetch_gen();
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.latest_preview_seq
            .store(self.preview_seq, Ordering::Relaxed);
        self.clear_preview_loading_state();
        if let Some(old) = self.preview.take() {
            self.queue_drop_preview(old);
        }
        self.preview_open = false;
        self.clear_prefetch_cache();
    }

    pub(crate) fn invalidate_editor_preview_row(&mut self, row_idx: usize) {
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        let is_current = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| e.row_idx == row_idx);
        if is_current {
            if let Some(old) = self.preview.take() {
                self.queue_drop_preview(old);
            }
            self.preview_open = false;
            self.preview_seq = self.preview_seq.wrapping_add(1);
            self.latest_preview_seq
                .store(self.preview_seq, Ordering::Relaxed);
            self.clear_preview_loading_state();
        }
    }

    fn has_saveable_dirty_editor(&self) -> bool {
        self.preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| {
                e.dirty
                    && !self.is_editor_row_remaking(e.row_idx)
                    && !self.is_editor_row_queued_for_remake(e.row_idx)
            })
    }

    pub fn remake_current_editor_page(&mut self) {
        if !self.can_remake_current_editor_page() {
            return;
        }
        let Some(row_idx) = self.editor_active_row() else {
            return;
        };
        let Some(item) = self.match_items.get(row_idx) else {
            return;
        };
        let mrp_path = resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
        if self.has_in_flight_save_for(&mrp_path) {
            let msg = "当前页后台保存进行中，请稍候再点重嵌".to_string();
            self.error_message = Some(msg.clone());
            self.status_message = msg;
            return;
        }
        let no_mask = self.blank_patch();
        let blockers = unavailable_render_capability_warnings_for_mode(
            &self.config,
            &self.runtime.capabilities,
            no_mask,
        );
        if !blockers.is_empty() {
            let msg = format!("已阻止重嵌当前页：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        let title = self
            .match_items
            .get(row_idx)
            .map(|i| i.raw_page.display_name.clone())
            .unwrap_or_default();
        if self.editor_remake_active_row.is_none() {
            self.editor_remake_active_row = Some(row_idx);
            self.status_message = format!("正在重嵌：{title}");
            self.dispatch_editor_remake(row_idx);
        } else {
            self.editor_remake_queue.push_back(row_idx);
            self.status_message = format!(
                "已加入重嵌队列：{title}（队列共 {} 页）",
                self.editor_remake_pending_count()
            );
        }
    }

    pub(crate) fn evict_editor_prefetch_row(&mut self, row_idx: usize) {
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
    }

    pub(crate) fn dispatch_next_editor_remake(&mut self) {
        if self.editor_remake_active_row.is_some() || self.batch_lifecycle.is_active() {
            return;
        }
        while let Some(next_row) = self.editor_remake_queue.pop_front() {
            let Some(item) = self.match_items.get(next_row) else {
                continue;
            };
            if item.match_page.is_none() {
                continue;
            }
            let mrp_path =
                resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
            if self.has_in_flight_save_for(&mrp_path) {
                self.editor_remake_queue.push_front(next_row);
                return;
            }
            self.editor_remake_active_row = Some(next_row);
            self.dispatch_editor_remake(next_row);
            return;
        }
    }

    fn dispatch_editor_remake(&mut self, row_idx: usize) {
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            self.editor_remake_active_row = None;
            self.dispatch_next_editor_remake();
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            self.editor_remake_active_row = None;
            self.dispatch_next_editor_remake();
            return;
        };
        let no_mask = self.blank_patch();
        let preview_pages = vec![PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        }];
        let frozen_plan = match self.freeze_job_plan("editor_remake", preview_pages) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                self.editor_remake_active_row = None;
                self.dispatch_next_editor_remake();
                return;
            }
        };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let page_plan = frozen_plan.pages[0].clone();
        let cfg_key = format!("{cfg_v2:?}:{no_mask}");

        if self.runtime.editor_remake_cfg_key.as_deref() != Some(cfg_key.as_str())
            || self.runtime.editor_remake_tx.is_none()
        {
            self.runtime.editor_remake_tx = None;
            let (req_tx, req_rx) = flume::unbounded::<EditorRemakeRequest>();
            let worker_tx = self.runtime.event_tx.clone();
            let worker_sm = Arc::clone(&self.runtime.session_manager);
            let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
            std::thread::Builder::new()
                .name("editor-remake-worker".into())
                .spawn(move || {
                    let mut cached_engine = None;
                    while let Ok(req) = req_rx.recv() {
                        let start = Instant::now();
                        let png_path = output_png_path_for_page(&req.raw_root, &req.raw_page);
                        let mrp_path = resolve_existing_project_path(&req.raw_root, &req.raw_page);
                        if cached_engine.is_none() {
                            let caps = if req.capabilities.all().is_empty() {
                                probe_capabilities_with_manager(
                                    &worker_sm,
                                    None,
                                    req.cfg_v2.resource.use_gpu_directml,
                                    false,
                                )
                            } else {
                                req.capabilities.clone()
                            };
                            match caps.build_render_engine(&worker_sm, &req.cfg_v2, req.no_mask, None)
                            {
                                Ok(e) => cached_engine = Some(e),
                                Err(e) => {
                                    let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                        gen: req.gen,
                                        row_idx: req.row_idx,
                                        png_path,
                                        issue_pixel_count: 0,
                                        data: None,
                                        result: Err(format!("渲染引擎初始化失败: {e}")),
                                    });
                                    continue;
                                }
                            }
                        }
                        let engine = cached_engine.as_mut().unwrap();
                        let ctx = RunContext::new();
                        let layers =
                            match engine.render_page_from_plan(&req.page_plan, &req.cfg_v2, &ctx) {
                                Ok(l) => l,
                                Err(e) => {
                                    let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                        gen: req.gen,
                                        row_idx: req.row_idx,
                                        png_path,
                                        issue_pixel_count: 0,
                                        data: None,
                                        result: Err(format!("重嵌失败: {e}")),
                                    });
                                    continue;
                                }
                            };
                        let (w, h) = layers.base.dimensions();
                        let mask_u8 = layers
                            .mask
                            .clone()
                            .unwrap_or_else(|| GrayImage::from_pixel(w, h, image::Luma([255])));
                        let issue_pixel_count = layers.review_text.as_ref().map_or(0, |text| {
                            manga_core::overlay_quality::audit_issue_mask(
                                &layers.base,
                                &layers.top,
                                &mask_u8,
                                text,
                            )
                            .as_raw()
                            .iter()
                            .filter(|&&v| v > 0)
                            .count()
                        });
                        let meta = ProjectMeta {
                            version: 1,
                            raw_path: req.raw_page.path.clone(),
                            raw_region: req.raw_page.region,
                            top_path: req.top_page.as_ref().map(|p| p.path.clone()),
                            width: w,
                            height: h,
                            saved_png_path: Some(png_path.clone()),
                            edited: false,
                            issue_pixel_count: Some(issue_pixel_count),
                        };
                        let save_res = (|| -> Result<(), String> {
                            if let Some(parent) = png_path.parent() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("无法创建成图输出目录: {e}"))?;
                            }
                            let flattened = manga_core::project::composite_direct_overlay(
                                &layers.base,
                                &layers.top,
                                &mask_u8,
                            );
                            flattened
                                .save(&png_path)
                                .map_err(|e| format!("保存成图失败: {e}"))?;
                            save_lightweight_project(
                                &mrp_path,
                                &meta,
                                &layers.top,
                                &mask_u8,
                                layers.review_text.as_ref(),
                            )
                            .map_err(|e| format!("保存轻量化工程 (.mrp) 失败: {e}"))?;
                            Ok(())
                        })();
                        if save_res.is_ok() {
                            if let Ok(mut pending) = pending_saves.lock() {
                                if pending
                                    .get(&mrp_path)
                                    .is_some_and(|s| s.save_seq <= req.max_save_seq)
                                {
                                    pending.remove(&mrp_path);
                                }
                            }
                        }
                        if let Err(err) = save_res {
                            let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                gen: req.gen,
                                row_idx: req.row_idx,
                                png_path,
                                issue_pixel_count,
                                data: None,
                                result: Err(err),
                            });
                            continue;
                        }
                        let raw_rgba = rgb_to_rgba(&layers.base);
                        let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                            .map(crate::thumbs::rgba_to_render_image);
                        let warnings: Vec<String> = layers
                            .reports
                            .iter()
                            .flat_map(|r| r.warning_codes.iter().cloned())
                            .collect();
                        let warning = if warnings.is_empty() {
                            None
                        } else {
                            Some(warnings.join("; "))
                        };
                        let session = match EditorSession::new(
                            req.row_idx,
                            req.raw_page.clone(),
                            req.top_page.clone(),
                            layers.base,
                            layers.top,
                            Some(mask_u8),
                            layers.review_text,
                            Some(png_path.clone()),
                        ) {
                            Ok(s) => s,
                            Err(msg) => {
                                let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                    gen: req.gen,
                                    row_idx: req.row_idx,
                                    png_path,
                                    issue_pixel_count,
                                    data: None,
                                    result: Err(msg),
                                });
                                continue;
                            }
                        };
                        let data = PreviewData {
                            title: req.raw_page.display_name,
                            raw_image,
                            out_image: None,
                            mask_image: None,
                            width: w,
                            height: h,
                            warning,
                            elapsed_ms: start.elapsed().as_millis(),
                            page_reports: layers.reports,
                            editor: Some(session),
                        };
                        let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                            gen: req.gen,
                            row_idx: req.row_idx,
                            png_path,
                            issue_pixel_count,
                            data: Some(data),
                            result: Ok(()),
                        });
                    }
                })
                .ok();
            self.runtime.editor_remake_tx = Some(req_tx);
            self.runtime.editor_remake_cfg_key = Some(cfg_key);
        }

        if let Some(worker) = &self.runtime.editor_remake_tx {
            let _ = worker.send(EditorRemakeRequest {
                gen: self.editor_remake_gen,
                max_save_seq: self.editor_save_seq,
                row_idx,
                raw_page: item.raw_page,
                top_page: Some(matched),
                page_plan,
                cfg_v2,
                no_mask,
                raw_root: self.config.match_to_dir.clone(),
                capabilities: self.runtime.capabilities.clone(),
            });
        }
    }

    pub fn open_editor_row_if_remade(&mut self, row_idx: usize) {
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            return;
        };
        let has_mrp = self.editor_saved_rows.contains(&row_idx)
            || resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page).is_file();
        if !has_mrp {
            self.selected_row = Some(row_idx);
            self.preview_seq = self.preview_seq.wrapping_add(1);
            self.latest_preview_seq
                .store(self.preview_seq, Ordering::Relaxed);
            if let Some(old) = self.preview.take() {
                self.queue_drop_preview(old);
            }
            self.clear_preview_loading_state();
            return;
        }
        self.run_preview_job_inner(row_idx, self.blank_patch(), true, true);
    }

    fn run_preview_job_inner(
        &mut self,
        row_idx: usize,
        no_mask: bool,
        allow_during_batch: bool,
        prefer_project: bool,
    ) {
        let batch_active = self.batch_lifecycle.is_active();
        let other_job_running = self.has_non_preview_running_job();
        if !allow_during_batch && other_job_running {
            return;
        }
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            self.error_message = Some("请先选择一条匹配记录再试做预览".to_string());
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            self.error_message = Some(format!("{} 尚未匹配上层图", item.raw_page.display_name));
            return;
        };

        let mrp_exists =
            resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page).is_file();
        if !prefer_project || !mrp_exists {
            let blockers = unavailable_render_capability_warnings_for_mode(
                &self.config,
                &self.runtime.capabilities,
                no_mask,
            );
            if !blockers.is_empty() {
                let msg = format!("已阻止试做预览：{}", blockers.join("；"));
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        }

        let preview_pages = vec![PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        }];
        let frozen_plan = match self.freeze_job_plan("preview", preview_pages) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let page_plan = frozen_plan.pages[0].clone();

        self.error_message = None;
        self.preview_seq = self.preview_seq.wrapping_add(1);
        let seq = self.preview_seq;
        self.latest_preview_seq.store(seq, Ordering::Relaxed);
        self.preview_loading = true;
        if !batch_active && !other_job_running {
            self.run_state.is_running = true;
            self.preview_owns_running = true;
            self.run_state.current_name = item.raw_page.display_name.clone();
            self.status_message = format!("正在加载：{}", item.raw_page.display_name);
        }

        let tx = self.runtime.event_tx.clone();
        let session_manager = Arc::clone(&self.runtime.session_manager);
        let capabilities = self.runtime.capabilities.clone();
        let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
        let latest_preview_seq = Arc::clone(&self.latest_preview_seq);
        let cfg_key = format!("{cfg_v2:?}:{no_mask}");

        if self.runtime.editor_worker_cfg_key.as_deref() != Some(cfg_key.as_str())
            || self.runtime.editor_worker_tx.is_none()
        {
            self.runtime.editor_worker_tx = None;
            let (req_tx, req_rx) = flume::unbounded::<EditorRenderRequest>();
            let worker_tx = tx.clone();
            let worker_sm = Arc::clone(&session_manager);
            std::thread::Builder::new()
                .name("editor-render-worker".into())
                .spawn(move || {
                    let mut cached_engine = None;
                    while let Ok(req) = req_rx.recv() {
                        if !req.is_prefetch && req.seq != latest_preview_seq.load(Ordering::Relaxed)
                        {
                            continue;
                        }
                        let start = Instant::now();
                        let mrp_path =
                            resolve_existing_project_path(&req.raw_root, &req.raw_page);
                        let pending_snap = if req.prefer_project {
                            pending_saves
                                .lock()
                                .ok()
                                .and_then(|map| map.get(&mrp_path).cloned())
                        } else {
                            None
                        };
                        if let Some(snap) = pending_snap {
                            let base = (*snap.base).clone();
                            let top = (*snap.top).clone();
                            let (w, h) = base.dimensions();
                            let raw_rgba = rgb_to_rgba(&base);
                            let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                .map(crate::thumbs::rgba_to_render_image);
                            let mut session = match EditorSession::new(
                                req.row_idx,
                                req.raw_page.clone(),
                                req.top_page.clone(),
                                base,
                                top,
                                Some(snap.mask),
                                snap.review_text,
                                snap.meta.saved_png_path.clone(),
                            ) {
                                Ok(s) => s,
                                Err(msg) => {
                                    if !req.is_prefetch {
                                        let _ = worker_tx.send(WorkerEvent::JobError {
                                            job_id: None,
                                            preview_seq: Some(req.seq),
                                            message: msg,
                                            fatal: false,
                                        });
                                    }
                                    continue;
                                }
                            };
                            if snap.save_failed {
                                session.mark_dirty_after_save_error();
                            }
                            let data = PreviewData {
                                title: req.raw_page.display_name,
                                raw_image,
                                out_image: None,
                                mask_image: None,
                                width: w,
                                height: h,
                                warning: None,
                                elapsed_ms: start.elapsed().as_millis(),
                                page_reports: Vec::new(),
                                editor: Some(session),
                            };
                            if req.is_prefetch {
                                let _ = worker_tx.send(WorkerEvent::PreviewPrefetched {
                                    match_epoch: req.match_epoch,
                                    prefetch_gen: req.prefetch_gen,
                                    row_idx: req.row_idx,
                                    data,
                                });
                            } else {
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data,
                                });
                            }
                            continue;
                        }
                        if req.prefer_project && mrp_path.is_file() {
                            if let Ok(loaded) = load_lightweight_project_layers(&mrp_path) {
                                let (w, h) = loaded.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&loaded.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let session = match EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    loaded.base,
                                    loaded.top,
                                    Some(loaded.mask),
                                    loaded.review_text,
                                    loaded.meta.saved_png_path.clone(),
                                ) {
                                    Ok(s) => s,
                                    Err(msg) => {
                                        if !req.is_prefetch {
                                            let _ = worker_tx.send(WorkerEvent::JobError {
                                                job_id: None,
                                                preview_seq: Some(req.seq),
                                                message: msg,
                                                fatal: false,
                                            });
                                        }
                                        continue;
                                    }
                                };
                                let data = PreviewData {
                                    title: req.raw_page.display_name,
                                    raw_image,
                                    out_image: None,
                                    mask_image: None,
                                    width: w,
                                    height: h,
                                    warning: None,
                                    elapsed_ms: start.elapsed().as_millis(),
                                    page_reports: Vec::new(),
                                    editor: Some(session),
                                };
                                if req.is_prefetch {
                                    let _ = worker_tx.send(WorkerEvent::PreviewPrefetched {
                                        match_epoch: req.match_epoch,
                                        prefetch_gen: req.prefetch_gen,
                                        row_idx: req.row_idx,
                                        data,
                                    });
                                } else {
                                    let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                        seq: req.seq,
                                        data,
                                    });
                                }
                                continue;
                            }
                        }

                        if req.is_prefetch {
                            continue;
                        }

                        if cached_engine.is_none() {
                            let caps = if req.capabilities.all().is_empty() {
                                probe_capabilities_with_manager(
                                    &worker_sm,
                                    None,
                                    req.cfg_v2.resource.use_gpu_directml,
                                    false,
                                )
                            } else {
                                req.capabilities.clone()
                            };
                            match caps.build_render_engine(
                                &worker_sm,
                                &req.cfg_v2,
                                req.no_mask,
                                None,
                            ) {
                                Ok(e) => cached_engine = Some(e),
                                Err(e) => {
                                    let _ = worker_tx.send(WorkerEvent::JobError {
                                        job_id: None,
                                        preview_seq: Some(req.seq),
                                        message: format!("渲染引擎初始化失败: {e}"),
                                        fatal: false,
                                    });
                                    continue;
                                }
                            }
                        }
                        let engine = cached_engine.as_mut().unwrap();
                        let ctx = RunContext::new();
                        match engine.render_page_from_plan(&req.page_plan, &req.cfg_v2, &ctx) {
                            Ok(layers) => {
                                let (w, h) = layers.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&layers.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let warnings: Vec<String> = layers
                                    .reports
                                    .iter()
                                    .flat_map(|r| r.warning_codes.iter().cloned())
                                    .collect();
                                let warning = if warnings.is_empty() {
                                    None
                                } else {
                                    Some(warnings.join("; "))
                                };
                                let session = match EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    layers.base,
                                    layers.top,
                                    layers.mask,
                                    layers.review_text,
                                    None,
                                ) {
                                    Ok(s) => s,
                                    Err(msg) => {
                                        let _ = worker_tx.send(WorkerEvent::JobError {
                                            job_id: None,
                                            preview_seq: Some(req.seq),
                                            message: msg,
                                            fatal: false,
                                        });
                                        continue;
                                    }
                                };
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data: PreviewData {
                                        title: req.raw_page.display_name,
                                        raw_image,
                                        out_image: None,
                                        mask_image: None,
                                        width: w,
                                        height: h,
                                        warning,
                                        elapsed_ms: start.elapsed().as_millis(),
                                        page_reports: layers.reports,
                                        editor: Some(session),
                                    },
                                });
                            }
                            Err(e) => {
                                let _ = worker_tx.send(WorkerEvent::JobError {
                                    job_id: None,
                                    preview_seq: Some(req.seq),
                                    message: format!("试做失败: {e}"),
                                    fatal: false,
                                });
                            }
                        }
                    }
                })
                .ok();
            self.runtime.editor_worker_tx = Some(req_tx);
            self.runtime.editor_worker_cfg_key = Some(cfg_key);
        }

        if let Some(worker) = &self.runtime.editor_worker_tx {
            let _ = worker.send(EditorRenderRequest {
                seq,
                match_epoch: self.match_epoch,
                prefetch_gen: self.editor_prefetch_gen,
                row_idx,
                raw_page: item.raw_page,
                top_page: Some(matched),
                page_plan,
                cfg_v2,
                no_mask,
                raw_root: self.config.match_to_dir.clone(),
                capabilities,
                prefer_project,
                is_prefetch: false,
            });
        }
    }

    pub fn prefetch_adjacent_editor_page(&mut self, current_row: usize) {
        let rows = self.editable_rows();
        let Some(pos) = rows.iter().position(|&r| r == current_row) else {
            return;
        };
        let Some(&next_row) = rows.get(pos + 1) else {
            return;
        };
        if self.editor_prefetch_cache.iter().any(|(r, _)| *r == next_row) {
            return;
        }
        let Some(item) = self.match_items.get(next_row).cloned() else {
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            return;
        };
        let mrp_path = resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
        if !mrp_path.is_file() {
            return;
        }
        let Some(worker) = &self.runtime.editor_worker_tx else {
            return;
        };
        let no_mask = self.blank_patch();
        let cfg_v2 = ConfigV2::from_legacy(&self.config);
        let page_plan = PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        };
        let _ = worker.send(EditorRenderRequest {
            seq: self.preview_seq,
            match_epoch: self.match_epoch,
            prefetch_gen: self.editor_prefetch_gen,
            row_idx: next_row,
            raw_page: item.raw_page,
            top_page: Some(matched),
            page_plan,
            cfg_v2,
            no_mask,
            raw_root: self.config.match_to_dir.clone(),
            capabilities: self.runtime.capabilities.clone(),
            prefer_project: true,
            is_prefetch: true,
        });
    }

    pub fn editable_rows(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                (!self.excluded(item) && item.match_page.is_some()).then_some(idx)
            })
            .collect();
        if self.editor_sort_anomalies {
            rows.sort_by(|&a, &b| {
                let issue_a = self.editor_row_issue_pixels(a);
                let issue_b = self.editor_row_issue_pixels(b);
                let rev_a = self.page_needs_review(a);
                let rev_b = self.page_needs_review(b);
                let ord = issue_b.cmp(&issue_a).then(rev_b
                    .cmp(&rev_a))
                    .then_with(|| {
                        let mae_a = self.page_alignment_metrics(a).map(|m| m.mae_after);
                        let mae_b = self.page_alignment_metrics(b).map(|m| m.mae_after);
                        match (mae_a, mae_b) {
                            (Some(x), Some(y)) => y.total_cmp(&x),
                            (Some(_), None) => std::cmp::Ordering::Less,
                            (None, Some(_)) => std::cmp::Ordering::Greater,
                            (None, None) => std::cmp::Ordering::Equal,
                        }
                    })
                    .then_with(|| a.cmp(&b));
                if self.editor_sort_desc {
                    ord.reverse()
                } else {
                    ord
                }
            });
        } else if self.editor_sort_desc {
            rows.reverse();
        }
        rows
    }

    pub fn editor_row_issue_pixels(&self, row_idx: usize) -> usize {
        if let Some(editor) = self.preview.as_ref().and_then(|p| p.editor.as_ref()) {
            if editor.row_idx == row_idx {
                return editor.issue_pixel_count;
            }
        }
        self.editor_issue_pixels.get(&row_idx).copied().unwrap_or(0)
    }

    pub fn trigger_editor_anomaly_scan(&mut self, force: bool) {
        if self.editor_anomaly_scanning {
            return;
        }
        let targets: Vec<(usize, PathBuf)> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(row_idx, item)| {
                if self.excluded(item) || item.match_page.is_none() {
                    return None;
                }
                if !force && self.editor_issue_pixels.contains_key(&row_idx) {
                    return None;
                }
                let mrp_path =
                    resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
                Some((row_idx, mrp_path))
            })
            .collect();
        if targets.is_empty() {
            return;
        }
        self.editor_anomaly_scanning = true;
        self.editor_anomaly_scan_seq = self.editor_anomaly_scan_seq.wrapping_add(1);
        let scan_seq = self.editor_anomaly_scan_seq;
        let tx = self.runtime.event_tx.clone();
        if std::thread::Builder::new()
            .name("editor-anomaly-scan".into())
            .spawn(move || {
                use rayon::prelude::*;
                static ANOMALY_SCAN_POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> =
                    std::sync::OnceLock::new();
                let pool = ANOMALY_SCAN_POOL.get_or_init(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .thread_name(|idx| format!("editor-anomaly-scan-{idx}"))
                        .build()
                        .ok()
                });
                let compute = || {
                    targets
                        .into_par_iter()
                        .filter_map(|(row_idx, mrp_path)| {
                            if !mrp_path.is_file() {
                                return None;
                            }
                            compute_project_issue_pixels(&mrp_path)
                                .ok()
                                .map(|cnt| (row_idx, cnt))
                        })
                        .collect()
                };
                let counts: BTreeMap<usize, usize> = match pool {
                    Some(p) => p.install(compute),
                    None => compute(),
                };
                let _ = tx.send(WorkerEvent::EditorAnomaliesScanned { scan_seq, counts });
            })
            .is_err()
        {
            self.editor_anomaly_scanning = false;
        }
    }

    pub fn editor_row_has_saved_project(&self, row_idx: usize) -> bool {
        self.editor_saved_rows.contains(&row_idx)
    }

    pub fn editor_adjust_brush(&mut self, delta: i32) {
        let next = (self.editor_brush_radius as i32 + delta)
            .clamp(MIN_BRUSH_RADIUS as i32, MAX_BRUSH_RADIUS as i32) as u32;
        self.editor_brush_radius = next;
    }

    pub fn editor_zoom_by_at(
        &mut self,
        factor: f32,
        anchor_rel_to_viewport_center: Option<(f32, f32)>,
    ) {
        let old_zoom = self.editor_zoom.clamp(MIN_EDITOR_ZOOM, MAX_EDITOR_ZOOM);
        let new_zoom = (old_zoom * factor).clamp(MIN_EDITOR_ZOOM, MAX_EDITOR_ZOOM);
        let ratio = new_zoom / old_zoom;
        let (ax, ay) = anchor_rel_to_viewport_center.unwrap_or((0.0, 0.0));
        self.editor_pan.0 = self.editor_pan.0 * ratio + ax * (1.0 - ratio);
        self.editor_pan.1 = self.editor_pan.1 * ratio + ay * (1.0 - ratio);
        self.editor_zoom = new_zoom;
    }

    pub fn editor_zoom_by(&mut self, factor: f32) {
        self.editor_zoom_by_at(factor, None);
    }

    pub fn editor_reset_view(&mut self) {
        self.editor_zoom = 1.0;
        self.editor_pan = (0.0, 0.0);
    }

    pub fn settle_editor_tiles_if_due(&mut self) -> bool {
        let show_mask = self.show_mask_overlay;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return false;
        };
        if !editor.is_tile_settle_due() {
            return false;
        }
        let dropped = editor.settle_stroke_tiles(show_mask);
        self.runtime.pending_drop_images.extend(dropped);
        true
    }

    pub fn editor_adjust_top_opacity(&mut self, delta: i32) {
        if !self.editor_stage_layer.is_output() {
            return;
        }
        let next = (self.editor_top_opacity as i32 + delta).clamp(0, 100) as u8;
        self.editor_set_top_opacity(next);
    }

    pub fn editor_set_top_opacity(&mut self, value: u8) {
        if !self.editor_stage_layer.is_output() {
            return;
        }
        let next = value.min(100);
        if next == self.editor_top_opacity {
            return;
        }
        self.editor_top_opacity = next;
        let show_mask = self.show_mask_overlay;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            if editor.has_stroke_tiles() {
                let dropped = editor.sync_display_style(show_mask, next);
                self.runtime.pending_drop_images.extend(dropped);
            }
        }
    }

    pub fn editor_effective_top_opacity(&self) -> f32 {
        if self.editor_stage_layer.is_output() {
            (self.editor_top_opacity.min(100) as f32) / 100.0
        } else {
            1.0
        }
    }

    pub fn editor_toggle_left_layer(&mut self) {
        self.editor_left_show_top = !self.editor_left_show_top;
        if self.editor_left_show_top {
            if let Some(ed) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                ed.ensure_top_image();
            }
        }
    }

    pub fn editor_cycle_stage_layer(&mut self) {
        self.editor_stage_layer = self.editor_stage_layer.next();
        self.opacity_slider_dragging = false;
        if !self.editor_stage_layer.is_output() {
            let dropped = self.editor_end_stroke();
            self.runtime.pending_drop_images.extend(dropped);
            let show_mask = self.show_mask_overlay;
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                if editor.has_stroke_tiles() {
                    let tile_dropped = editor.settle_stroke_tiles(show_mask);
                    self.runtime.pending_drop_images.extend(tile_dropped);
                }
            }
        }
        if self.editor_stage_layer == crate::editor::EditorStageLayer::Top {
            if let Some(ed) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                ed.ensure_top_image();
            }
        }
    }

    pub fn editor_toggle_mask_overlay(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        self.show_mask_overlay = !self.show_mask_overlay;
        let show_mask = self.show_mask_overlay;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return Vec::new();
        };
        if editor.has_stroke_tiles() {
            return editor.settle_stroke_tiles(show_mask);
        }
        if show_mask {
            return editor.sync_dirty_mask_tiles();
        }
        Vec::new()
    }

    pub fn editor_toggle_issue_overlay(&mut self) -> Option<Arc<gpui::RenderImage>> {
        self.show_issue_overlay = !self.show_issue_overlay;
        if self.show_issue_overlay {
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                let old = editor.ensure_issue_overlay();
                self.editor_issue_pixels
                    .insert(editor.row_idx, editor.issue_pixel_count);
                return old;
            }
        }
        None
    }

    pub fn editor_adjust_hardness(&mut self, delta: i32) {
        let next = (self.editor_brush_hardness as i32 + delta).clamp(0, 100);
        self.editor_brush_hardness = next as u32;
    }

    pub fn editor_begin_stroke(
        &mut self,
        mode: BrushStrokeMode,
        x: f32,
        y: f32,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (changed, stroke_dropped) =
            editor.begin_stroke(mode, x, y, radius, hardness, sync_mask);
        dropped.extend(stroke_dropped);
        (changed, dropped)
    }

    pub fn editor_continue_stroke(&mut self, x: f32, y: f32) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if !self.editor_stage_layer.is_output() {
            return (false, Vec::new());
        }
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (changed, stroke_dropped) =
            editor.continue_stroke(x, y, radius, hardness, sync_mask);
        dropped.extend(stroke_dropped);
        (changed, dropped)
    }

    pub fn editor_end_stroke(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        let sync_mask = self.show_mask_overlay;
        let sync_issue = self.show_issue_overlay;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            let dropped = editor.end_stroke(sync_mask, sync_issue);
            if !editor.issue_overlay_dirty {
                self.editor_issue_pixels
                    .insert(editor.row_idx, editor.issue_pixel_count);
            }
            return dropped;
        }
        Vec::new()
    }

    pub fn editor_undo(&mut self) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        let sync_mask = self.show_mask_overlay;
        let sync_issue = self.show_issue_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (ok, undo_dropped) = editor.undo(sync_mask, sync_issue);
        dropped.extend(undo_dropped);
        if ok {
            if !editor.issue_overlay_dirty {
                self.editor_issue_pixels
                    .insert(editor.row_idx, editor.issue_pixel_count);
            }
            self.status_message = "已撤销".to_string();
        }
        (ok, dropped)
    }

    pub fn save_current_editor_page_async(&mut self) -> Result<PathBuf, String> {
        let raw_root = self.config.match_to_dir.clone();
        let Some(row_idx) = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .map(|e| e.row_idx)
        else {
            return if self.preview.is_none() {
                Err("当前没有打开编辑中的页面".to_string())
            } else {
                Err("当前预览不支持编辑保存".to_string())
            };
        };
        if self.is_editor_row_remaking(row_idx) || self.is_editor_row_queued_for_remake(row_idx) {
            return Err("当前页正在重嵌或排队重嵌中，请等待完成后再保存".to_string());
        }
        let editor = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .expect("editor checked above");
        let png_path = editor
            .saved_output_path
            .clone()
            .unwrap_or_else(|| output_png_path_for_page(&raw_root, &editor.raw_page));
        let mrp_path = resolve_existing_project_path(&raw_root, &editor.raw_page);
        let (w, h) = editor.dimensions();
        let recompute_issue_pixels = editor.issue_overlay_dirty;
        let issue_pixel_count = editor.issue_pixel_count;
        let meta = ProjectMeta {
            version: 1,
            raw_path: editor.raw_page.path.clone(),
            raw_region: editor.raw_page.region,
            top_path: editor.top_page.as_ref().map(|p| p.path.clone()),
            width: w,
            height: h,
            saved_png_path: Some(png_path.clone()),
            edited: true,
            issue_pixel_count: if recompute_issue_pixels {
                None
            } else {
                Some(issue_pixel_count)
            },
        };
        let base = Arc::clone(&editor.base);
        let top = Arc::clone(&editor.top);
        let mask = editor.mask.clone();
        let review_text = editor.review_text.clone();

        self.editor_save_seq = self.editor_save_seq.wrapping_add(1);
        let save_seq = self.editor_save_seq;
        let match_epoch = self.match_epoch;

        if self.runtime.editor_save_tx.is_none() {
            let (save_tx, save_rx) = flume::unbounded::<EditorSaveRequest>();
            let worker_tx = self.runtime.event_tx.clone();
            let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
            std::thread::Builder::new()
                .name("editor-save-worker".into())
                .spawn(move || {
                    while let Ok(req) = save_rx.recv() {
                        let mut meta = req.meta;
                        let issue_pixel_count = if req.recompute_issue_pixels {
                            let cnt = req.review_text.as_ref().map_or(0, |text| {
                                let issue_mask = manga_core::overlay_quality::audit_issue_mask(
                                    &req.base,
                                    &req.top,
                                    &req.mask,
                                    text,
                                );
                                issue_mask.as_raw().iter().filter(|&&v| v > 0).count()
                            });
                            meta.issue_pixel_count = Some(cnt);
                            cnt
                        } else {
                            meta.issue_pixel_count.unwrap_or(0)
                        };
                        let res = (|| -> Result<(), String> {
                            if let Some(parent) = req.png_path.parent() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("无法创建成图输出目录: {e}"))?;
                            }
                            let flattened = manga_core::project::composite_direct_overlay(
                                &req.base,
                                &req.top,
                                &req.mask,
                            );
                            flattened
                                .save(&req.png_path)
                                .map_err(|e| format!("保存成图失败: {e}"))?;
                            save_lightweight_project(
                                &req.mrp_path,
                                &meta,
                                &req.top,
                                &req.mask,
                                req.review_text.as_ref(),
                            )
                            .map_err(|e| format!("保存轻量化工程 (.mrp) 失败: {e}"))?;
                            Ok(())
                        })();
                        if let Ok(mut pending) = pending_saves.lock() {
                            if let Some(entry) = pending.get_mut(&req.mrp_path) {
                                if entry.save_seq == req.save_seq {
                                    if res.is_ok() {
                                        pending.remove(&req.mrp_path);
                                    } else {
                                        entry.save_failed = true;
                                    }
                                }
                            }
                        }
                        let _ = worker_tx.send(WorkerEvent::EditorPageSaved {
                            save_seq: req.save_seq,
                            match_epoch: req.match_epoch,
                            row_idx: req.row_idx,
                            png_path: req.png_path,
                            mrp_path: req.mrp_path,
                            issue_pixel_count,
                            result: res,
                        });
                    }
                })
                .map_err(|e| format!("无法启动后台导出线程: {e}"))?;
            self.runtime.editor_save_tx = Some(save_tx);
        }

        if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
            pending.insert(
                mrp_path.clone(),
                PendingSaveSnapshot {
                    save_seq,
                    save_failed: false,
                    meta: meta.clone(),
                    base: Arc::clone(&base),
                    top: Arc::clone(&top),
                    mask: mask.clone(),
                    review_text: review_text.clone(),
                },
            );
        }

        let req = EditorSaveRequest {
            save_seq,
            match_epoch,
            row_idx,
            recompute_issue_pixels,
            png_path: png_path.clone(),
            mrp_path: mrp_path.clone(),
            meta,
            base,
            top,
            mask,
            review_text,
        };
        let tx = self
            .runtime
            .editor_save_tx
            .as_ref()
            .ok_or_else(|| "后台导出通道未初始化".to_string())?;
        if let Err(e) = tx.send(req) {
            if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
                if pending
                    .get(&mrp_path)
                    .is_some_and(|s| s.save_seq == save_seq)
                {
                    pending.remove(&mrp_path);
                }
            }
            return Err(format!("提交后台导出任务失败: {e}"));
        }
        self.editor_save_in_flight += 1;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            if editor.row_idx == row_idx {
                editor.mark_saved();
                editor.last_save_seq = save_seq;
                editor.saved_output_path = Some(png_path.clone());
            }
        }
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        if !recompute_issue_pixels {
            self.editor_issue_pixels.insert(row_idx, issue_pixel_count);
        }
        self.editor_saved_rows.insert(row_idx);
        self.error_message = None;
        Ok(png_path)
    }

    pub fn editor_navigate_to(&mut self, target_row: usize, auto_save: bool) {
        if self.has_non_preview_running_job() && !self.batch_lifecycle.is_active() {
            return;
        }
        if auto_save && self.has_saveable_dirty_editor() {
            if let Err(err) = self.save_current_editor_page_async() {
                self.error_message = Some(err.clone());
                self.status_message = format!("自动保存失败：{err}");
                return;
            }
        }
        self.selected_row = Some(target_row);
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        if let Some(pos) = self
            .editor_prefetch_cache
            .iter()
            .position(|(r, _)| *r == target_row)
        {
            if let Some((_, mut data)) = self.editor_prefetch_cache.remove(pos) {
                let title = data.title.clone();
                let mut dropped_issue = None;
                if let Some(ed) = data.editor.as_mut() {
                    if self.editor_left_show_top {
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
                self.preview_seq = self.preview_seq.wrapping_add(1);
                self.latest_preview_seq
                    .store(self.preview_seq, Ordering::Relaxed);
                self.clear_preview_loading_state();
                if let Some(old) = self.preview.replace(data) {
                    self.queue_drop_preview(old);
                }
                self.preview_open = true;
                self.error_message = None;
                self.status_message = format!("已切换：{}（预读秒开）", title);
                self.prefetch_adjacent_editor_page(target_row);
                return;
            }
        }
        self.open_editor_row_if_remade(target_row);
    }

    pub fn editor_step_page(&mut self, delta: isize) -> Option<usize> {
        if delta == 0 {
            return None;
        }
        let rows = self.editable_rows();
        if rows.is_empty() {
            return None;
        }
        let active_row = self.selected_row.or_else(|| {
            self.preview
                .as_ref()
                .and_then(|p| p.editor.as_ref().map(|e| e.row_idx))
        });
        let next_pos = match active_row.and_then(|r| rows.iter().position(|&x| x == r)) {
            Some(pos) => {
                let target = pos.checked_add_signed(delta)?;
                if target >= rows.len() {
                    return None;
                }
                target
            }
            None if delta > 0 => 0,
            None => rows.len() - 1,
        };
        let target_row = rows[next_pos];
        let auto_save = self.editor_auto_save_on_switch;
        self.editor_navigate_to(target_row, auto_save);
        (self.selected_row == Some(target_row)).then_some(next_pos)
    }

    pub fn open_editor_for_row(&mut self, row_idx: usize) {
        self.active_tab = ActiveTab::Editor;
        self.drawer_open = false;
        self.selected_row = Some(row_idx);
        self.selected_candidate = None;
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        self.open_editor_row_if_remade(row_idx);
    }

    pub fn start_editor_queue_load_async(&mut self) {
        if !self.match_items.is_empty() || self.editor_queue_loading {
            return;
        }
        if !self.config.match_to_dir.is_dir() || !self.config.match_from_dir.is_dir() {
            return;
        }
        self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
        self.editor_queue_loading = true;
        let load_seq = self.editor_queue_load_seq;
        let raw_dir = self.config.match_to_dir.clone();
        let top_dir = self.config.match_from_dir.clone();
        let raw_recursive = self.config.match_to_son;
        let top_recursive = self.config.match_from_son;
        let tx = self.runtime.event_tx.clone();

        if std::thread::Builder::new()
            .name("editor-queue-loader".into())
            .spawn(move || {
                let (raw_res, cand_res) = rayon::join(
                    || scan_pages(&raw_dir, raw_recursive, true),
                    || scan_pages(&top_dir, top_recursive, true),
                );
                let (Ok(raw_pages), Ok(candidate_pages)) = (raw_res, cand_res) else {
                    let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                        load_seq,
                        raw_pages: Vec::new(),
                        candidate_pages: Vec::new(),
                        items: Vec::new(),
                        saved_rows: HashSet::new(),
                        excluded: HashSet::new(),
                    });
                    return;
                };
                if raw_pages.is_empty() || candidate_pages.is_empty() {
                    let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                        load_seq,
                        raw_pages,
                        candidate_pages,
                        items: Vec::new(),
                        saved_rows: HashSet::new(),
                        excluded: HashSet::new(),
                    });
                    return;
                }

                let raw_keys: HashSet<(PathBuf, CropRegion)> = raw_pages
                    .iter()
                    .map(|p| (p.relative_path.clone(), p.region))
                    .collect();
                let cand_map: std::collections::HashMap<(PathBuf, CropRegion), PageRef> =
                    candidate_pages
                        .iter()
                        .map(|p| ((p.relative_path.clone(), p.region), p.clone()))
                        .collect();

                let mut restored = None;
                if let Ok(Some(saved_state)) = load_match_state(&raw_dir) {
                    let has_matching_path = saved_state.items.iter().any(|entry| {
                        let raw_ok =
                            raw_keys.contains(&(entry.raw_relative_path.clone(), entry.raw_region));
                        let cand_ok = entry
                            .matched_relative_path
                            .as_ref()
                            .zip(entry.matched_region)
                            .is_some_and(|(mp, mr)| cand_map.contains_key(&(mp.clone(), mr)));
                        raw_ok && cand_ok
                    });
                    if saved_state.candidate_dir == top_dir || has_matching_path {
                        let entry_map: std::collections::HashMap<
                            (PathBuf, CropRegion),
                            &PersistedMatchEntry,
                        > = saved_state
                            .items
                            .iter()
                            .map(|e| ((e.raw_relative_path.clone(), e.raw_region), e))
                            .collect();
                        let items: Vec<MatchItem> = raw_pages
                            .iter()
                            .map(|rp| {
                                if let Some(entry) =
                                    entry_map.get(&(rp.relative_path.clone(), rp.region))
                                {
                                    let match_page = entry
                                        .matched_relative_path
                                        .as_ref()
                                        .zip(entry.matched_region)
                                        .and_then(|(mp, mr)| {
                                            cand_map.get(&(mp.clone(), mr)).cloned()
                                        });
                                    let similarity = if entry.matched_relative_path.is_some()
                                        && match_page.is_none()
                                    {
                                        None
                                    } else {
                                        entry.similarity
                                    };
                                    let is_locked =
                                        entry.locked || entry.source == MatchSource::Manual;
                                    let decision = if is_locked {
                                        let raw_id = page_id_from_ref(rp);
                                        let cand_id = match_page.as_ref().map(page_id_from_ref);
                                        let mut d = MatchDecision::auto(
                                            raw_id,
                                            cand_id,
                                            similarity,
                                            Vec::new(),
                                            if match_page.is_some() {
                                                MatchStatus::Confirmed
                                            } else {
                                                MatchStatus::Unmatched
                                            },
                                            Some("已锁定".to_string()),
                                        );
                                        d.source = entry.source;
                                        d.locked = true;
                                        Some(d)
                                    } else {
                                        None
                                    };
                                    MatchItem {
                                        raw_page: rp.clone(),
                                        match_page,
                                        source: entry.source,
                                        similarity,
                                        decision,
                                    }
                                } else {
                                    MatchItem {
                                        raw_page: rp.clone(),
                                        match_page: None,
                                        source: MatchSource::Auto,
                                        similarity: None,
                                        decision: None,
                                    }
                                }
                            })
                            .collect();
                        let excluded_keys: HashSet<(PathBuf, CropRegion)> = saved_state
                            .excluded
                            .iter()
                            .map(|k| (k.relative_path.clone(), k.region))
                            .collect();
                        let excluded: HashSet<PageId> = raw_pages
                            .iter()
                            .filter(|rp| {
                                excluded_keys.contains(&(rp.relative_path.clone(), rp.region))
                            })
                            .map(page_id_from_ref)
                            .collect();
                        restored = Some((items, excluded));
                    }
                }

                let (items, excluded) = if let Some((items, excluded)) = restored {
                    (items, excluded)
                } else if raw_pages
                    .iter()
                    .any(|rp| resolve_existing_project_path(&raw_dir, rp).is_file())
                {
                    // Legacy folders with existing .mrp projects still fall back cleanly for Editor.
                    let by_name = match_by_name(&raw_pages, &candidate_pages).ok();
                    let use_items = match by_name {
                        Some(items) if items.iter().any(|i| i.match_page.is_some()) => Some(items),
                        _ => match_by_order(&raw_pages, &candidate_pages).ok(),
                    };
                    (use_items.unwrap_or_default(), HashSet::new())
                } else {
                    (Vec::new(), HashSet::new())
                };

                let saved_rows: HashSet<usize> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, item)| {
                        resolve_existing_project_path(&raw_dir, &item.raw_page)
                            .is_file()
                            .then_some(idx)
                    })
                    .collect();
                let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                    load_seq,
                    raw_pages,
                    candidate_pages,
                    items,
                    saved_rows,
                    excluded,
                });
            })
            .is_err()
        {
            self.editor_queue_loading = false;
        }
    }

    pub fn switch_tab(&mut self, tab: ActiveTab) {
        if self.active_tab == ActiveTab::Editor && tab != ActiveTab::Editor {
            if self.has_saveable_dirty_editor() {
                if let Err(err) = self.save_current_editor_page_async() {
                    self.error_message = Some(err.clone());
                    self.status_message = format!("自动保存失败：{err}");
                    return;
                }
                self.status_message = "正在保存当前编辑...".to_string();
            } else if self.editor_save_in_flight > 0 {
                self.status_message = format!(
                    "仍有 {} 个后台保存任务进行中，请勿立即退出",
                    self.editor_save_in_flight
                );
            }
            self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
            self.release_idle_editor_workers();
        }
        self.active_tab = tab;
        self.drawer_open = false;
        self.open_settings_dropdown = None;
        self.sort_menu_open = false;
        self.editor_sort_menu_open = false;
        if tab == ActiveTab::Editor {
            if self.match_items.is_empty() {
                self.start_editor_queue_load_async();
            } else {
                self.trigger_editor_anomaly_scan(false);
                let need_load = self.preview.as_ref().and_then(|p| p.editor.as_ref()).is_none();
                if need_load {
                    let rows = self.editable_rows();
                    let target = self
                        .selected_row
                        .filter(|r| rows.contains(r))
                        .or_else(|| {
                            rows.iter()
                                .copied()
                                .find(|r| self.editor_saved_rows.contains(r))
                        })
                        .or_else(|| rows.first().copied());
                    if let Some(row) = target {
                        self.selected_row = Some(row);
                        self.open_editor_row_if_remade(row);
                    }
                }
            }
        }
    }

    pub fn close_editor(&mut self) {
        if self.has_saveable_dirty_editor() {
            if let Err(err) = self.save_current_editor_page_async() {
                self.error_message = Some(err.clone());
                self.status_message = format!("自动保存失败：{err}");
                return;
            }
            self.status_message = "正在保存当前编辑...".to_string();
        } else if self.editor_save_in_flight > 0 {
            self.status_message = format!(
                "仍有 {} 个后台保存任务进行中，请等待保存完成",
                self.editor_save_in_flight
            );
        }
        self.preview_open = false;
        if let Some(old) = self.preview.take() {
            self.queue_drop_preview(old);
        }
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.latest_preview_seq
            .store(self.preview_seq, Ordering::Relaxed);
        self.clear_preview_loading_state();
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        self.release_idle_editor_workers();
        self.clear_prefetch_cache();
        if self.active_tab == ActiveTab::Editor {
            self.active_tab = ActiveTab::Remake;
        }
    }

}
