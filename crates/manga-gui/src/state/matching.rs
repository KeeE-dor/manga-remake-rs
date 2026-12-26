use super::*;

impl AppState {
    pub fn clear_match_row(&mut self, row_idx: usize) {
        if self.run_state.is_running {
            return;
        }
        self.reset_batch_history();
        self.selected_candidate = None;
        if let Some(item) = self.match_items.get_mut(row_idx) {
            let raw_id = page_id_from_ref(&item.raw_page);
            item.match_page = None;
            item.source = MatchSource::Manual;
            item.similarity = None;
            item.decision = Some(MatchDecision::manual(
                raw_id,
                None,
                MatchStatus::Unmatched,
                Some("人工清除".to_string()),
            ));
            let name = item.raw_page.display_name.clone();
            self.match_stats = MatchStats::from_items(&self.match_items);
            self.status_message = format!("已取消匹配：{name}（已锁定）");
            self.persist_match_state();
        }
        self.invalidate_editor_preview_row(row_idx);
    }

    pub fn begin_pairing(&mut self, row: usize) {
        if self.run_state.is_running || row >= self.match_items.len() {
            return;
        }
        self.selected_row = Some(row);
        self.selected_candidate = None;
        self.drawer_open = true;
        self.status_message = format!("正在为第 {} 页选择汉化图", row + 1);
    }

    pub fn candidate_owners(&self, candidate: usize, except: usize) -> Vec<usize> {
        let Some(target) = self.candidate_pages.get(candidate) else {
            return Vec::new();
        };
        self.match_items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| {
                let p = item.match_page.as_ref()?;
                (i != except && p.path == target.path && p.region == target.region).then_some(i)
            })
            .collect()
    }

    pub fn candidate_owner(&self, candidate: usize, except: usize) -> Option<usize> {
        self.candidate_owners(candidate, except).into_iter().next()
    }

    pub fn candidate_order(&self, row: usize) -> Vec<(usize, Option<f32>)> {
        let scores = self
            .cached_similarity_matrix
            .as_ref()
            .and_then(|m| m.get(row));
        let mut order: Vec<_> = (0..self.candidate_pages.len())
            .map(|i| {
                (
                    i,
                    scores
                        .and_then(|v| v.get(i))
                        .copied()
                        .flatten()
                        .filter(|x| x.is_finite()),
                )
            })
            .collect();
        order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        order
    }

    pub fn pick_candidate(&mut self, row: usize, cand: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || row >= self.match_items.len()
            || cand >= self.candidate_pages.len()
        {
            return;
        }
        if self.candidate_owner(cand, row).is_some() {
            self.selected_candidate = Some(cand);
            self.status_message = "这张汉化图已有配对，请确认是否调整".into();
            return;
        }
        self.selected_candidate = None;
        self.override_match_row(row, cand);
    }

    pub fn confirm_reuse(&mut self, row: usize, cand: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || self.selected_candidate != Some(cand)
            || row >= self.match_items.len()
            || cand >= self.candidate_pages.len()
        {
            return;
        }
        let prev_allow = self.allow_duplicate_manual;
        self.allow_duplicate_manual = true;
        self.override_match_row(row, cand);
        self.allow_duplicate_manual = prev_allow;
        self.selected_candidate = None;
        let cand_name = self.candidate_pages[cand].display_name.clone();
        self.status_message = format!("第 {} 页已复用汉化图 {}（保留原有配对）", row + 1, cand_name);
    }

    pub fn confirm_transfer(&mut self, row: usize, cand: usize, owner: usize) {
        if self.run_state.is_running
            || self.selected_row != Some(row)
            || self.selected_candidate != Some(cand)
            || self.candidate_owner(cand, row) != Some(owner)
            || row >= self.match_items.len()
        {
            return;
        }
        let previous = self.match_items[row].match_page.as_ref();
        let replacement = previous.and_then(|p| {
            self.candidate_pages
                .iter()
                .position(|c| c.path == p.path && c.region == p.region)
        });
        // Validate both sides first, including non-unique greedy matches.
        if previous.is_some() != replacement.is_some()
            || self.match_items.iter().enumerate().any(|(i, it)| {
                i != row
                    && i != owner
                    && it.match_page.as_ref().is_some_and(|p| {
                        [Some(cand), replacement].into_iter().flatten().any(|idx| {
                            let c = &self.candidate_pages[idx];
                            c.path == p.path && c.region == p.region
                        })
                    })
            })
        {
            self.error_message = Some("存在其他重复配对，请先解除重复关联".into());
            return;
        }
        let excluded = self.excluded(&self.match_items[owner]);
        self.clear_match_row(owner);
        self.override_match_row(row, cand);
        if let Some(other) = replacement {
            self.override_match_row(owner, other);
            if excluded {
                self.excluded
                    .insert(page_id_from_ref(&self.match_items[owner].raw_page));
            }
        }
        self.selected_candidate = None;
        self.status_message = if replacement.is_some() {
            format!("第 {} 页和第 {} 页已交换汉化图", row + 1, owner + 1)
        } else {
            format!("第 {} 页已配对，第 {} 页已解除配对", row + 1, owner + 1)
        };
        self.persist_match_state();
    }

    pub fn override_match_row(&mut self, row_idx: usize, cand_idx: usize) {
        if self.run_state.is_running {
            return;
        }
        let Some(cand) = self.candidate_pages.get(cand_idx).cloned() else {
            return;
        };
        if row_idx >= self.match_items.len() {
            return;
        }
        let target_id = page_id_from_ref(&cand);
        let conflict_row = self.match_items.iter().enumerate().find_map(|(idx, it)| {
            if idx == row_idx {
                return None;
            }
            it.match_page
                .as_ref()
                .filter(|m| page_id_from_ref(m) == target_id)
                .map(|_| idx)
        });
        if let Some(other_idx) = conflict_row {
            if !self.allow_duplicate_manual {
                let msg = format!(
                    "冲突：候选页 `{}` 已被第 {:02} 行占用，未覆盖。请先解除原行或开启「允许重复候选」后再改配。",
                    cand.display_name,
                    other_idx + 1
                );
                self.error_message = Some(msg.clone());
                self.status_message = msg;
                return;
            }
        }
        self.reset_batch_history();
        self.invalidate_editor_preview_row(row_idx);
        let similarity = self
            .cached_similarity_matrix
            .as_ref()
            .and_then(|mat| mat.get(row_idx))
            .and_then(|row| row.get(cand_idx))
            .copied()
            .flatten()
            .filter(|s| s.is_finite());
        let item = &mut self.match_items[row_idx];
        let name = item.raw_page.display_name.clone();
        let cand_name = cand.display_name.clone();
        let raw_id = page_id_from_ref(&item.raw_page);
        let cand_id = page_id_from_ref(&cand);
        self.excluded.remove(&raw_id);
        item.match_page = Some(cand);
        item.source = MatchSource::Manual;
        item.similarity = similarity;
        item.decision = Some(MatchDecision::manual(
            raw_id,
            Some(cand_id),
            MatchStatus::Confirmed,
            if conflict_row.is_some() {
                Some("人工锁定（已允许重复候选）".to_string())
            } else {
                Some("人工锁定".to_string())
            },
        ));
        self.error_message = None;
        self.match_stats = MatchStats::from_items(&self.match_items);
        self.status_message = match similarity {
            Some(s) => format!(
                "已手动覆盖 {name} -> {cand_name}（已锁定 · 相似度 {:.1}%）",
                s * 100.0
            ),
            None => format!("已手动覆盖 {name} -> {cand_name}（已锁定，无模型分数）"),
        };
        self.persist_match_state();
    }

    /// Recomputes assignments purely from `cached_similarity_matrix` (0 model inference calls),
    /// preserving all user-locked manual assignments (both matched and cleared).
    pub fn recompute_assignments_for_threshold(&mut self) -> bool {
        if self.run_state.is_running {
            return false;
        }
        let Some(ref sim_matrix) = self.cached_similarity_matrix else {
            return false;
        };
        if self.raw_pages.is_empty() || self.candidate_pages.is_empty() {
            return false;
        }
        let locked_assignments = self.collect_locked_assignments();
        let manually_cleared_rows: Vec<usize> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(r, it)| {
                if it.is_locked() && it.match_page.is_none() {
                    Some(r)
                } else {
                    None
                }
            })
            .collect();

        let opts = AssignmentOptions {
            strategy: if self.config.use_hungarian_matching {
                AssignmentStrategy::Hungarian
            } else {
                AssignmentStrategy::Greedy
            },
            threshold: self.config.similar_threshold,
            locked_assignments,
            ..AssignmentOptions::default()
        };
        let decisions = assign_matches(&self.raw_pages, &self.candidate_pages, sim_matrix, &opts);
        let mut items = decisions_to_match_items(&self.raw_pages, &self.candidate_pages, decisions);
        for r in manually_cleared_rows {
            if let Some(it) = items.get_mut(r) {
                let raw_id = page_id_from_ref(&it.raw_page);
                it.match_page = None;
                it.source = MatchSource::Manual;
                it.similarity = None;
                it.decision = Some(MatchDecision::manual(
                    raw_id,
                    None,
                    MatchStatus::Unmatched,
                    Some("人工清除".to_string()),
                ));
            }
        }
        populate_missing_similarities(&mut items, &self.candidate_pages, sim_matrix);
        self.reset_batch_history();
        self.invalidate_editor_preview_all();
        self.selected_candidate = None;
        self.match_items = items;
        self.match_stats = MatchStats::from_items(&self.match_items);
        self.status_message = format!(
            "阈值已更新至 {:.2}（仅重算分配，0 次推理）：已自动 {} · 待复核 {} · 人工 {} · 未匹配 {}",
            self.config.similar_threshold,
            self.match_stats.auto_accepted_count,
            self.match_stats.needs_review_count,
            self.match_stats.manual_count,
            self.match_stats.unmatched_count,
        );
        self.persist_match_state();
        true
    }

    fn collect_locked_assignments(&self) -> Vec<(usize, usize)> {
        let mut locks = Vec::new();
        for (r, item) in self.match_items.iter().enumerate() {
            if !item.is_locked() {
                continue;
            }
            if let Some(ref matched) = item.match_page {
                let target_id = page_id_from_ref(matched);
                if let Some(c) = self
                    .candidate_pages
                    .iter()
                    .position(|cand| page_id_from_ref(cand) == target_id)
                {
                    locks.push((r, c));
                }
            }
        }
        locks
    }

    pub fn run_by_order_match(&mut self) {
        if self.run_state.is_running {
            return;
        }
        self.error_message = None;
        let raw_pages =
            match scan_pages(&self.config.match_to_dir, self.config.match_to_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let msg = format!("底图扫描失败: {e}");
                    self.error_message = Some(msg.clone());
                    self.status_message = format!("错误：{msg}");
                    return;
                }
            };
        let candidate_pages = match scan_pages(
            &self.config.match_from_dir,
            self.config.match_from_son,
            true,
        ) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("上层图扫描失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        match match_by_order(&raw_pages, &candidate_pages) {
            Ok(items) => {
                let matched_cnt = items.iter().filter(|i| i.match_page.is_some()).count();
                let total = items.len();
                let saved_rows: HashSet<usize> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, item)| {
                        resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page)
                            .is_file()
                            .then_some(idx)
                    })
                    .collect();
                self.raw_pages = raw_pages;
                self.candidate_pages = candidate_pages;
                self.reset_batch_history();
                self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
                self.editor_queue_loading = false;
                self.selected_candidate = None;
                self.editor_saved_rows = saved_rows;
                self.match_items = items;
                self.cached_similarity_matrix = None;
                self.match_stats = MatchStats::from_items(&self.match_items);
                self.selected_row = if self.match_items.is_empty() {
                    None
                } else {
                    Some(0)
                };
                self.status_message =
                    format!("按页序配对完成：{matched_cnt}/{total} 页（无模型分数，待人工复核）");
                self.persist_match_state();
            }
            Err(e) => {
                let msg = format!("按页序配对失败: {e}");
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
            }
        }
    }

    pub fn run_by_order_match_async(&mut self) {
        self.spawn_simple_match_job(false);
    }

    pub fn run_by_name_match_async(&mut self) {
        self.spawn_simple_match_job(true);
    }

    fn spawn_simple_match_job(&mut self, by_name: bool) {
        if self.run_state.is_running {
            return;
        }
        self.error_message = None;
        self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
        self.editor_queue_loading = false;
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: 0,
            current_name: if by_name { "按名字匹配" } else { "按页数匹配" }.to_string(),
            elapsed_ms: 0,
        };
        self.status_message = if by_name {
            "正在后台扫描并按名字匹配..."
        } else {
            "正在后台扫描并按页数匹配..."
        }
        .to_string();

        let raw_dir = self.config.match_to_dir.clone();
        let top_dir = self.config.match_from_dir.clone();
        let raw_recursive = self.config.match_to_son;
        let top_recursive = self.config.match_from_son;
        let tx = self.runtime.event_tx.clone();
        type LockedMatchSnapshot = (
            PageRef,
            Option<PageRef>,
            Option<f32>,
            MatchSource,
            Option<MatchDecision>,
        );
        let locked_snapshot: Vec<LockedMatchSnapshot> = self
            .match_items
            .iter()
            .filter(|it| it.is_locked())
            .map(|it| {
                (
                    it.raw_page.clone(),
                    it.match_page.clone(),
                    it.similarity,
                    it.source,
                    it.decision.clone(),
                )
            })
            .collect();

        if let Err(err) = std::thread::Builder::new()
            .name("simple-match-worker".into())
            .spawn(move || {
                let start = Instant::now();
                let (raw_res, cand_res) = rayon::join(
                    || scan_pages(&raw_dir, raw_recursive, true),
                    || scan_pages(&top_dir, top_recursive, true),
                );
                let raw_pages = match raw_res {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!("底图扫描失败: {e}")));
                        return;
                    }
                };
                let candidate_pages = match cand_res {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!("上层图扫描失败: {e}")));
                        return;
                    }
                };
                let matched = if by_name {
                    match_by_name(&raw_pages, &candidate_pages)
                } else {
                    match_by_order(&raw_pages, &candidate_pages)
                };
                match matched {
                    Ok(mut items) => {
                        if !locked_snapshot.is_empty() {
                            let locked_map: std::collections::HashMap<
                                (PathBuf, CropRegion),
                                &LockedMatchSnapshot,
                            > = locked_snapshot
                                .iter()
                                .map(|entry| ((entry.0.path.clone(), entry.0.region), entry))
                                .collect();
                            let mut locked_cands: HashSet<(PathBuf, CropRegion)> = HashSet::new();
                            let mut restored_rows = HashSet::new();
                            for (idx, item) in items.iter_mut().enumerate() {
                                if let Some((_, locked_match, sim, source, decision)) =
                                    locked_map.get(&(item.raw_page.path.clone(), item.raw_page.region))
                                {
                                    let resolved_match = locked_match.as_ref().map(|mp| {
                                        candidate_pages
                                            .iter()
                                            .find(|c| c.path == mp.path && c.region == mp.region)
                                            .cloned()
                                            .unwrap_or_else(|| mp.clone())
                                    });
                                    if let Some(ref mp) = resolved_match {
                                        locked_cands.insert((mp.path.clone(), mp.region));
                                    }
                                    item.match_page = resolved_match;
                                    item.similarity = *sim;
                                    item.source = *source;
                                    item.decision = decision.clone();
                                    restored_rows.insert(idx);
                                }
                            }
                            if !locked_cands.is_empty() {
                                for (idx, item) in items.iter_mut().enumerate() {
                                    if restored_rows.contains(&idx) {
                                        continue;
                                    }
                                    if item.match_page.as_ref().is_some_and(|mp| {
                                        locked_cands.contains(&(mp.path.clone(), mp.region))
                                    }) {
                                        item.match_page = None;
                                        item.similarity = None;
                                        item.decision = Some(MatchDecision::auto(
                                            page_id_from_ref(&item.raw_page),
                                            None,
                                            None,
                                            Vec::new(),
                                            MatchStatus::Unmatched,
                                            Some("候选页已被锁定行占用".to_string()),
                                        ));
                                    }
                                }
                            }
                        }
                        let saved_rows: HashSet<usize> = items
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, item)| {
                                resolve_existing_project_path(&raw_dir, &item.raw_page)
                                    .is_file()
                                    .then_some(idx)
                            })
                            .collect();
                        let _ = tx.send(WorkerEvent::SimpleMatchFinished {
                            by_name,
                            raw_pages,
                            candidate_pages,
                            items,
                            saved_rows,
                            elapsed_ms: start.elapsed().as_millis(),
                        });
                    }
                    Err(e) => {
                        let msg = if by_name {
                            format!("按名字匹配失败: {e}")
                        } else {
                            format!("按页序配对失败: {e}")
                        };
                        let _ = tx.send(WorkerEvent::Error(msg));
                    }
                }
            })
        {
            self.run_state.is_running = false;
            let msg = format!("启动后台匹配线程失败: {err}");
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
        }
    }

    pub fn run_match_job(&mut self) {
        if self.run_state.is_running {
            return;
        }
        if matches!(self.config.matcher_model, MatcherModel::Dinov2) && !self.runtime.capabilities.is_available(ids::MATCHER_DINOV2) {
            let msg = "匹配模型 DINOv2 暂不可用（缺少已验证模型），已阻止自动匹配并保留已有结果"
                .to_string();
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        let frozen_plan = match self.freeze_job_plan("match", Vec::new()) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        let cfg = frozen_plan.config_snapshot.to_legacy();

        self.save_settings();
        self.error_message = None;
        self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
        self.editor_queue_loading = false;
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.run_state = RunState {
            is_running: true,
            progress_done: 0,
            progress_total: 0,
            current_name: "扫描目录".to_string(),
            elapsed_ms: 0,
        };
        self.status_message = "正在扫描图片与匹配...".to_string();

        let tx = self.runtime.event_tx.clone();
        let cancel = self.cancel_flag.clone();
        let session_manager = Arc::clone(&self.runtime.session_manager);
        let capabilities = self.runtime.capabilities.clone();
        let locks: Vec<_> = self
            .collect_locked_assignments()
            .into_iter()
            .filter_map(|(r, c)| {
                Some((
                    self.raw_pages.get(r)?.clone(),
                    self.candidate_pages.get(c)?.clone(),
                ))
            })
            .collect();

        std::thread::spawn(move || {
            let start = Instant::now();
            let raw_pages = match scan_pages(&cfg.match_to_dir, cfg.match_to_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("底图扫描失败: {e}")));
                    return;
                }
            };
            let candidate_pages = match scan_pages(&cfg.match_from_dir, cfg.match_from_son, true) {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("上层图扫描失败: {e}")));
                    return;
                }
            };
            if candidate_pages.is_empty() {
                let _ = tx.send(WorkerEvent::Error(
                    "候选目录为空，无法执行自动匹配（已保留已有匹配结果）".to_string(),
                ));
                return;
            }
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(WorkerEvent::Error("匹配已取消".to_string()));
                return;
            }

            let matcher_id = match cfg.matcher_model {
                MatcherModel::ResNet50 => ids::MATCHER_RESNET50,
                MatcherModel::Dinov2 => ids::MATCHER_DINOV2,
            };
            let managed = match capabilities.load_matcher_session(
                &session_manager,
                matcher_id,
                None,
                cfg.use_gpu_directml,
            ) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "自动匹配失败（模型不可用或损坏）: {e}。已保留已有匹配结果；如需按页序配对请显式点击「按页序配对」。"
                    )));
                    return;
                }
            };

            let tx_prog = tx.clone();
            let ctx_raw = RunContext::with_cancel(cancel.clone()).with_progress(Arc::new(
                move |stage, done, total| {
                    let _ = tx_prog.send(WorkerEvent::MatchProgress(MatchProgress {
                        done,
                        total,
                        stage: stage.to_string(),
                    }));
                },
            ));
            let mut raw_extractor = ResNet50FeatureExtractor::new(Arc::clone(&managed))
                .with_stage_label("extract_raw");
            let raw_embeddings = match raw_extractor.extract(&raw_pages, &ctx_raw) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "ONNX 底图特征提取失败: {e}（已保留已有匹配结果）"
                    )));
                    return;
                }
            };

            let tx_prog2 = tx.clone();
            let ctx_cand = RunContext::with_cancel(cancel.clone()).with_progress(Arc::new(
                move |stage, done, total| {
                    let _ = tx_prog2.send(WorkerEvent::MatchProgress(MatchProgress {
                        done,
                        total,
                        stage: stage.to_string(),
                    }));
                },
            ));
            let mut cand_extractor =
                ResNet50FeatureExtractor::new(managed).with_stage_label("extract_candidate");
            let cand_embeddings = match cand_extractor.extract(&candidate_pages, &ctx_cand) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!(
                        "ONNX 候选图特征提取失败: {e}（已保留已有匹配结果）"
                    )));
                    return;
                }
            };
            let cache_hits = 0usize;
            let cache_total = 0usize;

            let similarity_matrix = compute_similarity_matrix(&raw_embeddings, &cand_embeddings);
            let locate = |pages: &[PageRef], prev: &PageRef| {
                pages.iter().position(|p| {
                    p.path == prev.path
                        && p.region == prev.region
                        && p.content_fingerprint == prev.content_fingerprint
                })
            };
            let locked_assignments = locks
                .iter()
                .filter_map(|(a, b)| Some((locate(&raw_pages, a)?, locate(&candidate_pages, b)?)))
                .collect();
            let options = AssignmentOptions {
                strategy: if cfg.use_hungarian_matching {
                    AssignmentStrategy::Hungarian
                } else {
                    AssignmentStrategy::Greedy
                },
                threshold: cfg.similar_threshold,
                locked_assignments,
                ..AssignmentOptions::default()
            };
            let decisions =
                assign_matches(&raw_pages, &candidate_pages, &similarity_matrix, &options);
            let mut items = decisions_to_match_items(&raw_pages, &candidate_pages, decisions);
            populate_missing_similarities(&mut items, &candidate_pages, &similarity_matrix);
            let saved_rows: HashSet<usize> = items
                .iter()
                .enumerate()
                .filter_map(|(idx, item)| {
                    resolve_existing_project_path(&cfg.match_to_dir, &item.raw_page)
                        .is_file()
                        .then_some(idx)
                })
                .collect();

            let _ = tx.send(WorkerEvent::MatchFinished {
                raw_pages,
                candidate_pages,
                items,
                saved_rows,
                similarity_matrix,
                cache_hits,
                cache_total,
                elapsed_ms: start.elapsed().as_millis(),
            });
        });
    }


    pub fn excluded(&self, item: &MatchItem) -> bool {
        self.excluded.contains(&page_id_from_ref(&item.raw_page))
    }

    pub fn restore_pair(&mut self, idx: usize) {
        if self.run_state.is_running {
            return;
        }
        if let Some(item) = self.match_items.get(idx) {
            self.excluded.remove(&page_id_from_ref(&item.raw_page));
            self.reset_batch_history();
            self.status_message = format!("第 {} 页已恢复原配对状态", idx + 1);
            self.persist_match_state();
        }
    }

    pub fn alignment_review(&self,idx:usize)->bool{
        let has_review_warning = self.page_reports.get(&idx).is_some_and(|reports| {
            reports
                .iter()
                .any(|r| r.warning_codes.iter().any(|w| warning_requires_review(w)))
        });
        let has_bad_grade = self
            .page_alignment_metrics(idx)
            .is_some_and(|m| m.quality_grade != AlignmentQualityGrade::Good);
        has_review_warning || has_bad_grade
    }

    pub fn page_alignment_metrics(&self, idx: usize) -> Option<&AlignmentMetrics> {
        self.page_reports.get(&idx).and_then(|reports| {
            reports
                .iter()
                .rev()
                .find_map(|r| r.alignment_metrics.as_ref())
        })
    }

    pub fn page_review_reasons(&self, idx: usize) -> Vec<String> {
        let mut reasons: Vec<String> = Vec::new();
        let mut push_unique = |label: String| {
            if !reasons.iter().any(|existing| existing == &label) {
                reasons.push(label);
            }
        };
        if let Some(reports) = self.page_reports.get(&idx) {
            for r in reports {
                for w in &r.warning_codes {
                    if w == WARN_MASK_EMPTY || w.starts_with("自动蒙版为空") {
                        push_unique("空蒙版".to_string());
                    } else if w == WARN_ALIGN_FALLBACK {
                        push_unique("对齐回退".to_string());
                    } else if w == WARN_MASK_EXCESSIVE_DIFF {
                        push_unique("蒙版差异过大".to_string());
                    } else if w == WARN_ALIGN_NEEDS_REVIEW || w.starts_with("对齐需复核") {
                        push_unique("对齐需复核".to_string());
                    } else if w.starts_with("overlay.") {
                        push_unique(match w.as_str(){
                            "overlay.source_left"=>"可能仍有原文字迹",
                            "overlay.translation_missing"=>"可能漏贴译文",
                            "overlay.no_layout"=>"版面检测为空",
                            _=>"局部对齐不可靠，请核对覆盖区域",
                        }.to_string());
                    } else if warning_requires_review(w) {
                        push_unique(w.clone());
                    }
                }
            }
        }
        if let Some(m) = self.page_alignment_metrics(idx) {
            if m.quality_grade != AlignmentQualityGrade::Good {
                push_unique("对齐需复核".to_string());
            }
        }
        if self
            .match_items
            .get(idx)
            .is_some_and(|item| item.status() == MatchStatus::NeedsReview)
        {
            push_unique("匹配需复核".to_string());
        }
        if self
            .page_outcomes
            .get(&idx)
            .is_some_and(|o| o.status == PageOutcomeStatus::NeedsReview)
            && reasons.is_empty()
        {
            reasons.push("需复核".to_string());
        }
        reasons
    }

    pub fn page_needs_review(&self, idx: usize) -> bool {
        let outcome_review = self
            .page_outcomes
            .get(&idx)
            .is_some_and(|o| o.status == PageOutcomeStatus::NeedsReview);
        let match_review = self
            .match_items
            .get(idx)
            .is_some_and(|item| item.status() == MatchStatus::NeedsReview);
        outcome_review || self.alignment_review(idx) || match_review
    }

    pub fn included(&self, item: &MatchItem) -> bool {
        item.match_page.is_some() && !self.excluded(item)
    }

    pub fn exclude_pair(&mut self, idx: usize) {
        if self.run_state.is_running {
            return;
        }
        let Some(item) = self.match_items.get(idx) else {
            return;
        };
        self.excluded.insert(page_id_from_ref(&item.raw_page));
        self.reset_batch_history();
        self.invalidate_editor_preview_row(idx);
        self.status_message = format!("第 {} 页已排除", idx + 1);
        self.persist_match_state();
    }

    pub fn toggle_lock_row(&mut self, row_idx: usize) {
        let Some(item) = self.match_items.get(row_idx) else {
            return;
        };
        if item.match_page.is_none() && !item.is_locked() {
            return;
        }
        let target_locked = !item.is_locked();
        self.set_rows_locked(&[row_idx], target_locked);
    }

    pub fn set_rows_locked(&mut self, rows: &[usize], locked: bool) {
        if self.run_state.is_running || rows.is_empty() {
            return;
        }
        let mut updated = 0usize;
        for &row_idx in rows {
            let Some(item) = self.match_items.get_mut(row_idx) else {
                continue;
            };
            if locked {
                if item.match_page.is_none() {
                    continue;
                }
                let raw_id = page_id_from_ref(&item.raw_page);
                let cand_id = item.match_page.as_ref().map(page_id_from_ref);
                if let Some(ref mut d) = item.decision {
                    d.locked = true;
                } else {
                    let mut d = MatchDecision::auto(
                        raw_id,
                        cand_id,
                        item.similarity,
                        Vec::new(),
                        MatchStatus::Confirmed,
                        Some("已锁定".to_string()),
                    );
                    d.source = item.source;
                    d.locked = true;
                    item.decision = Some(d);
                }
                updated += 1;
            } else {
                if let Some(ref mut d) = item.decision {
                    d.locked = false;
                }
                if item.source == MatchSource::Manual {
                    item.source = MatchSource::Auto;
                }
                updated += 1;
            }
        }
        if updated > 0 {
            self.match_stats = MatchStats::from_items(&self.match_items);
            self.status_message = if locked {
                format!("已锁定 {updated} 项配对")
            } else {
                format!("已解锁 {updated} 项配对")
            };
            self.persist_match_state();
        }
    }

    pub fn handle_row_click(
        &mut self,
        row_idx: usize,
        ctrl: bool,
        shift: bool,
        visible_order: &[usize],
    ) {
        if row_idx >= self.match_items.len() {
            return;
        }
        if shift {
            if let Some(anchor) = self.selection_anchor {
                if !ctrl {
                    self.selected_rows.clear();
                }
                if let (Some(pos_a), Some(pos_b)) = (
                    visible_order.iter().position(|&i| i == anchor),
                    visible_order.iter().position(|&i| i == row_idx),
                ) {
                    let (start, end) = if pos_a <= pos_b {
                        (pos_a, pos_b)
                    } else {
                        (pos_b, pos_a)
                    };
                    for &idx in &visible_order[start..=end] {
                        self.selected_rows.insert(idx);
                    }
                } else {
                    self.selected_rows.insert(row_idx);
                }
                if self.selected_row != Some(row_idx) {
                    self.selected_candidate = None;
                }
                self.selected_row = Some(row_idx);
                return;
            }
        }
        if ctrl {
            if !self.selected_rows.remove(&row_idx) {
                self.selected_rows.insert(row_idx);
            }
        } else {
            self.selected_rows.clear();
            self.selected_rows.insert(row_idx);
        }
        self.selection_anchor = Some(row_idx);
        if self.selected_row != Some(row_idx) {
            self.selected_candidate = None;
        }
        self.selected_row = Some(row_idx);
    }

    pub fn toggle_row_checkbox(&mut self, row_idx: usize) {
        if row_idx >= self.match_items.len() {
            return;
        }
        if !self.selected_rows.remove(&row_idx) {
            self.selected_rows.insert(row_idx);
        }
        self.selection_anchor = Some(row_idx);
        if self.selected_row != Some(row_idx) {
            self.selected_candidate = None;
        }
        self.selected_row = Some(row_idx);
    }

    pub fn clear_row_selection(&mut self) {
        self.selected_rows.clear();
        self.selection_anchor = None;
    }

    pub fn lock_selected_rows(&mut self, locked: bool) {
        let rows: Vec<usize> = self.selected_rows.iter().copied().collect();
        self.set_rows_locked(&rows, locked);
    }

    pub fn exclude_selected_rows(&mut self, excluded: bool) {
        if self.run_state.is_running || self.selected_rows.is_empty() {
            return;
        }
        let rows: Vec<usize> = self.selected_rows.iter().copied().collect();
        let mut count = 0usize;
        for row_idx in rows {
            let Some(item) = self.match_items.get(row_idx) else {
                continue;
            };
            let pid = page_id_from_ref(&item.raw_page);
            if excluded {
                self.excluded.insert(pid);
            } else {
                self.excluded.remove(&pid);
            }
            count += 1;
        }
        if count > 0 {
            self.reset_batch_history();
            self.status_message = if excluded {
                format!("已排除 {count} 项配对")
            } else {
                format!("已恢复 {count} 项配对")
            };
            self.persist_match_state();
        }
    }

    pub fn clear_selected_matches(&mut self) {
        if self.run_state.is_running || self.selected_rows.is_empty() {
            return;
        }
        let mut rows: Vec<usize> = self.selected_rows.iter().copied().collect();
        rows.sort_unstable();
        let mut cleared_rows = Vec::new();
        for row_idx in rows {
            if let Some(item) = self.match_items.get_mut(row_idx) {
                if item.match_page.is_some() {
                    item.match_page = None;
                    item.similarity = None;
                    item.source = MatchSource::Auto;
                    item.decision = None;
                    self.scoring_rows.remove(&row_idx);
                    cleared_rows.push(row_idx);
                }
            }
        }
        if !cleared_rows.is_empty() {
            let count = cleared_rows.len();
            self.reset_batch_history();
            for row_idx in cleared_rows {
                self.invalidate_editor_preview_row(row_idx);
            }
            self.match_stats = MatchStats::from_items(&self.match_items);
            self.status_message = format!("已批量解除 {count} 页配对");
            self.persist_match_state();
        }
    }

    pub fn cancel_background_pair_scoring(&mut self) {
        self.score_cancel.store(true, Ordering::Relaxed);
        self.score_seq = self.score_seq.wrapping_add(1);
        self.scoring_rows.clear();
    }

    pub fn start_background_pair_scoring(&mut self) {
        self.score_cancel.store(true, Ordering::Relaxed);
        self.score_seq = self.score_seq.wrapping_add(1);
        let seq = self.score_seq;
        let cancel = Arc::new(AtomicBool::new(false));
        self.score_cancel = cancel.clone();

        let pairs: Vec<(usize, PageRef, PageRef)> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                if item.similarity.is_none() {
                    item.match_page
                        .as_ref()
                        .map(|mp| (idx, item.raw_page.clone(), mp.clone()))
                } else {
                    None
                }
            })
            .collect();

        if pairs.is_empty() {
            self.scoring_rows.clear();
            return;
        }
        self.scoring_rows = pairs.iter().map(|(idx, _, _)| *idx).collect();

        let tx = self.runtime.event_tx.clone();
        let session_manager = Arc::clone(&self.runtime.session_manager);
        let capabilities = self.runtime.capabilities.clone();
        let matcher_model = self.config.matcher_model;
        let use_gpu = self.config.use_gpu_directml;

        if std::thread::Builder::new()
            .name("pair-score-worker".into())
            .spawn(move || {
                let finish = || {
                    let _ = tx.send(WorkerEvent::PairScoresFinished { seq });
                };
                if cancel.load(Ordering::Relaxed) {
                    finish();
                    return;
                }
                let matcher_id = match matcher_model {
                    MatcherModel::ResNet50 => ids::MATCHER_RESNET50,
                    MatcherModel::Dinov2 => ids::MATCHER_DINOV2,
                };
                let managed = match capabilities.load_matcher_session(
                    &session_manager,
                    matcher_id,
                    None,
                    use_gpu,
                ) {
                    Ok(m) => m,
                    Err(_) => {
                        finish();
                        return;
                    }
                };

                let mut unique_pages: Vec<PageRef> = Vec::new();
                let mut page_to_idx: std::collections::HashMap<(PathBuf, CropRegion), usize> =
                    std::collections::HashMap::new();
                for (_, raw_p, match_p) in &pairs {
                    for p in [raw_p, match_p] {
                        let key = (p.path.clone(), p.region);
                        page_to_idx.entry(key).or_insert_with(|| {
                            let idx = unique_pages.len();
                            unique_pages.push(p.clone());
                            idx
                        });
                    }
                }

                if cancel.load(Ordering::Relaxed) {
                    finish();
                    return;
                }

                let ctx = RunContext::with_cancel(cancel.clone());
                let mut extractor =
                    ResNet50FeatureExtractor::new(managed).with_stage_label("pair_score");
                let embeddings = match extractor.extract(&unique_pages, &ctx) {
                    Ok(v) => v,
                    Err(_) => {
                        finish();
                        return;
                    }
                };

                let mut chunk = Vec::with_capacity(16);
                for (row_idx, raw_p, match_p) in pairs {
                    if cancel.load(Ordering::Relaxed) {
                        finish();
                        return;
                    }
                    let Some(&ri) = page_to_idx.get(&(raw_p.path.clone(), raw_p.region)) else {
                        continue;
                    };
                    let Some(&ci) = page_to_idx.get(&(match_p.path.clone(), match_p.region)) else {
                        continue;
                    };
                    let (Some(er), Some(ec)) = (embeddings.get(ri), embeddings.get(ci)) else {
                        continue;
                    };
                    let sim = cosine_similarity(&er.vector, &ec.vector);
                    if let Some(score) = sim {
                        chunk.push((
                            row_idx,
                            raw_p.path,
                            raw_p.region,
                            match_p.path,
                            match_p.region,
                            score,
                        ));
                        if chunk.len() >= 16 {
                            let _ = tx.send(WorkerEvent::PairScoresUpdated {
                                seq,
                                scores: std::mem::take(&mut chunk),
                            });
                        }
                    }
                }
                if !chunk.is_empty() && !cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(WorkerEvent::PairScoresUpdated { seq, scores: chunk });
                }
                finish();
            })
            .is_err()
        {
            self.scoring_rows.clear();
        }
    }

    pub fn persist_match_state(&self) {
        if self.match_items.is_empty() || !self.config.match_to_dir.is_dir() {
            return;
        }
        let items = self
            .match_items
            .iter()
            .map(|item| PersistedMatchEntry {
                raw_relative_path: item.raw_page.relative_path.clone(),
                raw_region: item.raw_page.region,
                matched_relative_path: item
                    .match_page
                    .as_ref()
                    .map(|m| m.relative_path.clone()),
                matched_region: item.match_page.as_ref().map(|m| m.region),
                similarity: item.similarity,
                source: item.source,
                locked: item.is_locked(),
            })
            .collect();
        let excluded = self
            .excluded
            .iter()
            .map(|pid| PersistedExcludedKey {
                relative_path: pid.relative_path.clone(),
                region: pid.region,
            })
            .collect();
        let state = PersistedMatchState {
            version: 1,
            candidate_dir: self.config.match_from_dir.clone(),
            items,
            excluded,
        };
        let _ = save_match_state(&self.config.match_to_dir, &state);
    }
}

fn populate_missing_similarities(
    items: &mut [MatchItem],
    candidate_pages: &[PageRef],
    sim_matrix: &[Vec<Option<f32>>],
) {
    for (raw_idx, item) in items.iter_mut().enumerate() {
        if item.similarity.is_some() {
            continue;
        }
        let Some(ref cand) = item.match_page else {
            continue;
        };
        let cand_id = page_id_from_ref(cand);
        let Some(cand_idx) = candidate_pages
            .iter()
            .position(|c| page_id_from_ref(c) == cand_id)
        else {
            continue;
        };
        if let Some(score) = sim_matrix
            .get(raw_idx)
            .and_then(|row| row.get(cand_idx))
            .copied()
            .flatten()
            .filter(|s| s.is_finite())
        {
            item.similarity = Some(score);
        }
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        if !xf.is_finite() || !yf.is_finite() {
            return None;
        }
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return None;
    }
    let val = (dot / denom).clamp(-1.0, 1.0) as f32;
    val.is_finite().then_some(val)
}
