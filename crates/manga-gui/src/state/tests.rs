    use super::*;
    use manga_core::ports::Embedding;
    use manga_core::split::CropRegion;

    #[test]
    #[ignore = "requires RAW_PAGE and TOP_PAGE local fixture paths"]
    fn live_patch_psd() {
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!("patch-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&tmp).unwrap();
        let raw = tmp.join("raw");
        let cand = tmp.join("cand");
        fs::create_dir(&raw).unwrap();
        fs::create_dir(&cand).unwrap();
        fs::copy(std::env::var_os("RAW_PAGE").unwrap(), raw.join("001.jpg")).unwrap();
        fs::copy(std::env::var_os("TOP_PAGE").unwrap(), cand.join("001.png")).unwrap();
        st.config.match_to_dir = raw.clone();
        st.config.match_from_dir = cand;
        st.config.use_gpu_directml = false;
        // This live test needs the production model registry. Other unit tests
        // intentionally start with a missing optional model directory.
        st.runtime.capabilities = probe_capabilities_with_manager(
            &st.runtime.session_manager, None, st.config.use_gpu_directml, false,
        );
        st.config.output_mode = OutputMode::DirectImage;
        let layout=std::env::var_os("CHECK_LAYOUT").is_some();
        if layout {
            st.config.koharu_layout = true;
            st.config.segment_model = SegmentModel::HybridTextBubble;
            st.config.roma_refine = std::env::var_os("CHECK_ROMA").is_some();
        }
        st.run_by_order_match();
        st.config.output_mode = OutputMode::NativePsd;
        st.run_batch_job(st.blank_patch());
        for _ in 0..24000 {
            st.poll_events();
            if !st.run_state.is_running { break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let file = raw.join("remake_psd/001.psd");
        let bytes = fs::read(&file);
        fs::remove_dir_all(&tmp).unwrap();
        assert!(bytes.is_ok(), "{:?} {:?}", st.error_message, st.page_outcomes);
        let psd = manga_core::psd_writer::inspect_psd_bytes(&bytes.unwrap()).unwrap();
        assert_eq!(psd.layer_count, 5);
        let names: Vec<&str> = psd
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"]
        );
        assert!(psd.layers[0].visible && psd.layers[0].opacity == 255);
        assert!(psd.layers[1].visible && psd.layers[1].opacity == 0);
        assert!(psd.layers[2].visible && psd.layers[2].opacity == 255);
        assert!(!psd.layers[3].visible);
        assert!(!psd.layers[4].visible);
        let top = &psd.layers[2];
        assert!(top.channel_ids.contains(&-2));
        let mask = top.mask_image.as_ref().unwrap();
        let painted = mask.iter().filter(|&&v| v == 255).count();
        let clear = mask.iter().filter(|&&v| v == 0).count();
        eprintln!("PSD {}x{} painted={} clear={}",psd.width,psd.height,painted,clear);
        assert!(painted > 0 && clear > 0);
        for (x,y,m) in mask.enumerate_pixels() {
            let expected = match m[0] {
                0 => psd.layers[0].rgb_image[(x,y)],
                255 => top.rgb_image[(x,y)],
                _ => continue,
            };
            assert_eq!(psd.preview_image[(x,y)], expected);
        }
    }

    #[test]
    fn legacy_patch_mask_tab_alias_deserializes_to_remake() {
        let mut st = make_test_state();
        st.apply_loaded_settings_json(r#"{"active_tab":"PatchMask"}"#);
        assert_eq!(st.active_tab, ActiveTab::Remake);
    }

    #[test]
    fn gui_review_export_conflict_and_folder_change() {
        let mut st = make_test_state();
        assert!(matches!(st.config.align_mode, AlignMode::DirectResize));
        let tmp = std::env::temp_dir().join(format!(
            "remake-review-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let raw = tmp.join("raw");
        let cand = tmp.join("cand");
        for d in [&raw, &cand] {
            fs::create_dir_all(d).unwrap();
            RgbImage::new(32, 64).save(d.join("001.png")).unwrap();
        }
        st.config.match_to_dir = raw.clone();
        st.config.match_from_dir = cand;
        st.config.use_gpu_directml = false;
        st.config.output_mode = OutputMode::LayeredFolder;
        st.run_by_order_match();
        assert_eq!(st.match_items[0].status(), MatchStatus::NeedsReview);
        assert!(st.included(&st.match_items[0]));
        let out = raw.join("remake_layers/001");
        let run = |st: &mut AppState| {
            st.run_batch_job(true);
            assert!(st.run_state.is_running, "{:?}", st.error_message);
            for _ in 0..1000 {
                st.poll_events();
                if !st.run_state.is_running {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("batch timeout");
        };
        run(&mut st);
        for file in [
            "top.png",
            "base.png",
            "preview.png",
            "manifest.json",
            "mask.png",
        ] {
            assert!(
                out.join(file).exists(),
                "missing {file}: {:?}",
                st.page_outcomes
            );
        }
        let original_reports=st.page_reports[&0].clone();
        assert!(!original_reports.is_empty());
        run(&mut st);
        assert_eq!(st.page_reports[&0],original_reports);
        assert_eq!(st.last_results[0].elapsed_ms, 0);
        assert!(st.last_results[0]
            .warning
            .as_ref()
            .unwrap()
            .contains("复用"));
        fs::write(out.join("top.png"), b"edited").unwrap();
        run(&mut st);
        assert_eq!(fs::read(out.join("top.png")).unwrap(), b"edited");
        assert_eq!(st.failed_page_count(), 1);
        st.change_folder(tmp.join("other"), true);
        assert!(st.match_items.is_empty() && st.last_job_plan.is_none());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn folder_picker_runs_off_ui_and_releases_guard_on_cancel() {
        let mut state = make_test_state();
        let main = std::thread::current().id();
        let original = state.config.match_to_dir.clone();
        let (tx, rx) = flume::bounded(1);
        state.request_folder(true, move || {
            tx.send(std::thread::current().id()).unwrap();
            None
        });
        state.request_folder(false, || Some("duplicate".into()));
        assert_ne!(
            main,
            rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap()
        );
        let wait = |s: &mut AppState| {
            for _ in 0..300 {
                s.poll_channels();
                if !s.folder_pending {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("picker timeout");
        };
        wait(&mut state);
        assert_eq!(state.config.match_to_dir, original);
        assert_ne!(state.config.match_from_dir, PathBuf::from("duplicate"));
        for raw in [true, false] {
            state.request_folder(raw, move || {
                Some(if raw {
                    "底图".into()
                } else {
                    "汉化".into()
                })
            });
            wait(&mut state);
        }
        assert_eq!(state.config.match_to_dir, PathBuf::from("底图"));
        assert_eq!(state.config.match_from_dir, PathBuf::from("汉化"));
    }

    #[test]
    fn sorted_pairs_load_both_sides_and_respect_exclusions() {
        use crate::views::match_list::visible_pairs;
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!(
            "pair-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        st.config.match_to_dir = tmp.join("底图");
        st.config.match_from_dir = tmp.join("汉化");
        st.config.use_gpu_directml = false;
        st.config.output_mode = OutputMode::LayeredFolder;
        for (dir, v) in [
            (&st.config.match_to_dir, 30),
            (&st.config.match_from_dir, 200),
        ] {
            fs::create_dir_all(dir).unwrap();
            for n in 1..=3 {
                RgbImage::from_pixel(36, 52, image::Rgb([v, n, 0]))
                    .save(dir.join(format!("{n}.png")))
                    .unwrap();
            }
        }
        st.run_by_order_match();
        st.match_items[0].similarity = Some(0.91);
        st.match_items[1].similarity = Some(0.76);
        st.sort_scores = Some(false);
        assert_eq!(visible_pairs(&st), vec![1, 0, 2]);
        let row = visible_pairs(&st)[0];
        assert!(st.included(&st.match_items[row]));
        st.exclude_pair(0);
        st.exclude_pair(2);
        st.match_filter = MatchFilter::Excluded;
        assert_eq!(visible_pairs(&st), vec![0, 2]);
        st.restore_pair(2);
        st.match_filter = MatchFilter::Review;
        assert_eq!(visible_pairs(&st), vec![1, 2]);
        st.match_filter = MatchFilter::All;
        assert!(st.included(&st.match_items[2]));
        st.clear_match_row(2);
        st.sort_scores = Some(true);
        assert_eq!(visible_pairs(&st), vec![0, 1, 2]);
        assert_eq!(st.match_items.iter().filter(|i| st.included(i)).count(), 1);
        let cache = crate::thumbs::ThumbCache::default();
        let item = &st.match_items[row];
        for page in [&item.raw_page, item.match_page.as_ref().unwrap()] {
            cache.request(page);
        }
        for _ in 0..500 {
            if cache.entry_count() == 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(cache.take_dirty());
        let a = cache.request(&item.raw_page).unwrap();
        let b = cache.request(item.match_page.as_ref().unwrap()).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        let wait = |st: &mut AppState| {
            for _ in 0..1000 {
                st.poll_events();
                if !st.run_state.is_running {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("timeout")
        };
        st.run_batch_job(true);
        wait(&mut st);
        assert_eq!(st.last_results.len(), 1);
        assert_eq!(st.last_results[0].display_name, "2");
        st.config.rename_copy = true;
        st.run_rename_job();
        wait(&mut st);
        assert_eq!(st.last_rename_report.as_ref().unwrap().copied_count, 1);
        let first = tmp.join("底图_renamed");
        assert_eq!(st.last_rename_report.as_ref().unwrap().output_dir, first);
        fs::write(first.join("2.png"), b"manual edit").unwrap();
        for version in [2, 3] {
            st.run_rename_job();
            wait(&mut st);
            assert!(st.error_message.is_none(), "{:?}", st.error_message);
            let report = st.last_rename_report.as_ref().unwrap();
            assert_eq!(report.output_dir, tmp.join(format!("底图_renamed_{version}")));
            assert_eq!(report.copied_count, 1);
            assert_eq!(fs::read(report.output_dir.join("2.png")).unwrap(),
                       fs::read(st.config.match_from_dir.join("2.png")).unwrap());
            assert_eq!(fs::read(first.join("2.png")).unwrap(), b"manual edit");
        }
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn legacy_alignment_loads_usable_resize_and_preserves_filters() {
        let mut st = make_test_state();
        let cfg = RemakeConfig {
            align_mode: AlignMode::Homography,
            similar_threshold: 0.81,
            ..Default::default()
        };
        let json = serde_json::json!({"config":cfg});
        st.apply_loaded_settings_json(&json.to_string());
        if model_present("xfeat_backbone.onnx.data") {
            assert!(matches!(st.config.align_mode, AlignMode::Homography));
            assert!(st.error_message.is_none());
            assert_eq!(st.config.similar_threshold, 0.81);
            return;
        }
        assert!(matches!(st.config.align_mode, AlignMode::DirectResize));
        assert!(st
            .config_warning
            .as_deref()
            .unwrap_or("")
            .contains("Resize"));
        assert!(st.error_message.is_none());
        assert!(st.capability_unavailable_warnings().is_empty());
        assert_eq!(st.config.similar_threshold, 0.81);
    }

    #[test]
    fn legacy_alignment_real_preview() {
        if manga_core::adapters::resolve_model_path("ctd.onnx", None).is_none()
            || manga_core::adapters::resolve_model_path("koharu.safetensors", None).is_none()
        {
            return;
        }
        let mut st = AppState::load_or_default();
        let mut cfg = RemakeConfig::default();
        let dir = std::env::temp_dir().join(format!(
            "preview-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        cfg.match_to_dir = dir.join("raw");
        cfg.match_from_dir = dir.join("top");
        cfg.align_mode = AlignMode::Homography;
        cfg.use_gpu_directml = false;
        cfg.roma_refine = false;
        for (path, width) in [(&cfg.match_to_dir, 96), (&cfg.match_from_dir, 80)] {
            fs::create_dir_all(path).unwrap();
            RgbImage::from_pixel(width, 144, image::Rgb([width as u8, 128, 200]))
                .save(path.join("01.png"))
                .unwrap();
        }
        st.apply_loaded_settings_json(&serde_json::json!({"config":cfg}).to_string());
        st.run_by_order_match();
        st.run_preview_job(0, false);
        let wait_start = std::time::Instant::now();
        while wait_start.elapsed() < std::time::Duration::from_secs(120) {
            st.poll_events();
            if !st.run_state.is_running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        fs::remove_dir_all(dir).unwrap();
        assert!(
            st.preview_open,
            "preview did not open in {:?}; is_running={}, status={}, error={:?}",
            wait_start.elapsed(),
            st.run_state.is_running,
            st.status_message,
            st.error_message
        );
        let preview = st.preview.unwrap();
        assert_eq!((preview.width, preview.height), (96, 144));
        assert!(
            preview.raw_image.is_some()
                && (preview.out_image.is_some()
                    || preview
                        .editor
                        .as_ref()
                        .and_then(|e| e.out_image.as_ref())
                        .is_some())
                && preview.editor.is_some()
        );
    }

    #[test]
    fn test_page_needs_review_and_metrics_with_standard_warning_codes() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: format!("{name}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let make_align_report =
            |raw_page: &PageRef, warning_codes: Vec<String>, metrics: AlignmentMetrics| {
                StageReport {
                    page_id: page_id_from_ref(raw_page),
                    stage: manga_core::domain::PipelineStage::Align,
                    requested_algorithm: "homography".to_string(),
                    actual_algorithm: "homography".to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 12,
                    warning_codes,
                    fallback_reason: None,
                    align_metrics: None,
                    alignment_metrics: Some(metrics),
                    details: None,
                }
            };

        let mut state = make_test_state();
        let raw0 = make_page("raw", "01");
        let raw1 = make_page("raw", "02");
        let raw2 = make_page("raw", "03");
        let cand0 = make_page("cand", "01");
        let cand1 = make_page("cand", "02");
        let cand2 = make_page("cand", "03");
        let raw2_id = page_id_from_ref(&raw2);
        let cand2_id = page_id_from_ref(&cand2);

        state.match_items = vec![
            MatchItem {
                raw_page: raw0.clone(),
                match_page: Some(cand0),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: raw1.clone(),
                match_page: Some(cand1),
                similarity: Some(0.92),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: raw2,
                match_page: Some(cand2),
                similarity: Some(0.55),
                source: MatchSource::Auto,
                decision: Some(MatchDecision::auto(
                    raw2_id,
                    Some(cand2_id),
                    Some(0.55),
                    Vec::new(),
                    MatchStatus::NeedsReview,
                    Some("low similarity".to_string()),
                )),
            },
        ];

        // Page 0: standardized warning codes + Poor alignment metrics
        let rep0 = make_align_report(
            &raw0,
            vec![
                WARN_ALIGN_NEEDS_REVIEW.to_string(),
                WARN_ALIGN_FALLBACK.to_string(),
                WARN_MASK_EMPTY.to_string(),
            ],
            AlignmentMetrics {
                mode_used: "homography".to_string(),
                mae_before: Some(40.0),
                mae_after: 38.5,
                inliers: Some(12),
                total_matches: Some(40),
                inlier_ratio: Some(0.3),
                median_reproj_error_px: Some(5.2),
                p95_reproj_error_px: Some(14.0),
                max_displacement_px: Some(28.0),
                quality_grade: AlignmentQualityGrade::Poor,
                reasons: vec!["high mae".to_string()],
            },
        );
        state.page_reports.insert(0, vec![rep0]);

        // Page 1: Good alignment metrics, no review warnings
        let rep1 = make_align_report(
            &raw1,
            Vec::new(),
            AlignmentMetrics {
                mode_used: "homography".to_string(),
                mae_before: Some(20.0),
                mae_after: 9.2,
                inliers: Some(80),
                total_matches: Some(90),
                inlier_ratio: Some(0.89),
                median_reproj_error_px: Some(1.1),
                p95_reproj_error_px: Some(2.4),
                max_displacement_px: Some(6.0),
                quality_grade: AlignmentQualityGrade::Good,
                reasons: Vec::new(),
            },
        );
        state.page_reports.insert(1, vec![rep1]);

        assert!(state.alignment_review(0));
        assert!(state.page_needs_review(0));
        assert_eq!(state.page_alignment_metrics(0).map(|m| m.mae_after), Some(38.5));
        let reasons0 = state.page_review_reasons(0);
        assert!(reasons0.contains(&"对齐需复核".to_string()));
        assert!(reasons0.contains(&"对齐回退".to_string()));
        assert!(reasons0.contains(&"空蒙版".to_string()));

        assert!(!state.alignment_review(1));
        assert!(!state.page_needs_review(1));
        assert_eq!(state.page_alignment_metrics(1).map(|m| m.mae_after), Some(9.2));
        assert!(state.page_review_reasons(1).is_empty());

        // Page 2: match NeedsReview
        assert!(!state.alignment_review(2));
        assert!(state.page_needs_review(2));
        assert!(state.page_review_reasons(2).contains(&"匹配需复核".to_string()));
    }

    #[test]
    fn test_sort_anomalies_prioritizes_review_and_high_mae_pages() {
        let make_page = |root: &str, i: usize| PageRef {
            path: PathBuf::from(format!("{root}/{i:02}.png")),
            region: CropRegion::Full,
            display_name: format!("{i:02}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{i:02}.png")),
            content_fingerprint: None,
        };
        let mut state = make_test_state();
        for i in 0..5 {
            state.match_items.push(MatchItem {
                raw_page: make_page("raw", i),
                match_page: Some(make_page("cand", i)),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            });
        }
        let mk_rep = |idx: usize, mae: f32, grade: AlignmentQualityGrade, warn: Option<&str>| {
            vec![StageReport {
                page_id: page_id_from_ref(&state.match_items[idx].raw_page),
                stage: manga_core::domain::PipelineStage::Align,
                requested_algorithm: "homography".to_string(),
                actual_algorithm: "homography".to_string(),
                device: "cpu".to_string(),
                elapsed_ms: 5,
                warning_codes: warn.into_iter().map(str::to_string).collect(),
                fallback_reason: None,
                align_metrics: None,
                alignment_metrics: Some(AlignmentMetrics {
                    mode_used: "homography".to_string(),
                    mae_before: None,
                    mae_after: mae,
                    inliers: None,
                    total_matches: None,
                    inlier_ratio: None,
                    median_reproj_error_px: None,
                    p95_reproj_error_px: None,
                    max_displacement_px: None,
                    quality_grade: grade,
                    reasons: Vec::new(),
                }),
                details: None,
            }]
        };

        // Page 0: Good, MAE 8.0
        state.page_reports.insert(0, mk_rep(0, 8.0, AlignmentQualityGrade::Good, None));
        // Page 1: Review (Warning), MAE 25.0
        state.page_reports.insert(1, mk_rep(1, 25.0, AlignmentQualityGrade::Warning, Some(WARN_ALIGN_NEEDS_REVIEW)));
        // Page 2: Review (Poor), MAE 42.5
        state.page_reports.insert(2, mk_rep(2, 42.5, AlignmentQualityGrade::Poor, Some(WARN_ALIGN_NEEDS_REVIEW)));
        // Page 3: Good, MAE 15.0
        state.page_reports.insert(3, mk_rep(3, 15.0, AlignmentQualityGrade::Good, None));
        // Page 4: Good, no metrics

        state.sort_anomalies = true;
        state.match_filter = MatchFilter::All;
        assert_eq!(crate::views::match_list::visible_pairs(&state), vec![2, 1, 3, 0, 4]);

        state.match_filter = MatchFilter::Review;
        assert_eq!(crate::views::match_list::visible_pairs(&state), vec![2, 1]);
    }

    #[test]
    fn test_new_p0_p1_settings_roundtrip_persistence() {
        let cfg = RemakeConfig {
            segment_model: SegmentModel::HybridTextBubble,
            koharu_layout: true,
            roma_refine: true,
            align_review_mae_threshold: 34.0,
            ..Default::default()
        };

        let v2 = ConfigV2::from_legacy(&cfg);
        let json = serde_json::to_string_pretty(&v2).expect("serialize ConfigV2");
        let parsed: ConfigV2 = serde_json::from_str(&json).expect("deserialize ConfigV2");
        let roundtrip = parsed.to_legacy();

        assert_eq!(roundtrip.segment_model, SegmentModel::HybridTextBubble);
        assert!(roundtrip.koharu_layout);
        assert!(roundtrip.roma_refine);
        assert!((roundtrip.align_review_mae_threshold - 34.0).abs() < 1e-4);
    }

    fn make_test_state() -> AppState {
        let (event_tx, event_rx) = flume::unbounded();
        AppState {
            config: RemakeConfig::default(),
            active_tab: ActiveTab::Remake,
            theme: ThemeMode::Dark,
            raw_pages: Vec::new(),
            candidate_pages: Vec::new(),
            match_items: Vec::new(),
            cached_similarity_matrix: None,
            allow_duplicate_manual: false,
            match_stats: MatchStats::default(),
            match_filter: MatchFilter::All,
            sort_scores: None,
            sort_anomalies: false,
            sort_locked: false,
            sort_desc: false,
            sort_menu_open: false,
            editor_sort_anomalies: false,
            editor_sort_desc: false,
            editor_sort_menu_open: false,
            large_pairs: false,
            excluded: Default::default(),
            selected_row: None,
            selected_rows: HashSet::new(),
            selection_anchor: None,
            selected_candidate: None,
            scoring_rows: HashSet::new(),
            score_seq: 0,
            score_cancel: Arc::new(AtomicBool::new(false)),
            drawer_open: false,
            folder_pending: false,
            run_state: RunState::default(),
            active_job_id: 0,
            preview_seq: 0,
            latest_preview_seq: Arc::new(AtomicU64::new(0)),
            editor_remake_active_row: None,
            editor_remake_queue: std::collections::VecDeque::new(),
            editor_remake_gen: 0,
            batch_lifecycle: BatchLifecycleState::Idle,
            pause_flag: Arc::new(AtomicBool::new(false)),
            pause_notify: Arc::new((std::sync::Mutex::new(()), std::sync::Condvar::new())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            page_outcomes: BTreeMap::new(),
            page_reports: BTreeMap::new(),
            status_message: String::new(),
            env_health_status_active: false,
            error_message: None,
            error_source: ErrorSource::General,
            config_warning: None,
            last_job_plan: None,
            model_download_status: None,
            model_download_active: false,
            preview: None,
            preview_open: false,
            preview_loading: false,
            preview_owns_running: false,
            show_mask_overlay: false,
            show_issue_overlay: false,
            editor_stage_layer: crate::editor::EditorStageLayer::Output,
            editor_left_show_top: false,
            editor_view_mode: EditorViewMode::SideBySide,
            editor_brush_mode: BrushStrokeMode::RevealTop,
            editor_brush_radius: DEFAULT_BRUSH_RADIUS,
            editor_brush_hardness: 100,
            editor_top_opacity: 100,
            editor_zoom: 1.0,
            editor_pan: (0.0, 0.0),
            editor_panning: false,
            editor_pan_last: None,
            editor_hover_window_pos: None,
            brush_slider_dragging: false,
            hardness_slider_dragging: false,
            opacity_slider_dragging: false,
            editor_auto_save_on_switch: true,
            settings_section: SettingsSection::Models,
            open_settings_dropdown: None,
            hovered_setting_id: None,
            editor_saved_rows: HashSet::new(),
            editor_last_saved_path: None,
            editor_issue_pixels: BTreeMap::new(),
            editor_anomaly_scanning: false,
            editor_anomaly_scan_seq: 0,
            editor_queue_loading: false,
            editor_queue_load_seq: 0,
            editor_save_in_flight: 0,
            editor_save_seq: 0,
            match_epoch: 0,
            editor_prefetch_gen: 0,
            editor_prefetch_cache: std::collections::VecDeque::new(),
            last_results: Vec::new(),
            last_rename_report: None,
            rename_output_dir: None,
            runtime: RuntimeHandles {
                session_manager: Arc::new(SessionManager::new()),
                capabilities: manga_core::bootstrap::probe_capabilities(
                    Some(Path::new("nonexistent_models_dir_test")),
                    false,
                    false,
                ),
                editor_worker_tx: None,
                editor_worker_cfg_key: None,
                editor_remake_tx: None,
                editor_remake_cfg_key: None,
                editor_save_tx: None,
                editor_pending_saves: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
                pending_drop_images: Vec::new(),
                event_tx,
                event_rx,
            },
        }
    }

    #[test]
    fn test_old_config_with_unavailable_options_is_not_rewritten_and_warns() {
        let cfg = RemakeConfig {
            matcher_model: MatcherModel::Dinov2,
            segment_model: SegmentModel::HybridTextBubble,
            align_mode: AlignMode::Tps,
            ..Default::default()
        };

        let mut state = make_test_state();
        state.apply_loaded_settings(PersistedSettings {
            config: cfg.clone(),
            theme: ThemeMode::Dark,
            active_tab: ActiveTab::Remake,
            drawer_open: true,
            editor_auto_save_on_switch: true,
        });

        assert_eq!(state.config.matcher_model, MatcherModel::Dinov2);
        assert_eq!(state.config.segment_model, SegmentModel::HybridTextBubble);
        assert_eq!(state.config.align_mode, AlignMode::Tps);
        assert_eq!(state.error_message.is_some(), !unavailable_capability_warnings(&cfg).is_empty());
    }

    #[test]
    fn test_try_build_render_engine_requires_ctd_when_missing() {
        let cfg = RemakeConfig {
            align_mode: AlignMode::DirectResize,
            segment_model: SegmentModel::HybridTextBubble,
            ..Default::default()
        };
        let cfg_v2 = ConfigV2::from_legacy(&cfg);
        let state = make_test_state();
        let res = state
            .runtime
            .capabilities
            .build_render_engine(&state.runtime.session_manager, &cfg_v2, false, None);
        assert!(res.is_err());
    }

    #[test]
    fn test_manual_override_and_clear_have_no_fake_score() {
        let mut state = make_test_state();
        let raw = PageRef {
            path: PathBuf::from("raw.png"),
            region: CropRegion::Full,
            display_name: "raw".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("raw.png"),
            content_fingerprint: None,
        };
        let cand = PageRef {
            path: PathBuf::from("cand.png"),
            region: CropRegion::Full,
            display_name: "cand".to_string(),
            source_root_id: "cand".to_string(),
            relative_path: PathBuf::from("cand.png"),
            content_fingerprint: None,
        };
        state.candidate_pages.push(cand);
        state.match_items.push(MatchItem {
            raw_page: raw,
            match_page: None,
            source: MatchSource::Auto,
            similarity: Some(0.42),
            decision: None,
        });

        state.override_match_row(0, 0);
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.match_items[0].similarity.is_none());

        state.clear_match_row(0);
        assert!(state.match_items[0].match_page.is_none());
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.match_items[0].similarity.is_none());
    }

    #[test]
    fn test_default_state_enables_koharu_direct_overlay() {
        let state = AppState::load_or_default();
        assert!(state.config.koharu_layout);
        assert!(state.config.roma_refine);
        assert_eq!(state.config.segment_model, SegmentModel::HybridTextBubble);
        let cfg_v2 = state.render_config();
        assert!(cfg_v2.mask.koharu_layout);
        assert_eq!(cfg_v2.mask.model_id, "mask.hybrid_text_bubble");
    }

    #[test]
    fn test_run_batch_job_blocks_no_mask_direct_image() {
        let mut state = make_test_state();
        state.config.align_mode = AlignMode::DirectResize;
        state.config.output_mode = OutputMode::DirectImage;
        state.match_items.push(MatchItem {
            raw_page: PageRef {
                path: PathBuf::from("raw.png"),
                region: CropRegion::Full,
                display_name: "raw".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw.png"),
                content_fingerprint: None,
            },
            match_page: Some(PageRef {
                path: PathBuf::from("cand.png"),
                region: CropRegion::Full,
                display_name: "cand".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("cand.png"),
                content_fingerprint: None,
            }),
            source: MatchSource::Manual,
            similarity: None,
            decision: None,
        });

        state.run_batch_job(true);
        assert!(!state.run_state.is_running);
        let err = state.error_message.expect("must block no_mask DirectImage");
        assert!(err.contains("空白蒙版"));
    }

    #[test]
    fn test_run_match_job_blocks_dinov2_and_preserves_existing_items() {
        let mut state = make_test_state();
        state.config.matcher_model = MatcherModel::Dinov2;
        state.match_items.push(MatchItem {
            raw_page: PageRef {
                path: PathBuf::from("raw.png"),
                region: CropRegion::Full,
                display_name: "raw".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw.png"),
                content_fingerprint: None,
            },
            match_page: Some(PageRef {
                path: PathBuf::from("cand.png"),
                region: CropRegion::Full,
                display_name: "cand".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("cand.png"),
                content_fingerprint: None,
            }),
            source: MatchSource::Manual,
            similarity: None,
            decision: None,
        });

        state.run_match_job();
        assert!(!state.run_state.is_running);
        assert_eq!(state.match_items.len(), 1);
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert!(state.error_message.expect("must warn").contains("DINOv2"));
    }

    #[test]
    fn test_load_config_v2_from_legacy_json_with_unknown_keys_and_idempotency() {
        let legacy_base = serde_json::to_value(RemakeConfig {
            similar_threshold: 0.81,
            matcher_model: MatcherModel::ResNet50,
            align_mode: AlignMode::DirectResize,
            segment_model: SegmentModel::HybridTextBubble,
            ..RemakeConfig::default()
        })
        .expect("serialize legacy");
        let mut obj = legacy_base.as_object().expect("object").clone();
        obj.insert("custom_legacy_flag".to_string(), serde_json::json!(true));
        obj.insert("old_note".to_string(), serde_json::json!("keep"));
        let raw_v1 = serde_json::to_string(&obj).expect("stringify v1");

        let r1 = load_config_v2_from_json(&raw_v1).expect("migrate v1");
        assert_eq!(r1.migrated_from_version, 1);
        assert_eq!(r1.config.version, 2);
        assert!((r1.config.matching.similar_threshold - 0.81).abs() < 1e-6);
        assert_eq!(r1.preserved_unknown_keys.len(), 2);
        assert!(r1.config.unknown_fields.contains_key("custom_legacy_flag"));
        assert!(r1.config.unknown_fields.contains_key("old_note"));

        // Re-load serialized v2 -> idempotent.
        let raw_v2 = serde_json::to_string(&r1.config).expect("stringify v2");
        let r2 = load_config_v2_from_json(&raw_v2).expect("load v2");
        assert_eq!(r2.migrated_from_version, 2);
        assert_eq!(r1.config, r2.config);
    }

    #[test]
    fn test_run_match_job_blocks_invalid_config_before_spawn() {
        let mut state = make_test_state();
        state.config.similar_threshold = 2.0;
        state.run_match_job();
        assert!(!state.run_state.is_running);
        let err = state
            .error_message
            .expect("invalid threshold must be blocked");
        assert!(err.contains("similar_threshold"));
    }

    #[test]
    fn test_t06_recompute_assignments_for_threshold_uses_cache_and_preserves_locks() {
        use std::sync::atomic::AtomicUsize;

        struct CountingExtractor(Arc<AtomicUsize>);
        impl FeatureExtractor for CountingExtractor {
            fn id(&self) -> &str {
                "test.counting"
            }
            fn extract(
                &mut self,
                _pages: &[PageRef],
                _ctx: &RunContext,
            ) -> Result<Vec<Embedding>, manga_core::domain::EngineError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Vec::new())
            }
        }

        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };

        let mut state = make_test_state();
        state.raw_pages = vec![make_page("raw", "r0"), make_page("raw", "r1")];
        state.candidate_pages = vec![make_page("cand", "c0"), make_page("cand", "c1")];
        state.cached_similarity_matrix = Some(vec![
            vec![Some(0.99), Some(0.76)],
            vec![Some(0.76), Some(0.74)],
        ]);
        state.match_items = vec![
            MatchItem {
                raw_page: state.raw_pages[0].clone(),
                match_page: None,
                source: MatchSource::Auto,
                similarity: None,
                decision: None,
            },
            MatchItem {
                raw_page: state.raw_pages[1].clone(),
                match_page: None,
                source: MatchSource::Auto,
                similarity: None,
                decision: None,
            },
        ];

        let extract_calls = Arc::new(AtomicUsize::new(0));
        let _unused = CountingExtractor(Arc::clone(&extract_calls));

        // At threshold 0.75, two-level Hungarian must pick (0 -> 1: 0.76) and (1 -> 0: 0.76).
        state.config.similar_threshold = 0.75;
        assert!(state.recompute_assignments_for_threshold());
        assert_eq!(extract_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c1")
        );
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );

        // Lock row 0 -> c0 manually (explicitly allowing temporary duplicate with auto row 1), raise threshold to 0.80.
        // Row 0 stays locked on c0 (preserving similarity from cached_similarity_matrix), row 1 cannot take c0 and falls unmatched below 0.80.
        state.allow_duplicate_manual = true;
        state.override_match_row(0, 0);
        state.allow_duplicate_manual = false;
        assert!(state.match_items[0].is_locked());
        state.config.similar_threshold = 0.80;
        assert!(state.recompute_assignments_for_threshold());
        assert_eq!(extract_calls.load(Ordering::Relaxed), 0);
        assert!(state.match_items[0].is_locked());
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert_eq!(state.match_items[0].similarity, Some(0.99));
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );
        assert!(state.match_items[1].match_page.is_none());
    }

    #[test]
    fn test_t06_manual_override_conflict_blocked_until_allowed() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let mut state = make_test_state();
        state.raw_pages = vec![make_page("raw", "r0"), make_page("raw", "r1")];
        state.candidate_pages = vec![make_page("cand", "c0"), make_page("cand", "c1")];
        state.match_items = vec![
            MatchItem {
                raw_page: state.raw_pages[0].clone(),
                match_page: Some(state.candidate_pages[0].clone()),
                source: MatchSource::Auto,
                similarity: Some(0.90),
                decision: None,
            },
            MatchItem {
                raw_page: state.raw_pages[1].clone(),
                match_page: Some(state.candidate_pages[1].clone()),
                source: MatchSource::Auto,
                similarity: Some(0.88),
                decision: None,
            },
        ];

        state.cached_similarity_matrix = Some(vec![vec![None, None], vec![Some(0.42), Some(0.84)]]);
        assert_eq!(state.candidate_order(1)[0].0, 1);
        state.begin_pairing(1);
        state.pick_candidate(1, 0);
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c1"
        );
        state.confirm_transfer(1, 0, 0);
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c0"
        );
        assert_eq!(
            state.match_items[0]
                .match_page
                .as_ref()
                .unwrap()
                .display_name,
            "c1"
        );
        state.clear_match_row(1);
        state.pick_candidate(1, 1);
        state.confirm_transfer(1, 1, 0);
        assert!(state.match_items[0].match_page.is_none());
        state.begin_pairing(0);
        state.pick_candidate(0, 0);
        assert!(state
            .match_items
            .iter()
            .all(|it| state.included(it) && it.is_locked()));
        // Conflict: row 1 tries to pick c0 which row 0 already uses.
        state.override_match_row(1, 0);
        assert!(state
            .error_message
            .as_deref()
            .unwrap_or("")
            .contains("冲突"));
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c1")
        );

        // Explicitly allow duplicate manual selection.
        state.allow_duplicate_manual = true;
        state.override_match_row(1, 0);
        assert!(state.error_message.is_none());
        assert_eq!(
            state.match_items[1]
                .match_page
                .as_ref()
                .map(|p| p.display_name.as_str()),
            Some("c0")
        );
        assert!(state.match_items[1].is_locked());
    }

    #[test]
    fn test_t10_fast_preview_switch_drops_stale_seq() {
        let mut state = make_test_state();
        state.preview_seq = 2;

        let make_preview = |title: &str| PreviewData {
            title: title.to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 8,
            height: 8,
            warning: None,
            elapsed_ms: 12,
            page_reports: Vec::new(),
            editor: None,
        };

        // Newer seq=2 arrives first, followed by stale slow seq=1.
        let _ = state.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 2,
            data: make_preview("preview_seq_2"),
        });
        let _ = state.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 1,
            data: make_preview("preview_seq_1_stale"),
        });

        assert!(state.poll_channels());
        assert_eq!(
            state.preview.as_ref().map(|p| p.title.as_str()),
            Some("preview_seq_2")
        );
    }

    #[test]
    fn test_t10_cancel_and_restart_drops_stale_job_events() {
        let mut state = make_test_state();
        state.active_job_id = 1;
        state.batch_lifecycle = BatchLifecycleState::Running;
        state.run_state.is_running = true;

        // Cancel enters Cancelling (does NOT lie and jump straight to Cancelled).
        state.cancel_active_job();
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Cancelling);
        assert!(state.cancel_flag.load(Ordering::Relaxed));

        // Worker confirms cancellation at safe boundary -> Cancelled.
        let _ = state.runtime.event_tx.send(WorkerEvent::BatchCancelled {
            job_id: 1,
            elapsed_ms: 42,
        });
        assert!(state.poll_channels());
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Cancelled);
        assert!(!state.run_state.is_running);

        // Start a brand-new job (job_id=2).
        state.batch_lifecycle = state
            .batch_lifecycle
            .transition(BatchLifecycleState::Idle)
            .expect("cancelled->idle")
            .transition(BatchLifecycleState::Queued)
            .expect("idle->queued")
            .transition(BatchLifecycleState::Running)
            .expect("queued->running");
        state.active_job_id = 2;
        state.run_state.is_running = true;
        state.run_state.progress_done = 0;

        // Late events from job_id=1 must be dropped completely.
        let _ = state.runtime.event_tx.send(WorkerEvent::BatchProgress {
            job_id: 1,
            progress: BatchProgress {
                done: 99,
                total: 99,
                current_name: "stale_job_1".to_string(),
                elapsed_ms: 999,
            },
        });
        let _ = state.runtime.event_tx.send(WorkerEvent::BatchFinished {
            job_id: 1,
            results: Vec::new(),
            outcomes: Vec::new(),
            final_state: BatchLifecycleState::Completed,
            elapsed_ms: 999,
        });

        assert!(!state.poll_channels());
        assert_eq!(state.batch_lifecycle, BatchLifecycleState::Running);
        assert!(state.run_state.is_running);
        assert_eq!(state.run_state.progress_done, 0);
    }

    #[test]
    fn test_t12_release_example_config_and_cwd_independent_model_resolution() {
        let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("docs")
            .join("config.example.v2.json");
        let raw_json = std::fs::read_to_string(&example_path)
            .expect("docs/config.example.v2.json must exist and be readable");

        let report = load_config_v2_from_json(&raw_json)
            .expect("docs/config.example.v2.json must parse as ConfigV2");
        assert_eq!(report.migrated_from_version, 2);
        assert!(
            report.preserved_unknown_keys.is_empty(),
            "example config must not contain unknown keys: {:?}",
            report.preserved_unknown_keys
        );
        assert!(
            report.config.unknown_fields.is_empty(),
            "example config must not leave unknown fields: {:?}",
            report.config.unknown_fields
        );
        assert!(
            report.config.validate().is_ok(),
            "example config must pass ConfigV2::validate(): {:?}",
            report.config.validate().err()
        );
        assert_eq!(
            report.config.matching.matcher_id,
            manga_core::domain::config_v2::ids::MATCHER_RESNET50
        );
        assert_eq!(
            report.config.align.algorithm_id,
            manga_core::domain::config_v2::ids::ALIGN_XFEAT_HOMOGRAPHY
        );
        assert_eq!(
            report.config.mask.model_id,
            manga_core::domain::config_v2::ids::MASK_HYBRID_TEXT_BUBBLE
        );
        assert!(report.config.mask.koharu_layout);
        assert!(report.config.mask.roma_refine);
        assert_eq!(
            report.config.output.exporter_id,
            manga_core::domain::config_v2::ids::EXPORT_IMAGE
        );
        assert!(!report.config.output.rename_copy);
        assert!(report.config.resource.use_gpu_directml);
        assert!(report.config.resource.allow_cpu_fallback);

        // Verify model resolution does not depend on process CWD (e.g. launching from %TEMP%).
        struct CwdGuard(PathBuf);
        impl Drop for CwdGuard {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let orig_cwd = std::env::current_dir().expect("current_dir");
        let _guard = CwdGuard(orig_cwd);
        let temp_dir = std::env::temp_dir();
        std::env::set_current_dir(&temp_dir).expect("switch cwd to temp_dir");

        for model_file in ["matcher_resnet50.onnx", "ctd.onnx"] {
            let resolved = manga_core::adapters::onnx::resolve_model_path(model_file, None)
                .unwrap_or_else(|| {
                    panic!("resolve_model_path({model_file}) must succeed from temp CWD")
                });
            assert!(
                resolved.is_file(),
                "resolved model must exist: {resolved:?}"
            );
        }
    }

    #[test]
    fn test_write_file_atomic_overwrites_safely() {
        let dir = std::env::temp_dir().join(format!(
            "atomic-write-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("settings.json");

        settings::write_file_atomic(&target, r#"{"v":1}"#).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), r#"{"v":1}"#);
        assert!(
            fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .all(|e| !e.file_name().to_string_lossy().starts_with(".tmp_")),
            "temporary file should not remain after first write"
        );

        settings::write_file_atomic(&target, r#"{"v":2,"updated":true}"#).unwrap();
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            r#"{"v":2,"updated":true}"#
        );
        assert!(
            fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .all(|e| !e.file_name().to_string_lossy().starts_with(".tmp_")),
            "temporary file should not remain after overwrite"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave3_pending_drop_images_queued_on_preview_replace_prefetch_evict_and_clear() {
        let mut st = make_test_state();
        let mk_img = || crate::thumbs::rgba_to_render_image(image::RgbaImage::new(4, 4));
        let mk_preview = |title: &str| PreviewData {
            title: title.to_string(),
            raw_image: Some(mk_img()),
            out_image: None,
            mask_image: None,
            width: 4,
            height: 4,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(EditorSession::new(
                0,
                PageRef {
                    path: PathBuf::from(format!("{title}.png")),
                    region: CropRegion::Full,
                    display_name: title.to_string(),
                    source_root_id: "raw".to_string(),
                    relative_path: PathBuf::from(format!("{title}.png")),
                    content_fingerprint: None,
                },
                None,
                RgbImage::new(4, 4),
                RgbImage::new(4, 4),
                None,
                None,
                None,
            )
            .expect("matching dimensions should succeed")),
        };

        for i in 0..3 {
            st.match_items.push(MatchItem {
                raw_page: PageRef {
                    path: PathBuf::from(format!("r{i}.png")),
                    region: CropRegion::Full,
                    display_name: format!("r{i}"),
                    source_root_id: "raw".to_string(),
                    relative_path: PathBuf::from(format!("r{i}.png")),
                    content_fingerprint: None,
                },
                match_page: None,
                similarity: None,
                source: MatchSource::Auto,
                decision: None,
            });
        }

        st.preview_seq = 1;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 1,
            data: mk_preview("p0"),
        });
        assert!(st.poll_channels());
        assert!(st.runtime.pending_drop_images.is_empty());

        st.preview_seq = 2;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 2,
            data: mk_preview("p1"),
        });
        assert!(st.poll_channels());
        assert_eq!(st.runtime.pending_drop_images.len(), 2);
        st.runtime.pending_drop_images.clear();

        // Prefetch 3 items -> 3rd evicts 1st (2 images: raw + editor.out_image)
        for row_idx in 0..3 {
            let _ = st.runtime.event_tx.send(WorkerEvent::PreviewPrefetched {
                match_epoch: st.match_epoch,
                prefetch_gen: st.editor_prefetch_gen,
                row_idx,
                data: mk_preview(&format!("pre{row_idx}")),
            });
        }
        let _ = st.poll_channels();
        assert_eq!(st.editor_prefetch_cache.len(), 2);
        assert_eq!(st.runtime.pending_drop_images.len(), 2);
        st.runtime.pending_drop_images.clear();

        st.close_editor();
        // 1 active preview (2 imgs) + 2 prefetched previews (4 imgs) = 6 images queued for GPU drop
        assert_eq!(st.runtime.pending_drop_images.len(), 6);
    }

    #[test]
    fn test_queue_drop_preview_drains_stroke_tiles() {
        let mut st = make_test_state();
        let mut preview = PreviewData {
            title: "tiled".to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 300,
            height: 300,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(
                EditorSession::new(
                    0,
                    PageRef {
                        path: PathBuf::from("r0.png"),
                        region: CropRegion::Full,
                        display_name: "r0".to_string(),
                        source_root_id: "raw".to_string(),
                        relative_path: PathBuf::from("r0.png"),
                        content_fingerprint: None,
                    },
                    None,
                    RgbImage::new(300, 300),
                    RgbImage::new(300, 300),
                    None,
                    None,
                    None,
                )
                .unwrap(),
            ),
        };
        let ed = preview.editor.as_mut().unwrap();
        let _ = ed.begin_stroke(BrushStrokeMode::RevealTop, 10.0, 10.0, 4, 1.0, false);
        let _ = ed.end_stroke(false, false);
        assert!(ed.has_stroke_tiles());
        let tile_ptr = ed.stroke_tiles.iter().flatten().next().unwrap().clone();

        st.queue_drop_preview(preview);
        assert!(st
            .runtime
            .pending_drop_images
            .iter()
            .any(|img| Arc::ptr_eq(img, &tile_ptr)));
    }

    #[test]
    fn wave3_saved_rows_lookup_is_in_memory_and_populated_on_match() {
        let mut st = make_test_state();
        assert!(!st.editor_row_has_saved_project(0));
        st.editor_saved_rows.insert(0);
        assert!(st.editor_row_has_saved_project(0));
        assert!(!st.editor_row_has_saved_project(1));
    }

    #[test]
    fn test_manual_override_populates_similarity_from_cached_matrix() {
        let mut state = make_test_state();
        let raw = PageRef {
            path: PathBuf::from("raw.png"),
            region: CropRegion::Full,
            display_name: "raw".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("raw.png"),
            content_fingerprint: None,
        };
        let cand = PageRef {
            path: PathBuf::from("cand.png"),
            region: CropRegion::Full,
            display_name: "cand".to_string(),
            source_root_id: "cand".to_string(),
            relative_path: PathBuf::from("cand.png"),
            content_fingerprint: None,
        };
        state.raw_pages.push(raw.clone());
        state.candidate_pages.push(cand);
        state.cached_similarity_matrix = Some(vec![vec![Some(0.876)]]);
        state.match_items.push(MatchItem {
            raw_page: raw,
            match_page: None,
            source: MatchSource::Auto,
            similarity: None,
            decision: None,
        });

        state.override_match_row(0, 0);
        assert_eq!(state.match_items[0].source, MatchSource::Manual);
        assert_eq!(state.match_items[0].similarity, Some(0.876));
        assert!(state.status_message.contains("87.6%"));
    }

    #[test]
    fn test_match_state_persistence_restore_and_fresh_folder_no_ghost_matches() {
        let tmp = std::env::temp_dir().join(format!(
            "match-state-gui-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let raw_dir = tmp.join("raw");
        let cand_dir = tmp.join("cand");
        fs::create_dir_all(&raw_dir).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();
        for name in ["01.png", "02.png"] {
            RgbImage::from_pixel(16, 24, image::Rgb([100, 120, 140]))
                .save(raw_dir.join(name))
                .unwrap();
            RgbImage::from_pixel(16, 24, image::Rgb([100, 120, 140]))
                .save(cand_dir.join(name))
                .unwrap();
        }

        let wait_queue = |st: &mut AppState| {
            for _ in 0..500 {
                st.poll_channels();
                if !st.editor_queue_loading {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("editor queue load timeout");
        };

        // 1. Fresh folder with no match_state.json and no .mrp -> no ghost matches.
        let mut st = make_test_state();
        st.config.match_to_dir = raw_dir.clone();
        st.config.match_from_dir = cand_dir.clone();
        st.start_editor_queue_load_async();
        wait_queue(&mut st);
        assert!(st.match_items.is_empty());
        assert_eq!(st.status_message, "就绪 · 点击「匹配」开始配对");

        // 2. Persist match state with similarity, manual lock, and exclusion.
        st.run_by_order_match();
        st.match_items[0].source = MatchSource::Manual;
        st.match_items[0].similarity = Some(0.925);
        st.exclude_pair(1);
        st.persist_match_state();
        assert!(manga_core::project::match_state_path(&raw_dir).is_file());

        // Add a new raw page after saving match_state.json; it must restore as unmatched.
        RgbImage::from_pixel(16, 24, image::Rgb([50, 60, 70]))
            .save(raw_dir.join("03.png"))
            .unwrap();

        let mut restored = make_test_state();
        restored.config.match_to_dir = raw_dir.clone();
        restored.config.match_from_dir = cand_dir.clone();
        restored.start_editor_queue_load_async();
        wait_queue(&mut restored);
        assert_eq!(restored.match_items.len(), 3);
        assert_eq!(restored.match_items[0].source, MatchSource::Manual);
        assert!(restored.match_items[0].is_locked());
        assert_eq!(restored.match_items[0].similarity, Some(0.925));
        assert!(!restored.excluded(&restored.match_items[0]));
        assert!(restored.excluded(&restored.match_items[1]));
        assert!(restored.match_items[2].match_page.is_none());
        assert!(restored.status_message.contains("已恢复匹配记录: 2/3 页"));

        // 3. Delete match_state.json and create a legacy .mrp -> falls back for Editor.
        fs::remove_file(manga_core::project::match_state_path(&raw_dir)).unwrap();
        let legacy_mrp = project_path_for_page(&raw_dir, &restored.raw_pages[0]);
        fs::create_dir_all(legacy_mrp.parent().unwrap()).unwrap();
        fs::write(&legacy_mrp, b"MRP1").unwrap();

        let mut legacy = make_test_state();
        legacy.config.match_to_dir = raw_dir.clone();
        legacy.config.match_from_dir = cand_dir;
        legacy.start_editor_queue_load_async();
        wait_queue(&mut legacy);
        assert_eq!(legacy.match_items.len(), 3);
        assert!(legacy.editor_row_has_saved_project(0));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_pause_resume_cancel_lifecycle_no_deadlock() {
        let mut st = make_test_state();
        st.active_job_id = 1;
        st.batch_lifecycle = BatchLifecycleState::Running;
        st.run_state.is_running = true;

        st.pause_batch_job();
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Paused);
        assert!(st.pause_flag.load(Ordering::Relaxed));

        st.resume_paused_job();
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Running);
        assert!(!st.pause_flag.load(Ordering::Relaxed));

        // Pause again, then cancel: pause_flag must be cleared so paused worker exits.
        st.pause_batch_job();
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Paused);
        assert!(st.pause_flag.load(Ordering::Relaxed));

        st.cancel_active_job();
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Cancelling);
        assert!(st.cancel_flag.load(Ordering::Relaxed));
        assert!(!st.pause_flag.load(Ordering::Relaxed));
    }

    #[test]
    fn test_batch_page_finished_updates_editor_saved_and_issue_pixels_while_running() {
        let mut st = make_test_state();
        st.active_job_id = 7;
        st.batch_lifecycle = BatchLifecycleState::Running;
        st.run_state.is_running = true;
        st.active_tab = ActiveTab::Remake;

        let outcome = PageOutcome {
            page_id: PageId {
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("01.png"),
                region: CropRegion::Full,
            },
            status: PageOutcomeStatus::Succeeded,
            output_paths: vec![PathBuf::from("out/01.png")],
            error_code: None,
            message: None,
            retryable: false,
            elapsed_ms: 120,
        };
        let _ = st.runtime.event_tx.send(WorkerEvent::BatchPageFinished {
            job_id: 7,
            row_idx: 2,
            outcome,
            reports: Vec::new(),
            mrp_saved: true,
            issue_pixel_count: Some(42),
        });
        assert!(st.poll_channels());
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Running);
        assert!(st.run_state.is_running);
        assert!(st.editor_saved_rows.contains(&2));
        assert_eq!(st.editor_issue_pixels.get(&2).copied(), Some(42));
    }

    #[test]
    fn test_open_editor_row_if_remade_leaves_unremade_row_idle() {
        let mut st = make_test_state();
        let raw = PageRef {
            path: PathBuf::from("nonexistent_dir/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let cand = PageRef {
            path: PathBuf::from("nonexistent_dir/01_cn.png"),
            region: CropRegion::Full,
            display_name: "01_cn".to_string(),
            source_root_id: "cand".to_string(),
            relative_path: PathBuf::from("01_cn.png"),
            content_fingerprint: None,
        };
        st.match_items.push(MatchItem {
            raw_page: raw,
            match_page: Some(cand),
            source: MatchSource::Auto,
            similarity: Some(0.95),
            decision: None,
        });
        st.preview_loading = true;
        st.open_editor_row_if_remade(0);
        assert_eq!(st.selected_row, Some(0));
        assert!(st.preview.is_none());
        assert!(!st.preview_loading);
    }

    #[test]
    fn test_toggle_lock_row_and_persisted_locked_flag() {
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!(
            "lock-persist-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        st.config.match_to_dir = tmp.clone();
        st.config.match_from_dir = tmp.clone();

        let make_page = |root: &str, name: &str| PageRef {
            path: tmp.join(format!("{root}_{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        st.match_items.push(MatchItem {
            raw_page: make_page("raw", "01"),
            match_page: Some(make_page("cand", "01")),
            source: MatchSource::Auto,
            similarity: Some(0.88),
            decision: None,
        });

        assert!(!st.match_items[0].is_locked());
        st.toggle_lock_row(0);
        assert!(st.match_items[0].is_locked());
        assert_eq!(st.match_items[0].similarity, Some(0.88));

        let loaded = load_match_state(&tmp).unwrap().expect("persisted match state");
        assert!(loaded.items[0].locked);

        st.toggle_lock_row(0);
        assert!(!st.match_items[0].is_locked());
        let loaded2 = load_match_state(&tmp).unwrap().expect("persisted match state");
        assert!(!loaded2.items[0].locked);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sort_locked_orders_locked_rows_first_and_reverses() {
        let mut st = make_test_state();
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        for i in 0..4 {
            st.match_items.push(MatchItem {
                raw_page: make_page("raw", &format!("{i:02}")),
                match_page: Some(make_page("cand", &format!("{i:02}"))),
                source: MatchSource::Auto,
                similarity: Some(0.9),
                decision: None,
            });
        }
        st.toggle_lock_row(1);
        st.toggle_lock_row(3);
        st.sort_locked = true;
        st.sort_desc = false;
        assert_eq!(crate::views::match_list::visible_pairs(&st), vec![1, 3, 0, 2]);
        st.sort_desc = true;
        assert_eq!(crate::views::match_list::visible_pairs(&st), vec![2, 0, 3, 1]);
    }

    #[test]
    fn test_multi_select_click_ctrl_shift_and_checkbox() {
        let mut st = make_test_state();
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        for i in 0..5 {
            st.match_items.push(MatchItem {
                raw_page: make_page("raw", &format!("{i:02}")),
                match_page: Some(make_page("cand", &format!("{i:02}"))),
                source: MatchSource::Auto,
                similarity: Some(0.9),
                decision: None,
            });
        }
        let order = vec![0, 2, 4, 1, 3];

        // Plain click selects single row and sets anchor
        st.handle_row_click(2, false, false, &order);
        assert_eq!(st.selected_rows, HashSet::from([2]));
        assert_eq!(st.selection_anchor, Some(2));

        // Shift+click selects contiguous range along visible_order
        st.handle_row_click(1, false, true, &order);
        assert_eq!(st.selected_rows, HashSet::from([2, 4, 1]));

        // Ctrl+click toggles single row without clearing others
        st.handle_row_click(3, true, false, &order);
        assert_eq!(st.selected_rows, HashSet::from([2, 4, 1, 3]));
        st.handle_row_click(4, true, false, &order);
        assert_eq!(st.selected_rows, HashSet::from([2, 1, 3]));

        // Checkbox toggle adds/removes
        st.toggle_row_checkbox(0);
        assert!(st.selected_rows.contains(&0));
        st.toggle_row_checkbox(0);
        assert!(!st.selected_rows.contains(&0));

        // Clear selection
        st.clear_row_selection();
        assert!(st.selected_rows.is_empty());
        assert_eq!(st.selection_anchor, None);
    }

    #[test]
    fn clear_selected_matches_unpairs_only_selected_rows() {
        let mut st = make_test_state();
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        st.match_items.clear();
        for i in 0..4 {
            let raw = make_page("raw", &format!("r{i}"));
            let matched = make_page("cand", &format!("c{i}"));
            st.match_items.push(MatchItem {
                raw_page: raw.clone(),
                match_page: Some(matched.clone()),
                source: MatchSource::Manual,
                similarity: Some(0.9),
                decision: Some(MatchDecision::manual(
                    page_id_from_ref(&raw),
                    Some(page_id_from_ref(&matched)),
                    MatchStatus::NeedsReview,
                    None,
                )),
            });
            st.scoring_rows.insert(i);
        }
        st.match_stats = MatchStats::from_items(&st.match_items);
        st.selected_rows = HashSet::from([1, 3]);

        st.clear_selected_matches();

        for i in [1, 3] {
            let item = &st.match_items[i];
            assert!(item.match_page.is_none());
            assert!(item.similarity.is_none());
            assert_eq!(item.source, MatchSource::Auto);
            assert!(item.decision.is_none());
            assert!(!st.scoring_rows.contains(&i));
        }
        for i in [0, 2] {
            let item = &st.match_items[i];
            assert!(item.match_page.is_some());
            assert_eq!(item.similarity, Some(0.9));
            assert_eq!(item.source, MatchSource::Manual);
            assert!(item.decision.is_some());
            assert!(st.scoring_rows.contains(&i));
        }
        assert_eq!(st.status_message, "已批量解除 2 页配对");
    }

    #[test]
    fn test_format_error_summary_cjk_newlines_and_truncation() {
        let raw = "  模型缺失：\n\t无法找到   ctd.onnx  \r\n请检查 models 目录是否完整并重新下载所需权重文件，如果问题持续请查看日志详情。  ";
        let summary = super::events::format_error_summary(raw, 20);
        assert!(!summary.contains('\n'));
        assert!(!summary.contains('\r'));
        assert!(!summary.contains("  "));
        assert!(summary.ends_with('…'));
        assert_eq!(summary.chars().count(), 21);

        let short = super::events::format_error_summary("权限\n不足", 80);
        assert_eq!(short, "权限 不足");

        let exact = super::events::format_error_summary("中文错误", 4);
        assert_eq!(exact, "中文错误");
    }

    #[test]
    fn preview_and_plain_errors_do_not_clear_active_batch_running_state() {
        let mut st = make_test_state();
        st.active_job_id = 7;
        st.preview_seq = 3;
        st.preview_loading = true;
        st.batch_lifecycle = BatchLifecycleState::Running;
        st.run_state.is_running = true;

        let _ = st.runtime.event_tx.send(WorkerEvent::JobError {
            job_id: None,
            preview_seq: Some(3),
            message: "preview failed".to_string(),
            fatal: false,
        });
        assert!(st.poll_channels());
        assert!(!st.preview_loading);
        assert!(st.run_state.is_running);
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Running);

        let _ = st.runtime.event_tx.send(WorkerEvent::Error("plain error".to_string()));
        assert!(st.poll_channels());
        assert!(st.run_state.is_running);
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Running);

        let _ = st.runtime.event_tx.send(WorkerEvent::JobError {
            job_id: Some(7),
            preview_seq: None,
            message: "batch failed".to_string(),
            fatal: true,
        });
        assert!(st.poll_channels());
        assert!(!st.run_state.is_running);
        assert_eq!(st.batch_lifecycle, BatchLifecycleState::Failed);
    }

    #[test]
    fn env_health_recovery_clears_env_error_without_clearing_general_error() {
        let mut st = make_test_state();
        st.run_state.is_running = false;
        st.model_download_status = None;
        st.error_message = None;
        st.error_source = ErrorSource::General;
        st.env_health_status_active = true;

        // 1. Env health check failure sets ErrorSource::EnvHealth and activates env status.
        let _ = st
            .runtime
            .event_tx
            .send(WorkerEvent::EnvHealthChecked(Err("missing model".to_string())));
        assert!(st.poll_channels());
        assert_eq!(st.error_source, ErrorSource::EnvHealth);
        assert!(st.error_message.is_some());
        assert!(st.env_health_status_active);

        // 2. Subsequent recovery clears the EnvHealth error and updates status to ready.
        let _ = st
            .runtime
            .event_tx
            .send(WorkerEvent::EnvHealthChecked(Ok(PathBuf::from("ok"))));
        assert!(st.poll_channels());
        assert_eq!(st.error_message, None);
        assert_eq!(st.error_source, ErrorSource::General);
        assert_eq!(st.status_message, "环境就绪 · Koharu + RoMa 可用");

        // 3. A general error MUST NOT be cleared by EnvHealthChecked(Ok(_)).
        let _ = st
            .runtime
            .event_tx
            .send(WorkerEvent::Error("ordinary failure".to_string()));
        assert!(st.poll_channels());
        assert_eq!(st.error_source, ErrorSource::General);
        assert_eq!(st.error_message.as_deref(), Some("ordinary failure"));
        assert!(!st.env_health_status_active);

        let _ = st
            .runtime
            .event_tx
            .send(WorkerEvent::EnvHealthChecked(Ok(PathBuf::from("ok"))));
        assert!(!st.poll_channels());
        assert_eq!(st.error_message.as_deref(), Some("ordinary failure"));
        assert_eq!(st.status_message, "错误：ordinary failure");
    }

    #[test]
    fn batch_finished_counts_warn_mask_empty_constant_only() {
        let mut st = make_test_state();
        st.active_job_id = 9;
        st.batch_lifecycle = BatchLifecycleState::Running;
        st.run_state.is_running = true;

        let make_outcome = |name: &str, msg: Option<&str>| PageOutcome {
            page_id: PageId {
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from(name),
                region: CropRegion::Full,
            },
            status: PageOutcomeStatus::NeedsReview,
            output_paths: Vec::new(),
            error_code: None,
            message: msg.map(str::to_string),
            retryable: false,
            elapsed_ms: 10,
        };

        let _ = st.runtime.event_tx.send(WorkerEvent::BatchFinished {
            job_id: 9,
            results: Vec::new(),
            outcomes: vec![
                make_outcome("a.png", Some(WARN_MASK_EMPTY)),
                make_outcome(
                    "b.png",
                    Some(&format!("{WARN_ALIGN_FALLBACK}; {WARN_MASK_EMPTY}")),
                ),
                // Substring-only Chinese text without WARN_MASK_EMPTY must not match.
                make_outcome("c.png", Some("自动蒙版为空，保留底图，请人工复核")),
                make_outcome("d.png", None),
            ],
            final_state: BatchLifecycleState::Completed,
            elapsed_ms: 50,
        });
        assert!(st.poll_channels());
        assert!(st.status_message.contains("2 页自动蒙版为空"));
    }

    #[test]
    fn test_legacy_and_v2_deprecated_fields_backward_compat_migration() {
        let raw_v1 = r#"{
            "similar_threshold": 0.78,
            "segment_model": "ResNetUNet",
            "blend_mode": "Poisson",
            "enable_bubble_upscale": true,
            "extract_non_white_text_alpha": true,
            "preserve_bubble_border": true,
            "enable_nonrigid_refine": true,
            "selection_contract": 2,
            "selection_feather": 4,
            "legacy_extra": 1
        }"#;
        let r1 = load_config_v2_from_json(raw_v1).expect("migrate legacy v1 with deprecated fields");
        assert_eq!(r1.migrated_from_version, 1);
        assert_eq!(r1.config.version, 2);
        assert_eq!(r1.config.mask.model_id, ids::MASK_HYBRID_TEXT_BUBBLE);
        assert_eq!(r1.config.output.blend_id, ids::BLEND_SOFT_ALPHA);
        assert_eq!(r1.preserved_unknown_keys, vec!["legacy_extra".to_string()]);
        assert!(r1.config.unknown_fields.contains_key("legacy_extra"));
        assert!(!r1.config.unknown_fields.contains_key("enable_bubble_upscale"));
        assert!(!r1.config.unknown_fields.contains_key("selection_feather"));

        let legacy_rt = r1.config.to_legacy();
        assert_eq!(legacy_rt.segment_model, SegmentModel::HybridTextBubble);
        assert_eq!(legacy_rt.blend_mode, BlendMode::SoftAlpha);

        let raw_v2 = r#"{
            "version": 2,
            "matching": { "similar_threshold": 0.82 },
            "align": { "algorithm_id": "align.direct_resize" },
            "mask": { "model_id": "mask.bubble_unet" },
            "enhance": { "enable_bubble_upscale": true, "auto_gray": true },
            "output": { "blend_id": "blend.poisson" },
            "legacy_extra": 1
        }"#;
        let r2 = load_config_v2_from_json(raw_v2).expect("load v2 with deprecated enhance block");
        assert_eq!(r2.migrated_from_version, 2);
        assert_eq!(r2.config.mask.model_id, ids::MASK_HYBRID_TEXT_BUBBLE);
        assert_eq!(r2.config.output.blend_id, ids::BLEND_SOFT_ALPHA);
        assert_eq!(r2.preserved_unknown_keys, vec!["legacy_extra".to_string()]);
        assert!(r2.config.unknown_fields.contains_key("legacy_extra"));
        assert!(!r2.config.unknown_fields.contains_key("enhance"));
    }

    #[test]
    fn test_editor_zoom_by_at_bounds_anchor_and_center() {
        let mut st = make_test_state();
        st.editor_zoom = 1.0;
        st.editor_pan = (24.0, -18.0);
        let anchor = (110.0, -75.0);
        let stage_pt = |s: &AppState| {
            (
                (anchor.0 - s.editor_pan.0) / s.editor_zoom,
                (anchor.1 - s.editor_pan.1) / s.editor_zoom,
            )
        };
        let p0 = stage_pt(&st);

        // Zoom in at anchor keeps pixel under cursor fixed
        st.editor_zoom_by_at(2.5, Some(anchor));
        assert!((st.editor_zoom - 2.5).abs() < 1e-5);
        let p1 = stage_pt(&st);
        assert!((p1.0 - p0.0).abs() < 1e-4 && (p1.1 - p0.1).abs() < 1e-4);

        // Zoom out at anchor keeps pixel under cursor fixed
        st.editor_zoom_by_at(0.5, Some(anchor));
        assert!((st.editor_zoom - 1.25).abs() < 1e-5);
        let p2 = stage_pt(&st);
        assert!((p2.0 - p0.0).abs() < 1e-4 && (p2.1 - p0.1).abs() < 1e-4);

        // Clamp to MAX_EDITOR_ZOOM (16.0) and verify no pan drift when already clamped
        st.editor_zoom_by_at(100.0, Some(anchor));
        assert!((st.editor_zoom - MAX_EDITOR_ZOOM).abs() < 1e-5);
        let pan_at_max = st.editor_pan;
        st.editor_zoom_by_at(2.0, Some(anchor));
        assert!((st.editor_zoom - MAX_EDITOR_ZOOM).abs() < 1e-5);
        assert_eq!(st.editor_pan, pan_at_max);

        // Clamp to MIN_EDITOR_ZOOM (0.25) and verify no pan drift when already clamped
        st.editor_zoom_by_at(0.001, Some(anchor));
        assert!((st.editor_zoom - MIN_EDITOR_ZOOM).abs() < 1e-5);
        let pan_at_min = st.editor_pan;
        st.editor_zoom_by_at(0.5, Some(anchor));
        assert!((st.editor_zoom - MIN_EDITOR_ZOOM).abs() < 1e-5);
        assert_eq!(st.editor_pan, pan_at_min);

        // Toolbar zoom without anchor scales pan around viewport center (0, 0)
        st.editor_zoom = 1.0;
        st.editor_pan = (40.0, -30.0);
        st.editor_zoom_by(2.0);
        assert!((st.editor_zoom - 2.0).abs() < 1e-5);
        assert!((st.editor_pan.0 - 80.0).abs() < 1e-4);
        assert!((st.editor_pan.1 - -60.0).abs() < 1e-4);
    }

    #[test]
    fn test_editor_top_opacity_clamping_and_stage_layer_guard() {
        let mut st = make_test_state();
        assert_eq!(st.editor_top_opacity, 100);
        assert!((st.editor_effective_top_opacity() - 1.0).abs() < 1e-6);

        // Clamping in Output mode
        st.editor_adjust_top_opacity(-35);
        assert_eq!(st.editor_top_opacity, 65);
        assert!((st.editor_effective_top_opacity() - 0.65).abs() < 1e-6);

        st.editor_adjust_top_opacity(-200);
        assert_eq!(st.editor_top_opacity, 0);
        assert!((st.editor_effective_top_opacity() - 0.0).abs() < 1e-6);

        st.editor_adjust_top_opacity(150);
        assert_eq!(st.editor_top_opacity, 100);

        st.editor_set_top_opacity(255);
        assert_eq!(st.editor_top_opacity, 100);

        st.editor_set_top_opacity(42);
        assert_eq!(st.editor_top_opacity, 42);
        assert!((st.editor_effective_top_opacity() - 0.42).abs() < 1e-6);

        // Switching away from Output resets dragging and disables opacity adjustments
        st.opacity_slider_dragging = true;
        st.editor_cycle_stage_layer();
        assert_eq!(st.editor_stage_layer, EditorStageLayer::Top);
        assert!(!st.opacity_slider_dragging);
        assert!((st.editor_effective_top_opacity() - 1.0).abs() < 1e-6);
        st.editor_adjust_top_opacity(-10);
        st.editor_set_top_opacity(80);
        assert_eq!(st.editor_top_opacity, 42);

        st.editor_cycle_stage_layer();
        assert_eq!(st.editor_stage_layer, EditorStageLayer::Base);
        assert!((st.editor_effective_top_opacity() - 1.0).abs() < 1e-6);
        st.editor_adjust_top_opacity(10);
        st.editor_set_top_opacity(10);
        assert_eq!(st.editor_top_opacity, 42);

        // Returning to Output restores effective opacity
        st.editor_cycle_stage_layer();
        assert_eq!(st.editor_stage_layer, EditorStageLayer::Output);
        assert!((st.editor_effective_top_opacity() - 0.42).abs() < 1e-6);
    }

    #[test]
    fn test_editor_step_page_respects_bounds_excluded_and_sort_order() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: format!("{name}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let mut st = make_test_state();
        st.match_items = vec![
            MatchItem {
                raw_page: make_page("raw", "01"),
                match_page: Some(make_page("cand", "01")),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: make_page("raw", "02"),
                match_page: None, // unmatched -> skipped in editable_rows
                similarity: None,
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: make_page("raw", "03"),
                match_page: Some(make_page("cand", "03")),
                similarity: Some(0.93),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: make_page("raw", "04"),
                match_page: Some(make_page("cand", "04")),
                similarity: Some(0.91),
                source: MatchSource::Auto,
                decision: None,
            },
        ];

        // editable_rows = [0, 2, 3]; starting with no selection selects boundary
        assert_eq!(st.editor_step_page(1), Some(0));
        assert_eq!(st.selected_row, Some(0));
        // Cannot step before first page
        assert_eq!(st.editor_step_page(-1), None);
        assert_eq!(st.selected_row, Some(0));

        // Step forward skips unmatched row 1
        assert_eq!(st.editor_step_page(1), Some(1));
        assert_eq!(st.selected_row, Some(2));
        assert_eq!(st.editor_step_page(1), Some(2));
        assert_eq!(st.selected_row, Some(3));
        // Cannot step past last page
        assert_eq!(st.editor_step_page(1), None);
        assert_eq!(st.selected_row, Some(3));

        // Step backward
        assert_eq!(st.editor_step_page(-1), Some(1));
        assert_eq!(st.selected_row, Some(2));

        // Reversed sort order: editable_rows = [3, 2, 0]
        st.editor_sort_desc = true;
        assert_eq!(st.editor_step_page(1), Some(2));
        assert_eq!(st.selected_row, Some(0));
        assert_eq!(st.editor_step_page(-1), Some(1));
        assert_eq!(st.selected_row, Some(2));
    }

    #[test]
    fn test_remake_current_editor_page_disabled_during_batch_and_checks_idle_guard() {
        let make_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: format!("{name}.png"),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let mut st = make_test_state();
        st.match_items = vec![
            MatchItem {
                raw_page: make_page("raw", "01"),
                match_page: Some(make_page("cand", "01")),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: make_page("raw", "02"),
                match_page: None,
                similarity: None,
                source: MatchSource::Auto,
                decision: None,
            },
        ];

        // No active row -> disabled
        assert!(!st.can_remake_current_editor_page());
        // Unmatched row -> disabled
        st.selected_row = Some(1);
        assert!(!st.can_remake_current_editor_page());
        // Matched row & idle -> enabled
        st.selected_row = Some(0);
        assert!(st.can_remake_current_editor_page());

        // Disabled during every active batch lifecycle state
        for active_state in [
            BatchLifecycleState::Queued,
            BatchLifecycleState::Running,
            BatchLifecycleState::Pausing,
            BatchLifecycleState::Paused,
            BatchLifecycleState::Cancelling,
        ] {
            st.batch_lifecycle = active_state;
            assert!(
                !st.can_remake_current_editor_page(),
                "must be disabled during {active_state:?}"
            );
            st.remake_current_editor_page();
            assert!(!st.has_active_editor_remake());
        }

        // Re-enabled once batch reaches terminal/idle states
        for idle_state in [
            BatchLifecycleState::Idle,
            BatchLifecycleState::Completed,
            BatchLifecycleState::PartialFailed,
            BatchLifecycleState::Failed,
            BatchLifecycleState::Cancelled,
        ] {
            st.batch_lifecycle = idle_state;
            assert!(
                st.can_remake_current_editor_page(),
                "must be enabled in {idle_state:?}"
            );
        }

        // Disabled while a non-preview job (e.g. matching) is running, or when row is already active/queued
        st.batch_lifecycle = BatchLifecycleState::Idle;
        st.run_state.is_running = true;
        st.preview_loading = false;
        assert!(!st.can_remake_current_editor_page());
        st.run_state.is_running = false;

        // While row 0 is actively remaking, row 0 is disabled ("重嵌中...") and another matched row is enabled for queueing
        st.match_items.push(MatchItem {
            raw_page: make_page("raw", "03"),
            match_page: Some(make_page("cand", "03")),
            similarity: Some(0.92),
            source: MatchSource::Auto,
            decision: None,
        });
        st.editor_remake_active_row = Some(0);
        assert!(!st.can_remake_current_editor_page());
        assert_eq!(st.editor_remake_button_label(), "重嵌中...");
        st.selected_row = Some(2);
        assert!(st.can_remake_current_editor_page());
        assert_eq!(st.editor_remake_button_label(), "重嵌当前页");
        st.editor_remake_queue.push_back(2);
        assert!(!st.can_remake_current_editor_page());
        assert_eq!(st.editor_remake_button_label(), "排队中...");
        assert_eq!(st.editor_remake_pending_count(), 2);
    }

    #[test]
    fn test_remake_current_editor_page_real_e2e_after_startup_empty_caps_race() {
        if manga_core::adapters::resolve_model_path("ctd.onnx", None).is_none()
            || manga_core::adapters::resolve_model_path("koharu.safetensors", None).is_none()
        {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "remake-current-e2e-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let raw_dir = dir.join("raw");
        let top_dir = dir.join("top");
        fs::create_dir_all(&raw_dir).unwrap();
        fs::create_dir_all(&top_dir).unwrap();

        let base = RgbImage::from_pixel(128, 160, image::Rgb([245, 245, 245]));
        let mut top = base.clone();
        for y in 40..90 {
            for x in 40..88 {
                top.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        for name in ["01.png", "02.png"] {
            base.save(raw_dir.join(name)).unwrap();
            top.save(top_dir.join(name)).unwrap();
        }

        let mut st = make_test_state();
        st.config.match_to_dir = raw_dir.clone();
        st.config.match_from_dir = top_dir.clone();
        st.config.align_mode = AlignMode::Homography;
        st.config.use_gpu_directml = false;
        st.config.roma_refine = false;
        st.run_by_order_match();
        assert_eq!(st.match_items.len(), 2);

        // Seed existing stale .mrp for page 0 on disk; page 1 has no .mrp yet ("待重嵌").
        let raw_page0 = st.match_items[0].raw_page.clone();
        let raw_page1 = st.match_items[1].raw_page.clone();
        let mrp0 = resolve_existing_project_path(&raw_dir, &raw_page0);
        let png0 = output_png_path_for_page(&raw_dir, &raw_page0);
        let mrp1 = resolve_existing_project_path(&raw_dir, &raw_page1);
        let png1 = output_png_path_for_page(&raw_dir, &raw_page1);
        let stale_meta = ProjectMeta {
            version: 1,
            raw_path: raw_dir.join("01.png"),
            raw_region: CropRegion::Full,
            top_path: Some(top_dir.join("01.png")),
            width: 128,
            height: 160,
            saved_png_path: Some(png0.clone()),
            edited: false,
            issue_pixel_count: Some(0),
        };
        save_lightweight_project(&mrp0, &stale_meta, &top, &GrayImage::new(128, 160), None)
            .unwrap();

        // Reproduce the exact real-app startup race + multi-page queueing:
        // 1) capabilities starts empty before background probe completes;
        // 2) open_editor_row_if_remade(0) spawns editor-render-worker while capabilities is empty;
        // 3) CapabilitiesProbed arrives later;
        // 4) user clicks "重嵌当前页" on page 0, immediately switches to page 1 and clicks again -> queued!
        st.runtime.capabilities = CapabilityRegistry::default();
        st.selected_row = Some(0);
        st.open_editor_row_if_remade(0);
        let wait_open = std::time::Instant::now();
        while wait_open.elapsed() < std::time::Duration::from_secs(15) {
            st.poll_events();
            if !st.preview_loading && st.preview.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(st.preview.is_some(), "initial .mrp load failed: {:?}", st.error_message);
        assert!(st.error_message.is_none());

        let probed = probe_capabilities_with_manager(&st.runtime.session_manager, None, false, false);
        let _ = st
            .runtime
            .event_tx
            .send(WorkerEvent::CapabilitiesProbed(probed));
        st.poll_events();

        // Start remake on page 0, then immediately navigate to page 1 and enqueue page 1 while page 0 runs.
        assert!(st.can_remake_current_editor_page());
        st.remake_current_editor_page();
        assert_eq!(st.editor_remake_active_row, Some(0));

        st.editor_navigate_to(1, false);
        assert!(st.can_remake_current_editor_page());
        st.remake_current_editor_page();
        assert_eq!(st.editor_remake_queue.front().copied(), Some(1));
        // Clicking page 1 again while queued must be ignored (no duplicates).
        assert!(!st.can_remake_current_editor_page());
        assert_eq!(st.editor_remake_pending_count(), 2);

        let wait_remake = std::time::Instant::now();
        while wait_remake.elapsed() < std::time::Duration::from_secs(180) {
            st.poll_events();
            if !st.has_active_editor_remake() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        let err = st.error_message.clone();
        let status = st.status_message.clone();
        let files_ok = png0.is_file() && mrp0.is_file() && png1.is_file() && mrp1.is_file();
        let rows_saved = st.editor_saved_rows.contains(&0) && st.editor_saved_rows.contains(&1);
        let active_swapped = st
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| e.row_idx == 1);
        let _ = fs::remove_dir_all(&dir);

        assert!(
            err.is_none(),
            "queued remake_current_editor_page failed! error={err:?}, status={status}"
        );
        assert!(!st.has_active_editor_remake());
        assert!(files_ok && rows_saved, "both queued pages must persist .png and .mrp");
        assert!(active_swapped, "currently viewed page 1 should hot-swap preview on finish");
    }

    #[test]
    fn test_idle_editor_remake_worker_released_on_tab_switch_close_and_drain() {
        let mut st = make_test_state();
        let (tx_render1, _rx_render1) = flume::unbounded();
        let (tx_remake1, _rx_remake1) = flume::unbounded();
        st.runtime.editor_worker_tx = Some(tx_render1);
        st.runtime.editor_worker_cfg_key = Some("render-cfg".to_string());
        st.runtime.editor_remake_tx = Some(tx_remake1);
        st.runtime.editor_remake_cfg_key = Some("remake-cfg".to_string());

        // Active remake preserves editor_remake_tx across switch_tab and close_editor.
        st.active_tab = ActiveTab::Editor;
        st.editor_remake_active_row = Some(0);
        st.switch_tab(ActiveTab::Remake);
        assert!(st.runtime.editor_worker_tx.is_none());
        assert!(st.runtime.editor_worker_cfg_key.is_none());
        assert!(st.runtime.editor_remake_tx.is_some());
        assert!(st.runtime.editor_remake_cfg_key.is_some());

        let (tx_render2, _rx_render2) = flume::unbounded();
        st.runtime.editor_worker_tx = Some(tx_render2);
        st.runtime.editor_worker_cfg_key = Some("render-cfg".to_string());
        st.close_editor();
        assert!(st.runtime.editor_worker_tx.is_none());
        assert!(st.runtime.editor_remake_tx.is_some());

        // When the last remake finishes while active_tab != Editor, editor_remake_tx is released.
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorRemakePageFinished {
            gen: st.editor_remake_gen,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            issue_pixel_count: 0,
            data: None,
            result: Ok(()),
        });
        assert!(st.poll_channels());
        assert!(!st.has_active_editor_remake());
        assert!(st.runtime.editor_remake_tx.is_none());
        assert!(st.runtime.editor_remake_cfg_key.is_none());

        // Idle editor_remake_tx is released immediately on switch_tab and close_editor.
        let (tx_render3, _rx_render3) = flume::unbounded();
        let (tx_remake2, _rx_remake2) = flume::unbounded();
        st.runtime.editor_worker_tx = Some(tx_render3);
        st.runtime.editor_worker_cfg_key = Some("render-cfg".to_string());
        st.runtime.editor_remake_tx = Some(tx_remake2);
        st.runtime.editor_remake_cfg_key = Some("remake-cfg".to_string());
        st.active_tab = ActiveTab::Editor;
        st.switch_tab(ActiveTab::Remake);
        assert!(st.runtime.editor_worker_tx.is_none());
        assert!(st.runtime.editor_remake_tx.is_none());
        assert!(st.runtime.editor_remake_cfg_key.is_none());

        let (tx_render4, _rx_render4) = flume::unbounded();
        let (tx_remake3, _rx_remake3) = flume::unbounded();
        st.runtime.editor_worker_tx = Some(tx_render4);
        st.runtime.editor_worker_cfg_key = Some("render-cfg".to_string());
        st.runtime.editor_remake_tx = Some(tx_remake3);
        st.runtime.editor_remake_cfg_key = Some("remake-cfg".to_string());
        st.close_editor();
        assert!(st.runtime.editor_worker_tx.is_none());
        assert!(st.runtime.editor_remake_tx.is_none());
        assert!(st.runtime.editor_remake_cfg_key.is_none());
    }

    #[test]
    fn test_editor_remake_hot_swap_bumps_preview_seq_against_stale_preview() {
        let mut st = make_test_state();
        let mk_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let raw_page = mk_page("raw", "01");
        st.match_items.push(MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(mk_page("cand", "01")),
            similarity: Some(0.95),
            source: MatchSource::Auto,
            decision: None,
        });
        st.selected_row = Some(0);
        st.preview_seq = 5;
        st.latest_preview_seq.store(5, Ordering::Relaxed);

        let mk_preview = |title: &str| PreviewData {
            title: title.to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 4,
            height: 4,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(
                EditorSession::new(
                    0,
                    raw_page.clone(),
                    None,
                    RgbImage::new(4, 4),
                    RgbImage::new(4, 4),
                    None,
                    None,
                    None,
                )
                .expect("matching dimensions should succeed"),
            ),
        };

        let _ = st.runtime.event_tx.send(WorkerEvent::EditorRemakePageFinished {
            gen: st.editor_remake_gen,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            issue_pixel_count: 0,
            data: Some(mk_preview("remade")),
            result: Ok(()),
        });
        assert!(st.poll_channels());
        assert_eq!(st.preview.as_ref().map(|p| p.title.as_str()), Some("remade"));
        assert_eq!(st.preview_seq, 6);
        assert_eq!(st.latest_preview_seq.load(Ordering::Relaxed), 6);

        // A late PreviewFinished carrying the pre-remake seq must be ignored.
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 5,
            data: mk_preview("stale_mrp"),
        });
        let _ = st.poll_channels();
        assert_eq!(st.preview.as_ref().map(|p| p.title.as_str()), Some("remade"));
    }

    #[test]
    fn test_retry_failed_pages_blocked_while_editor_remake_active() {
        let mut st = make_test_state();
        let raw_dir = std::env::temp_dir();
        st.config.match_to_dir = raw_dir.clone();
        let mk_page = |root: &str, name: &str| PageRef {
            path: raw_dir.join(format!("{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let raw_page = mk_page("raw", "01");
        let cand_page = mk_page("cand", "01");
        st.match_items.push(MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(cand_page.clone()),
            similarity: Some(0.95),
            source: MatchSource::Auto,
            decision: None,
        });
        let page_plan = PagePlan {
            raw: PageRecord::from_page_ref(&raw_page, "raw", raw_page.relative_path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &cand_page,
                "cand",
                cand_page.relative_path.clone(),
                None,
            )),
            decision: None,
            no_mask: false,
        };
        let plan = st.freeze_job_plan("batch", vec![page_plan]).unwrap();
        let pid = page_id_from_ref(&raw_page);
        st.last_job_plan = Some(plan);
        st.page_outcomes.insert(
            0,
            PageOutcome {
                page_id: pid,
                status: PageOutcomeStatus::Failed,
                output_paths: Vec::new(),
                error_code: None,
                message: Some("boom".to_string()),
                retryable: true,
                elapsed_ms: 10,
            },
        );
        st.editor_remake_active_row = Some(0);

        st.retry_failed_pages(false);

        assert!(!st.run_state.is_running);
        assert_eq!(
            st.error_message.as_deref(),
            Some("编辑页单页重嵌队列进行中，请等待完成后再启动批量重嵌")
        );
        assert_eq!(
            st.status_message,
            "错误：编辑页单页重嵌队列进行中，请等待完成后再启动批量重嵌"
        );
    }

    #[test]
    fn test_clear_preview_loading_state_across_editor_transitions() {
        let mut st = make_test_state();
        let mk_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("nonexistent/{root}_{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let raw_page = mk_page("raw", "01");
        st.match_items.push(MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(mk_page("cand", "01")),
            similarity: Some(0.95),
            source: MatchSource::Auto,
            decision: None,
        });

        // 1. open_editor_row_if_remade (!has_mrp) clears preview_loading & run_state.is_running.
        st.preview_loading = true;
        st.run_state.is_running = true;
        st.preview_owns_running = true;
        st.open_editor_row_if_remade(0);
        assert!(!st.preview_loading);
        assert!(!st.run_state.is_running);

        // 2. close_editor clears preview_loading & run_state.is_running.
        st.preview_loading = true;
        st.run_state.is_running = true;
        st.preview_owns_running = true;
        st.close_editor();
        assert!(!st.preview_loading);
        assert!(!st.run_state.is_running);

        // 3. EditorRemakePageFinished hot-swap clears preview_loading & run_state.is_running.
        st.selected_row = Some(0);
        st.preview_loading = true;
        st.run_state.is_running = true;
        st.preview_owns_running = true;
        let session = EditorSession::new(
            0,
            raw_page,
            None,
            RgbImage::new(4, 4),
            RgbImage::new(4, 4),
            None,
            None,
            None,
        )
        .unwrap();
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorRemakePageFinished {
            gen: st.editor_remake_gen,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            issue_pixel_count: 0,
            data: Some(PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 4,
                height: 4,
                warning: None,
                elapsed_ms: 1,
                page_reports: Vec::new(),
                editor: Some(session),
            }),
            result: Ok(()),
        });
        assert!(st.poll_channels());
        assert!(!st.preview_loading);
        assert!(!st.run_state.is_running);

        // 4. Match job running (preview_loading == false) must NOT be cleared by close_editor or !has_mrp.
        st.preview_loading = false;
        st.run_state.is_running = true;
        st.open_editor_row_if_remade(0);
        assert!(st.run_state.is_running);
        st.close_editor();
        assert!(st.run_state.is_running);
    }

    #[test]
    fn test_handle_reused_page_ignores_failed_entry_with_empty_output_paths() {
        let mut st = make_test_state();
        let tmp = std::env::temp_dir().join(format!(
            "reused-failed-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        st.config.match_to_dir = tmp.clone();

        let raw_page = PageRef {
            path: tmp.join("01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let page_plan = PagePlan {
            raw: PageRecord::from_page_ref(&raw_page, "raw", raw_page.relative_path.clone(), None),
            matched: None,
            decision: None,
            no_mask: false,
        };
        let page_id = page_plan.raw.page_id();
        let plan = st.freeze_job_plan("batch", vec![page_plan.clone()]).unwrap();
        let mut persisted = PersistedJobRecord::from_plan(&plan);
        persisted.upsert_page(PersistedPageEntry {
            page_id: page_id.clone(),
            input_fingerprint: Some("fp".to_string()),
            outcome: PageOutcome {
                page_id: page_id.clone(),
                status: PageOutcomeStatus::Failed,
                output_paths: Vec::new(),
                error_code: Some(ErrorCode::Io),
                message: Some("prior failure".to_string()),
                retryable: true,
                elapsed_ms: 1,
            },
            output_paths: Vec::new(),
            reports_json: None,
        });
        let ctx = super::batch_jobs::WriterContext {
            job_id: 1,
            total: 1,
            start: Instant::now(),
            ext: "png",
            cfg: st.config.clone(),
            plan,
            persisted_path: tmp.join(".manga_batch_state.json"),
            persisted,
            cancel: Arc::new(AtomicBool::new(false)),
            event_tx: st.runtime.event_tx.clone(),
        };
        let mut outcomes = Vec::new();
        let mut results = Vec::new();

        super::batch_jobs::handle_reused_page(
            &ctx,
            0,
            0,
            page_plan,
            page_id,
            &mut outcomes,
            &mut results,
        );

        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, PageOutcomeStatus::Succeeded);
        assert_eq!(outcomes[0].output_paths.len(), 1);
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn test_override_match_row_and_rematch_invalidate_preview_and_drop_stale_prefetch() {
        let mut st = make_test_state();
        let mk_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let raw0 = mk_page("raw", "01");
        let raw1 = mk_page("raw", "02");
        let cand0 = mk_page("cand", "01");
        let cand1 = mk_page("cand", "02");
        st.raw_pages = vec![raw0.clone(), raw1.clone()];
        st.candidate_pages = vec![cand0.clone(), cand1.clone()];
        st.match_items = vec![
            MatchItem {
                raw_page: raw0.clone(),
                match_page: Some(cand0.clone()),
                similarity: Some(0.9),
                source: MatchSource::Auto,
                decision: None,
            },
            MatchItem {
                raw_page: raw1.clone(),
                match_page: None,
                similarity: None,
                source: MatchSource::Auto,
                decision: None,
            },
        ];

        let mk_preview = |row_idx: usize, rp: &PageRef, title: &str| PreviewData {
            title: title.to_string(),
            raw_image: Some(crate::thumbs::rgba_to_render_image(image::RgbaImage::new(2, 2))),
            out_image: None,
            mask_image: None,
            width: 2,
            height: 2,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(
                EditorSession::new(
                    row_idx,
                    rp.clone(),
                    None,
                    RgbImage::new(2, 2),
                    RgbImage::new(2, 2),
                    None,
                    None,
                    None,
                )
                .unwrap(),
            ),
        };

        st.preview = Some(mk_preview(0, &raw0, "p0"));
        st.preview_open = true;
        let epoch0 = st.match_epoch;
        let pgen0 = st.editor_prefetch_gen;

        st.override_match_row(0, 1);
        assert!(st.preview.is_none());
        assert!(!st.preview_open);
        assert!(st.editor_prefetch_gen > pgen0);
        st.runtime.pending_drop_images.clear();

        // Stale PreviewPrefetched with old prefetch_gen must be dropped, not cached.
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewPrefetched {
            match_epoch: epoch0,
            prefetch_gen: pgen0,
            row_idx: 1,
            data: mk_preview(1, &raw1, "stale_prefetch"),
        });
        assert!(st.poll_channels());
        assert!(st.editor_prefetch_cache.is_empty());
        assert!(!st.runtime.pending_drop_images.is_empty());
        st.runtime.pending_drop_images.clear();

        // MatchFinished bumps match_epoch, clears preview, and rejects old-epoch prefetches.
        st.preview = Some(mk_preview(0, &raw0, "p0_again"));
        st.preview_open = true;
        let epoch_before_match = st.match_epoch;
        let pgen_before_match = st.editor_prefetch_gen;
        let _ = st.runtime.event_tx.send(WorkerEvent::MatchFinished {
            raw_pages: st.raw_pages.clone(),
            candidate_pages: st.candidate_pages.clone(),
            items: st.match_items.clone(),
            saved_rows: HashSet::new(),
            similarity_matrix: Vec::new(),
            cache_hits: 0,
            cache_total: 0,
            elapsed_ms: 5,
        });
        assert!(st.poll_channels());
        assert!(st.preview.is_none());
        assert!(!st.preview_open);
        assert!(st.match_epoch > epoch_before_match);
        st.runtime.pending_drop_images.clear();

        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewPrefetched {
            match_epoch: epoch_before_match,
            prefetch_gen: pgen_before_match,
            row_idx: 1,
            data: mk_preview(1, &raw1, "stale_epoch_prefetch"),
        });
        assert!(st.poll_channels());
        assert!(st.editor_prefetch_cache.is_empty());
        assert!(!st.runtime.pending_drop_images.is_empty());
    }

    #[test]
    fn test_editor_page_saved_error_restores_dirty_and_stale_epoch_ignored() {
        let mut st = make_test_state();
        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let mut session = EditorSession::new(
            0,
            raw_page,
            None,
            RgbImage::new(8, 8),
            RgbImage::new(8, 8),
            None,
            None,
            None,
        )
        .unwrap();
        let _ = session.begin_stroke(BrushStrokeMode::RevealTop, 2.0, 2.0, 4, 1.0, false);
        let _ = session.end_stroke(false, false);
        session.mark_saved();
        assert!(!session.dirty);

        st.preview = Some(PreviewData {
            title: "01".to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 8,
            height: 8,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(session),
        });
        st.match_epoch = 3;
        st.editor_save_in_flight = 1;

        let _ = st.runtime.event_tx.send(WorkerEvent::EditorPageSaved {
            save_seq: 1,
            match_epoch: 3,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            mrp_path: PathBuf::from("01.mrp"),
            issue_pixel_count: 10,
            result: Err("disk full".to_string()),
        });
        assert!(st.poll_channels());
        assert_eq!(st.editor_save_in_flight, 0);
        let ed = st.preview.as_mut().unwrap().editor.as_mut().unwrap();
        assert!(ed.dirty);
        // Even an undo back to the pre-save stroke must remain dirty until a save succeeds.
        assert!(ed.undo(false, false).0);
        assert!(ed.dirty);

        // Stale match_epoch must NOT pollute editor_issue_pixels or editor_last_saved_path.
        st.editor_save_in_flight = 1;
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorPageSaved {
            save_seq: 1,
            match_epoch: 2,
            row_idx: 0,
            png_path: PathBuf::from("stale.png"),
            mrp_path: PathBuf::from("stale.mrp"),
            issue_pixel_count: 999,
            result: Ok(()),
        });
        assert!(st.poll_channels());
        assert_eq!(st.editor_save_in_flight, 0);
        assert_ne!(st.editor_issue_pixels.get(&0), Some(&999));
        assert_ne!(
            st.editor_last_saved_path.as_deref(),
            Some(Path::new("stale.png"))
        );
    }

    #[test]
    fn test_run_batch_job_blocked_while_editor_save_in_flight() {
        let mut st = make_test_state();
        let mk_page = |root: &str, name: &str| PageRef {
            path: PathBuf::from(format!("{root}/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        st.match_items.push(MatchItem {
            raw_page: mk_page("raw", "01"),
            match_page: Some(mk_page("cand", "01")),
            similarity: Some(0.9),
            source: MatchSource::Auto,
            decision: None,
        });
        st.editor_save_in_flight = 1;

        st.run_batch_job(false);

        assert!(!st.run_state.is_running);
        assert_eq!(
            st.error_message.as_deref(),
            Some("仍有编辑页后台保存进行中，请等待保存完成后再启动批量重嵌")
        );
    }

    #[test]
    fn test_editor_queue_loaded_invalidated_by_run_match_job() {
        let mut st = make_test_state();
        st.config.match_to_dir = PathBuf::from("nonexistent_raw_dir_for_queue_race");
        st.config.match_from_dir = PathBuf::from("nonexistent_cand_dir_for_queue_race");
        st.editor_queue_loading = true;
        st.editor_queue_load_seq = 1;
        let stale_seq = st.editor_queue_load_seq;

        st.run_match_job();
        assert!(st.run_state.is_running);
        assert!(!st.editor_queue_loading);
        assert!(st.editor_queue_load_seq > stale_seq);

        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let item = MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(raw_page.clone()),
            similarity: Some(0.9),
            source: MatchSource::Auto,
            decision: None,
        };
        // Even a stale load_seq or an event arriving while run_state.is_running must be ignored.
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorQueueLoaded {
            load_seq: stale_seq,
            raw_pages: vec![raw_page.clone()],
            candidate_pages: vec![raw_page.clone()],
            items: vec![item.clone()],
            saved_rows: HashSet::from([0]),
            excluded: HashSet::new(),
        });
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorQueueLoaded {
            load_seq: st.editor_queue_load_seq,
            raw_pages: vec![raw_page.clone()],
            candidate_pages: vec![raw_page],
            items: vec![item],
            saved_rows: HashSet::from([0]),
            excluded: HashSet::new(),
        });
        let _ = st.poll_channels();
        assert!(st.match_items.is_empty());
    }

    #[test]
    fn test_preview_and_remake_finished_ensure_top_and_lazy_issue_overlay() {
        let mut st = make_test_state();
        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        st.match_items.push(MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(raw_page.clone()),
            similarity: Some(0.9),
            source: MatchSource::Auto,
            decision: None,
        });
        st.selected_row = Some(0);

        let mk_session = || {
            let base = RgbImage::from_pixel(8, 8, image::Rgb([255, 255, 255]));
            let top = RgbImage::from_pixel(8, 8, image::Rgb([0, 0, 0]));
            let mask = GrayImage::from_pixel(8, 8, Luma([0]));
            let review_text = GrayImage::from_pixel(8, 8, Luma([255]));
            EditorSession::new(
                0,
                raw_page.clone(),
                None,
                base,
                top,
                Some(mask),
                Some(review_text),
                None,
            )
            .unwrap()
        };

        // EditorSession::new computes issue_pixel_count lazily without building issue_image.
        let s0 = mk_session();
        assert!(s0.issue_pixel_count > 0);
        assert!(s0.issue_image.is_none());

        // PreviewFinished with show_issue_overlay == false & stage_layer == Output keeps both None.
        st.show_issue_overlay = false;
        st.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        st.preview_seq = 1;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 1,
            data: PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 1,
                page_reports: Vec::new(),
                editor: Some(s0),
            },
        });
        assert!(st.poll_channels());
        let ed0 = st.preview.as_ref().unwrap().editor.as_ref().unwrap();
        assert!(ed0.top_image.is_none());
        assert!(ed0.issue_image.is_none());

        // PreviewFinished with stage_layer == Top & show_issue_overlay == true builds both.
        st.show_issue_overlay = true;
        st.editor_stage_layer = crate::editor::EditorStageLayer::Top;
        st.preview_seq = 2;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 2,
            data: PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 1,
                page_reports: Vec::new(),
                editor: Some(mk_session()),
            },
        });
        assert!(st.poll_channels());
        let ed1 = st.preview.as_ref().unwrap().editor.as_ref().unwrap();
        assert!(ed1.top_image.is_some());
        assert!(ed1.issue_image.is_some());

        // EditorRemakePageFinished also builds top_image and issue_image when flags are active.
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorRemakePageFinished {
            gen: st.editor_remake_gen,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            issue_pixel_count: 64,
            data: Some(PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 1,
                page_reports: Vec::new(),
                editor: Some(mk_session()),
            }),
            result: Ok(()),
        });
        assert!(st.poll_channels());
        let ed2 = st.preview.as_ref().unwrap().editor.as_ref().unwrap();
        assert!(ed2.top_image.is_some());
        assert!(ed2.issue_image.is_some());
    }

    #[test]
    fn test_preview_owns_running_protects_non_batch_job() {
        let mut st = make_test_state();
        // Simulate a non-batch job (e.g. match/rename) owning run_state.is_running.
        st.run_state.is_running = true;
        st.preview_loading = true;
        st.preview_owns_running = false;
        st.clear_preview_loading_state();
        assert!(!st.preview_loading);
        assert!(st.run_state.is_running);

        // PreviewFinished must not clear is_running when preview_owns_running is false.
        st.preview_seq = 1;
        st.preview_loading = true;
        st.preview_owns_running = false;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq: 1,
            data: PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 5,
                page_reports: Vec::new(),
                editor: None,
            },
        });
        assert!(st.poll_channels());
        assert!(st.run_state.is_running);

        // Preview JobError must also preserve is_running when preview_owns_running is false.
        st.preview_seq = 2;
        st.preview_loading = true;
        st.preview_owns_running = false;
        let _ = st.runtime.event_tx.send(WorkerEvent::JobError {
            job_id: None,
            preview_seq: Some(2),
            message: "preview err".to_string(),
            fatal: false,
        });
        assert!(st.poll_channels());
        assert!(st.run_state.is_running);

        // When preview owns is_running, clear_preview_loading_state resets it cleanly.
        st.preview_loading = true;
        st.preview_owns_running = true;
        st.clear_preview_loading_state();
        assert!(!st.run_state.is_running);
        assert!(!st.preview_owns_running);
    }

    #[test]
    fn test_editor_save_and_remake_mutual_exclusion_and_resume() {
        let mut st = make_test_state();
        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        st.config.match_to_dir = PathBuf::from("raw");
        st.match_items.push(MatchItem {
            raw_page: raw_page.clone(),
            match_page: Some(raw_page.clone()),
            similarity: Some(0.9),
            source: MatchSource::Auto,
            decision: None,
        });
        let session = EditorSession::new(
            0,
            raw_page.clone(),
            Some(raw_page.clone()),
            RgbImage::new(8, 8),
            RgbImage::new(8, 8),
            None,
            None,
            None,
        )
        .unwrap();
        st.preview = Some(PreviewData {
            title: "01".to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 8,
            height: 8,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(session),
        });

        // Active or queued remake blocks manual save.
        st.editor_remake_active_row = Some(0);
        assert!(st.save_current_editor_page_async().is_err());
        st.editor_remake_active_row = None;
        st.editor_remake_queue.push_back(0);
        assert!(st.save_current_editor_page_async().is_err());

        // Pending save defers dispatch_next_editor_remake until cleared.
        let mrp_path = resolve_existing_project_path(&st.config.match_to_dir, &raw_page);
        st.runtime.editor_pending_saves.lock().unwrap().insert(
            mrp_path.clone(),
            PendingSaveSnapshot {
                save_seq: 1,
                save_failed: false,
                meta: ProjectMeta {
                    version: 1,
                    raw_path: raw_page.path.clone(),
                    raw_region: raw_page.region,
                    top_path: None,
                    width: 8,
                    height: 8,
                    saved_png_path: None,
                    edited: true,
                    issue_pixel_count: Some(0),
                },
                base: Arc::new(RgbImage::new(8, 8)),
                top: Arc::new(RgbImage::new(8, 8)),
                mask: GrayImage::new(8, 8),
                review_text: None,
            },
        );
        st.dispatch_next_editor_remake();
        assert_eq!(st.editor_remake_active_row, None);
        assert_eq!(st.editor_remake_queue.front().copied(), Some(0));

        // Once pending save finishes and EditorPageSaved arrives, queued remake resumes.
        let (remake_tx, remake_rx) = flume::unbounded::<EditorRemakeRequest>();
        st.runtime.editor_remake_tx = Some(remake_tx);
        let cfg_v2 = ConfigV2::from_legacy(&st.config);
        st.runtime.editor_remake_cfg_key = Some(format!("{cfg_v2:?}:{}", st.blank_patch()));
        st.runtime.editor_pending_saves.lock().unwrap().remove(&mrp_path);
        st.editor_save_in_flight = 1;
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorPageSaved {
            save_seq: 1,
            match_epoch: st.match_epoch,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            mrp_path,
            issue_pixel_count: 0,
            result: Ok(()),
        });
        assert!(st.poll_channels());
        assert_eq!(st.editor_remake_active_row, Some(0));
        assert!(remake_rx.try_recv().is_ok());
    }

    #[test]
    fn test_batch_page_finished_evicts_prefetch_and_clean_preview() {
        let mut st = make_test_state();
        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let mk_preview = |dirty: bool| {
            let mut session = EditorSession::new(
                0,
                raw_page.clone(),
                None,
                RgbImage::new(8, 8),
                RgbImage::new(8, 8),
                None,
                None,
                None,
            )
            .unwrap();
            session.dirty = dirty;
            PreviewData {
                title: "01".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 1,
                page_reports: Vec::new(),
                editor: Some(session),
            }
        };
        st.active_job_id = 42;
        st.active_tab = ActiveTab::Remake;
        st.editor_prefetch_gen = 5;
        st.editor_prefetch_cache.push_back((0, mk_preview(false)));
        st.preview = Some(mk_preview(false));
        st.preview_open = true;

        let outcome = PageOutcome {
            page_id: page_id_from_ref(&raw_page),
            status: PageOutcomeStatus::Succeeded,
            output_paths: Vec::new(),
            error_code: None,
            message: None,
            retryable: false,
            elapsed_ms: 10,
        };
        let _ = st.runtime.event_tx.send(WorkerEvent::BatchPageFinished {
            job_id: 42,
            row_idx: 0,
            outcome: outcome.clone(),
            reports: Vec::new(),
            mrp_saved: true,
            issue_pixel_count: Some(0),
        });
        assert!(st.poll_channels());
        assert_eq!(st.editor_prefetch_gen, 6);
        assert!(st.editor_prefetch_cache.is_empty());
        assert!(st.preview.is_none());

        // Dirty current preview must NOT be discarded by BatchPageFinished.
        st.preview = Some(mk_preview(true));
        let _ = st.runtime.event_tx.send(WorkerEvent::BatchPageFinished {
            job_id: 42,
            row_idx: 0,
            outcome,
            reports: Vec::new(),
            mrp_saved: true,
            issue_pixel_count: Some(0),
        });
        assert!(st.poll_channels());
        assert!(st.preview.is_some());
    }

    #[test]
    fn test_editor_page_saved_seq_ordering_and_failed_pending_snapshot() {
        let mut st = make_test_state();
        let raw_page = PageRef {
            path: PathBuf::from("raw/01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let mut session = EditorSession::new(
            0,
            raw_page.clone(),
            None,
            RgbImage::new(8, 8),
            RgbImage::new(8, 8),
            None,
            None,
            None,
        )
        .unwrap();
        session.last_save_seq = 5;
        session.dirty = false;
        st.preview = Some(PreviewData {
            title: "01".to_string(),
            raw_image: None,
            out_image: None,
            mask_image: None,
            width: 8,
            height: 8,
            warning: None,
            elapsed_ms: 1,
            page_reports: Vec::new(),
            editor: Some(session),
        });
        st.match_epoch = 2;
        st.editor_saved_rows.insert(0);
        let missing_mrp = PathBuf::from("nonexistent_test_01.mrp");
        st.runtime.editor_pending_saves.lock().unwrap().insert(
            missing_mrp.clone(),
            PendingSaveSnapshot {
                save_seq: 5,
                save_failed: true,
                meta: ProjectMeta {
                    version: 1,
                    raw_path: raw_page.path.clone(),
                    raw_region: raw_page.region,
                    top_path: None,
                    width: 8,
                    height: 8,
                    saved_png_path: None,
                    edited: true,
                    issue_pixel_count: Some(0),
                },
                base: Arc::new(RgbImage::new(8, 8)),
                top: Arc::new(RgbImage::new(8, 8)),
                mask: GrayImage::new(8, 8),
                review_text: None,
            },
        );

        // Older save_seq (3 < 5) error must NOT dirty the newer saved session,
        // while missing mrp_path is removed from editor_saved_rows.
        st.editor_save_in_flight = 1;
        let _ = st.runtime.event_tx.send(WorkerEvent::EditorPageSaved {
            save_seq: 3,
            match_epoch: 2,
            row_idx: 0,
            png_path: PathBuf::from("01.png"),
            mrp_path: missing_mrp.clone(),
            issue_pixel_count: 0,
            result: Err("old write err".to_string()),
        });
        assert!(st.poll_channels());
        assert!(!st.preview.as_ref().unwrap().editor.as_ref().unwrap().dirty);
        assert!(!st.editor_saved_rows.contains(&0));
        // Failed pending snapshot stays in map until folder changes.
        assert!(st
            .runtime
            .editor_pending_saves
            .lock()
            .unwrap()
            .get(&missing_mrp)
            .is_some_and(|s| s.save_failed));
        st.change_folder(PathBuf::from("other_raw"), true);
        assert!(st.runtime.editor_pending_saves.lock().unwrap().is_empty());
    }

    #[test]
    fn test_failed_pending_save_snapshot_does_not_block_or_deadlock_editor_remake() {
        let mut st = make_test_state();
        st.runtime.capabilities = CapabilityRegistry::default();
        st.config.match_to_dir = PathBuf::from("raw");
        let mk_page = |name: &str| PageRef {
            path: PathBuf::from(format!("raw/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let p0 = mk_page("01");
        let p1 = mk_page("02");
        st.match_items.push(MatchItem {
            raw_page: p0.clone(),
            match_page: Some(p0.clone()),
            similarity: Some(0.95),
            source: MatchSource::Auto,
            decision: None,
        });
        st.match_items.push(MatchItem {
            raw_page: p1.clone(),
            match_page: Some(p1.clone()),
            similarity: Some(0.95),
            source: MatchSource::Auto,
            decision: None,
        });
        let (remake_tx, remake_rx) = flume::unbounded::<EditorRemakeRequest>();
        st.runtime.editor_remake_tx = Some(remake_tx);
        let cfg_v2 = ConfigV2::from_legacy(&st.config);
        st.runtime.editor_remake_cfg_key = Some(format!("{cfg_v2:?}:{}", st.blank_patch()));

        let mk_snap = |raw_page: &PageRef, save_seq: u64, save_failed: bool| PendingSaveSnapshot {
            save_seq,
            save_failed,
            meta: ProjectMeta {
                version: 1,
                raw_path: raw_page.path.clone(),
                raw_region: raw_page.region,
                top_path: None,
                width: 8,
                height: 8,
                saved_png_path: None,
                edited: true,
                issue_pixel_count: Some(0),
            },
            base: Arc::new(RgbImage::new(8, 8)),
            top: Arc::new(RgbImage::new(8, 8)),
            mask: GrayImage::new(8, 8),
            review_text: None,
        };

        // 1. A failed snapshot (save_failed == true) must NOT block remake_current_editor_page.
        let mrp0 = resolve_existing_project_path(&st.config.match_to_dir, &p0);
        st.editor_save_seq = 4;
        st.runtime
            .editor_pending_saves
            .lock()
            .unwrap()
            .insert(mrp0.clone(), mk_snap(&p0, 4, true));
        st.selected_row = Some(0);
        st.remake_current_editor_page();
        assert_eq!(st.editor_remake_active_row, Some(0));
        assert!(st.error_message.is_none());
        let req0 = remake_rx.try_recv().expect("row 0 remake must dispatch");
        assert_eq!(req0.row_idx, 0);
        assert!(req0.max_save_seq >= 4);

        // 2. A failed snapshot on a queued row must NOT deadlock dispatch_next_editor_remake.
        let mrp1 = resolve_existing_project_path(&st.config.match_to_dir, &p1);
        st.runtime
            .editor_pending_saves
            .lock()
            .unwrap()
            .insert(mrp1, mk_snap(&p1, 5, true));
        st.editor_save_seq = 5;
        st.editor_remake_active_row = None;
        st.editor_remake_queue.push_back(1);
        st.dispatch_next_editor_remake();
        assert_eq!(st.editor_remake_active_row, Some(1));
        assert!(st.editor_remake_queue.is_empty());
        let req1 = remake_rx.try_recv().expect("row 1 queued remake must dispatch");
        assert_eq!(req1.row_idx, 1);
        assert!(req1.max_save_seq >= 5);

        // 3. An in-flight snapshot (save_failed == false) still blocks remake_current_editor_page.
        st.editor_remake_active_row = None;
        st.runtime
            .editor_pending_saves
            .lock()
            .unwrap()
            .insert(mrp0, mk_snap(&p0, 6, false));
        st.selected_row = Some(0);
        st.remake_current_editor_page();
        assert_eq!(st.editor_remake_active_row, None);
        assert!(st.error_message.is_some());
        assert!(remake_rx.try_recv().is_err());
    }

    #[test]
    fn test_consecutive_previews_during_non_batch_job_preserve_running_state() {
        let mut st = make_test_state();
        st.runtime.capabilities = CapabilityRegistry::default();
        st.config.match_to_dir = PathBuf::from("raw");
        let mk_page = |name: &str| PageRef {
            path: PathBuf::from(format!("raw/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        for (idx, name) in ["01", "02"].iter().enumerate() {
            let p = mk_page(name);
            st.match_items.push(MatchItem {
                raw_page: p.clone(),
                match_page: Some(p),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            });
            st.editor_saved_rows.insert(idx);
        }
        let (worker_tx, worker_rx) = flume::unbounded();
        st.runtime.editor_worker_tx = Some(worker_tx);
        let cfg_v2 = ConfigV2::from_legacy(&st.config);
        st.runtime.editor_worker_cfg_key = Some(format!("{cfg_v2:?}:{}", st.blank_patch()));

        // Simulate a non-batch job (e.g. match/rename) running.
        st.batch_lifecycle = BatchLifecycleState::Idle;
        st.run_state.is_running = true;
        st.preview_owns_running = false;
        st.selected_row = Some(0);

        // Trigger two consecutive .mrp preview loads while the non-batch job is active.
        st.open_editor_row_if_remade(0);
        assert!(st.preview_loading);
        assert!(!st.preview_owns_running);
        assert!(st.run_state.is_running);
        assert!(st.has_non_preview_running_job());
        assert!(!st.can_remake_current_editor_page());

        st.open_editor_row_if_remade(1);
        assert!(st.preview_loading);
        assert!(!st.preview_owns_running);
        assert!(st.run_state.is_running);
        assert!(st.has_non_preview_running_job());
        assert!(!st.can_remake_current_editor_page());
        assert!(worker_rx.try_recv().is_ok());
        assert!(worker_rx.try_recv().is_ok());

        // editor_navigate_to must remain blocked while the non-batch job owns is_running.
        st.editor_navigate_to(1, false);
        assert_eq!(st.selected_row, Some(0));

        // Preview completion must not clear run_state.is_running.
        let seq = st.preview_seq;
        let _ = st.runtime.event_tx.send(WorkerEvent::PreviewFinished {
            seq,
            data: PreviewData {
                title: "02".to_string(),
                raw_image: None,
                out_image: None,
                mask_image: None,
                width: 8,
                height: 8,
                warning: None,
                elapsed_ms: 3,
                page_reports: Vec::new(),
                editor: None,
            },
        });
        assert!(st.poll_channels());
        assert!(!st.preview_loading);
        assert!(!st.preview_owns_running);
        assert!(st.run_state.is_running);
        assert!(st.has_non_preview_running_job());
        assert!(!st.can_remake_current_editor_page());
    }

    #[test]
    fn test_batch_page_finished_clears_failed_pending_save_snapshot_only() {
        let mut st = make_test_state();
        st.config.match_to_dir = PathBuf::from("raw");
        st.active_job_id = 77;
        let mk_page = |name: &str| PageRef {
            path: PathBuf::from(format!("raw/{name}.png")),
            region: CropRegion::Full,
            display_name: name.to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from(format!("{name}.png")),
            content_fingerprint: None,
        };
        let p0 = mk_page("01");
        let p1 = mk_page("02");
        for p in [&p0, &p1] {
            st.match_items.push(MatchItem {
                raw_page: p.clone(),
                match_page: Some(p.clone()),
                similarity: Some(0.95),
                source: MatchSource::Auto,
                decision: None,
            });
        }
        let mk_snap = |page: &PageRef, save_seq: u64, save_failed: bool| PendingSaveSnapshot {
            save_seq,
            save_failed,
            meta: ProjectMeta {
                version: 1,
                raw_path: page.path.clone(),
                raw_region: page.region,
                top_path: None,
                width: 8,
                height: 8,
                saved_png_path: None,
                edited: true,
                issue_pixel_count: Some(0),
            },
            base: Arc::new(RgbImage::new(8, 8)),
            top: Arc::new(RgbImage::new(8, 8)),
            mask: GrayImage::new(8, 8),
            review_text: None,
        };

        let mrp0 = resolve_existing_project_path(&st.config.match_to_dir, &p0);
        let mrp1 = resolve_existing_project_path(&st.config.match_to_dir, &p1);
        {
            let mut pending = st.runtime.editor_pending_saves.lock().unwrap();
            pending.insert(mrp0.clone(), mk_snap(&p0, 1, true));
            pending.insert(mrp1.clone(), mk_snap(&p1, 2, false));
        }

        let mk_outcome = |page: &PageRef| PageOutcome {
            page_id: page_id_from_ref(page),
            status: PageOutcomeStatus::Succeeded,
            output_paths: Vec::new(),
            error_code: None,
            message: None,
            retryable: false,
            elapsed_ms: 10,
        };
        let _ = st.runtime.event_tx.send(WorkerEvent::BatchPageFinished {
            job_id: 77,
            row_idx: 0,
            outcome: mk_outcome(&p0),
            reports: Vec::new(),
            mrp_saved: true,
            issue_pixel_count: Some(0),
        });
        let _ = st.runtime.event_tx.send(WorkerEvent::BatchPageFinished {
            job_id: 77,
            row_idx: 1,
            outcome: mk_outcome(&p1),
            reports: Vec::new(),
            mrp_saved: true,
            issue_pixel_count: Some(0),
        });
        assert!(st.poll_channels());

        let pending = st.runtime.editor_pending_saves.lock().unwrap();
        assert!(
            !pending.contains_key(&mrp0),
            "failed snapshot for batch-saved page must be evicted"
        );
        assert!(
            pending.get(&mrp1).is_some_and(|s| !s.save_failed),
            "in-flight non-failed save snapshot must not be evicted"
        );
    }
