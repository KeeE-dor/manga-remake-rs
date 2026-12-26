use manga_core::adapters::export::{ImageExporter, NativePsdExporter};
use manga_core::adapters::onnx::{verify_weight, SessionManager};
use manga_core::bootstrap::probe_capabilities_with_manager;
use manga_core::config::RemakeConfig;
use manga_core::domain::{ids, ConfigV2, ConflictPolicy, PagePlan, PageRecord};
use manga_core::matcher::{
    assign_matches, compute_similarity_matrix, decisions_to_match_items, match_by_name,
    match_by_order, AssignmentOptions, AssignmentStrategy, ResNet50FeatureExtractor,
};
use manga_core::ports::{Exporter, FeatureExtractor, OutputPlan, RunContext};
use manga_core::project::{
    load_lightweight_project_layers, save_lightweight_project, ProjectMeta,
};
use manga_core::psd_writer::inspect_psd_bytes;
use manga_core::rename::{execute_rename_pages, RenameItem};
use manga_core::split::{load_page_rgb, scan_pages};
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "Real local manga E2E verification on D:\\manga\\Normal"]
fn e2e_real_manga_all_features() {
    let raw_dir = std::env::var_os("MANGA_E2E_RAW_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"D:\manga\Normal\竜崎さんが俺の前だけでデレるリユウ\2(2)_705e97")
        });
    let top_dir = std::env::var_os("MANGA_E2E_TOP_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"D:\manga\Normal\竜崎さんが俺の前だけでデレるリユウ\第2话_汉化")
        });
    let max_render_pages: usize = std::env::var("MANGA_E2E_MAX_PAGES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    assert!(raw_dir.is_dir(), "raw_dir missing: {}", raw_dir.display());
    assert!(top_dir.is_dir(), "top_dir missing: {}", top_dir.display());

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let models_dir = repo_root.join("models");
    let out_root = repo_root.join("target").join("e2e_real_manga_test");
    if out_root.exists() {
        std::fs::remove_dir_all(&out_root).expect("clean old e2e output dir");
    }
    std::fs::create_dir_all(&out_root).expect("create e2e output dir");

    println!("=== [1/7] 模型完整性与能力探测 ===");
    for name in [
        "matcher_resnet50.onnx",
        "dinov2_vits14.onnx",
        "bubble_unet.onnx",
        "ctd.onnx",
        "xfeat_backbone.onnx",
        "mangajanai_x2.onnx",
        "koharu.safetensors",
        "roma.pt",
    ] {
        let p = models_dir.join(name);
        verify_weight(&p).unwrap_or_else(|e| panic!("verify_weight failed for {name}: {e}"));
    }
    let mgr = SessionManager::new();
    let caps = probe_capabilities_with_manager(&mgr, Some(&models_dir), false, false);
    assert!(caps.is_available(ids::MATCHER_DINOV2), "DINOv2 unavailable");
    assert!(
        caps.is_available(ids::MASK_HYBRID_TEXT_BUBBLE),
        "Hybrid mask unavailable"
    );
    assert!(
        caps.is_available(ids::ALIGN_XFEAT_HOMOGRAPHY),
        "XFeat Homography unavailable"
    );
    println!("模型完整性校验 + CapabilityRegistry 探测全部通过");

    println!("\n=== [2/7] 扫描真实漫画目录 ===");
    // 扫描不递归（避免把 raw_dir/remake 输出目录里的旧图扫进来）
    let raw_pages = scan_pages(&raw_dir, false, true).expect("scan raw");
    let top_pages = scan_pages(&top_dir, false, true).expect("scan top");
    println!(
        "扫描完成: raw={} 页, top={} 页",
        raw_pages.len(),
        top_pages.len()
    );
    assert!(raw_pages.len() >= 10 && top_pages.len() >= 10);

    let sample_len = raw_pages.len().min(max_render_pages.max(10));
    let raw_sub = raw_pages[..sample_len].to_vec();
    let top_sub = top_pages.clone();

    println!("\n=== [3/7] 4 种匹配模式测试（DINOv2 匈牙利 / 贪心一对多 / 按名字 / 按页序） ===");
    let t0 = Instant::now();
    let dinov2_session = caps
        .load_matcher_session(&mgr, ids::MATCHER_DINOV2, Some(&models_dir), false)
        .expect("load dinov2 session");
    let mut extractor = ResNet50FeatureExtractor::new(dinov2_session);
    let ctx = RunContext::default();
    let raw_emb = extractor
        .extract(&raw_sub, &ctx)
        .expect("extract raw embeddings");
    let top_emb = extractor
        .extract(&top_sub, &ctx)
        .expect("extract top embeddings");
    let sim = compute_similarity_matrix(&raw_emb, &top_emb);

    // 3a. Hungarian (1-to-1)
    let hung_decisions = assign_matches(
        &raw_sub,
        &top_sub,
        &sim,
        &AssignmentOptions {
            strategy: AssignmentStrategy::Hungarian,
            threshold: 0.70,
            ..AssignmentOptions::default()
        },
    );
    let hung_items = decisions_to_match_items(&raw_sub, &top_sub, hung_decisions);
    let hung_matched = hung_items.iter().filter(|i| i.match_page.is_some()).count();
    println!(
        "DINOv2 + 匈牙利匹配: {hung_matched}/{} 页 (耗时 {} ms)",
        raw_sub.len(),
        t0.elapsed().as_millis()
    );
    assert!(hung_matched >= 5, "expected >=5/10 matched by DINOv2");

    // 3b. Greedy + multi-row locked to SAME top image (many-to-one)
    let greedy_decisions = assign_matches(
        &raw_sub,
        &top_sub,
        &sim,
        &AssignmentOptions {
            strategy: AssignmentStrategy::Greedy,
            threshold: 0.70,
            locked_assignments: vec![(0, 0), (1, 0)],
            ..AssignmentOptions::default()
        },
    );
    let greedy_items = decisions_to_match_items(&raw_sub, &top_sub, greedy_decisions);
    assert_eq!(
        greedy_items[0].match_page.as_ref().map(|p| &p.path),
        Some(&top_sub[0].path)
    );
    assert_eq!(
        greedy_items[1].match_page.as_ref().map(|p| &p.path),
        Some(&top_sub[0].path)
    );
    println!("贪心一对多 + 多底图锁定同一顶图: PASS");

    // 3c. Match by name (ignore extension)
    let name_items = match_by_name(&raw_sub, &top_sub).expect("match_by_name");
    let name_matched = name_items.iter().filter(|i| i.match_page.is_some()).count();
    println!("按名字匹配（忽略后缀）: {name_matched}/{} 页", raw_sub.len());
    assert!(name_matched >= 5, "expected >=5/10 matched by name");

    // Verify unmatched stays unmatched when candidate missing
    let partial_top = top_sub[..5].to_vec();
    let partial_name_items = match_by_name(&raw_sub, &partial_top).expect("partial match_by_name");
    let partial_unmatched = partial_name_items
        .iter()
        .filter(|i| i.match_page.is_none())
        .count();
    assert!(partial_unmatched >= 5, "unmatched pages must stay unmatched");
    println!("按名字匹配未匹配留空校验: PASS ({partial_unmatched} 未匹配)");

    // 3d. Match by order
    let order_items = match_by_order(&raw_sub, &top_sub[..raw_sub.len()]).expect("match_by_order");
    assert_eq!(order_items.len(), raw_sub.len());
    println!("按页序配对: {}/{} 页 PASS", order_items.len(), raw_sub.len());

    println!("\n=== [4/7] 命名导出（仅导出已配对上层图 + 一对多导出 + 反向按名匹配） ===");
    let rename_out = out_root.join("renamed_out");
    let mut rename_items: Vec<RenameItem> = partial_name_items
        .iter()
        .map(|i| RenameItem {
            raw: i.raw_page.clone(),
            matched: i.match_page.clone(),
        })
        .collect();
    // 找一个未匹配行，故意改成复用第 0 页的上层图，验证一对多导出；其余未匹配行保持未匹配
    let first_unmatched_idx = rename_items
        .iter()
        .position(|i| i.matched.is_none())
        .expect("should have at least one unmatched item");
    let before_matched = rename_items.iter().filter(|i| i.matched.is_some()).count();
    let expected_exported = before_matched + 1;
    let expected_skipped = rename_items.len() - expected_exported;
    rename_items[first_unmatched_idx].matched = Some(partial_top[0].clone());
    let report = execute_rename_pages(
        &rename_items,
        &rename_out,
        false, // keep_unmatched = false (新默认行为)
        ConflictPolicy::FailOnConflict,
    )
    .expect("execute_rename_pages");
    assert_eq!(
        report.copied_count, expected_exported,
        "only paired top pages should be exported"
    );
    assert_eq!(
        report.unmatched_skipped, expected_skipped,
        "unmatched raw pages must be skipped"
    );
    let renamed_scanned = scan_pages(&rename_out, true, true).expect("scan renamed_out");
    assert_eq!(renamed_scanned.len(), expected_exported);
    let roundtrip = match_by_name(&raw_sub, &renamed_scanned).expect("roundtrip match_by_name");
    assert_eq!(
        roundtrip.iter().filter(|i| i.match_page.is_some()).count(),
        expected_exported
    );
    println!(
        "命名导出 PASS: copied={}, unmatched_skipped={}, 反向按名匹配 {}/{}",
        report.copied_count, report.unmatched_skipped, expected_exported, expected_exported
    );

    println!("\n=== [5/7] 真实 Koharu HighRes + RoMa V2 直接覆盖渲染（3 页真实漫画） ===");
    let legacy_cfg = RemakeConfig {
        koharu_layout: true,
        roma_refine: true,
        extract_non_white_text_alpha: true,
        preserve_bubble_border: true,
        tiled_inference: true,
        ..Default::default()
    };
    let mut cfg = ConfigV2::from_legacy(&legacy_cfg);
    cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
    cfg.mask.koharu_layout = true;
    cfg.mask.roma_refine = true;
    cfg.align.algorithm_id = ids::ALIGN_XFEAT_HOMOGRAPHY.to_string();

    let mut engine = caps
        .build_render_engine(&mgr, &cfg, false, Some(&models_dir))
        .expect("build render engine");
    let psd_exporter = NativePsdExporter;
    let png_exporter = ImageExporter::default();
    let psd_dir = out_root.join("psd_out");
    let png_dir = out_root.join("png_out");
    std::fs::create_dir_all(&psd_dir).unwrap();
    std::fs::create_dir_all(&png_dir).unwrap();

    // 按 DINOv2 相似度从高到低选出前 3 页真实匹配页，测试真实 XFeat + Koharu HighRes + RoMa V2 推理
    let mut best_pairs: Vec<_> = hung_items
        .iter()
        .filter(|i| i.match_page.is_some())
        .collect();
    best_pairs.sort_by(|a, b| {
        b.similarity
            .unwrap_or(0.0)
            .partial_cmp(&a.similarity.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rendered_count = 0usize;
    let mut non_empty_mask_count = 0usize;
    let target_render_count = best_pairs.len().min(max_render_pages.max(1));
    let mrp_dir = out_root.join("mrp_out");
    std::fs::create_dir_all(&mrp_dir).unwrap();
    for item in best_pairs.into_iter().take(target_render_count) {
        let Some(top_ref) = &item.match_page else {
            continue;
        };
        println!(
            "  -> 渲染配对: raw={} <-> top={} (sim={:?})",
            item.raw_page.display_name, top_ref.display_name, item.similarity
        );
        let t_page = Instant::now();
        let base_img = load_page_rgb(&item.raw_page).expect("load raw");
        let top_img = load_page_rgb(top_ref).expect("load top");
        let raw_rec = PageRecord::from_page_ref(
            &item.raw_page,
            "raw",
            item.raw_page.relative_path.clone(),
            None,
        );
        let top_rec = PageRecord::from_page_ref(
            top_ref,
            "top",
            top_ref.relative_path.clone(),
            None,
        );
        let page_id = raw_rec.page_id();
        let plan = PagePlan {
            raw: raw_rec,
            matched: Some(top_rec),
            decision: item.decision.clone(),
            no_mask: false,
        };
        let layers = engine
            .render_page(&base_img, &top_img, &plan, &cfg, &ctx)
            .unwrap_or_else(|e| panic!("render_page failed on {}: {e}", item.raw_page.display_name));

        let base = &layers.base;
        let top = &layers.top;
        let flat = &layers.flattened;
        let mask = layers.mask.as_ref().expect("mask must exist");

        // 逐像素来源验证：每个输出像素必须严格等于 base 或 top（零第三方像素）
        let mut third_party_pixels = 0usize;
        let mut white_mask_pixels = 0usize;
        for (y, (fb, (ft, ff))) in base
            .rows()
            .zip(top.rows().zip(flat.rows()))
            .enumerate()
        {
            for (x, (bp, (tp, fp))) in fb.zip(ft.zip(ff)).enumerate() {
                let m = mask.get_pixel(x as u32, y as u32)[0];
                if m > 0 {
                    white_mask_pixels += 1;
                }
                if fp != bp && fp != tp {
                    third_party_pixels += 1;
                }
            }
        }
        assert_eq!(
            third_party_pixels, 0,
            "direct overlay must produce 0 third-party pixels on {}",
            item.raw_page.display_name
        );
        let total_px = (base.width() as usize) * (base.height() as usize);
        let mask_pct = (white_mask_pixels as f64) * 100.0 / (total_px.max(1) as f64);

        let report_summary: Vec<String> = layers
            .reports
            .iter()
            .map(|r| {
                format!(
                    "{:?}({}/{:?}):{:?}",
                    r.stage, r.actual_algorithm, r.device, r.warning_codes
                )
            })
            .collect();
        println!(
            "  页 {} ({}x{}): 耗时={}ms, 蒙版占比={:.2}%, 第三方像素=0, reports=[{}]",
            item.raw_page.display_name,
            base.width(),
            base.height(),
            t_page.elapsed().as_millis(),
            mask_pct,
            report_summary.join("; ")
        );

        // [6/7] 导出五层 PSD 并用独立解析器重读验证
        let psd_plan = OutputPlan {
            page_id: page_id.clone(),
            output_root: psd_dir.clone(),
            relative_path: item.raw_page.relative_path.clone(),
            format_ext: "psd".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let psd_manifest = psd_exporter
            .export(&layers, &psd_plan, &ctx)
            .expect("export 5-layer PSD");
        let psd_path = &psd_manifest.written_files[0];
        let psd_bytes = std::fs::read(psd_path).expect("read exported psd");
        let info = inspect_psd_bytes(&psd_bytes).expect("inspect exported PSD");
        assert_eq!(info.layers.len(), 5, "PSD must have 5 layers");
        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec![
                "高清原图",
                "汉化覆盖蒙版",
                "汉化覆盖层",
                "检测参考",
                "异常标记"
            ]
        );
        let vis: Vec<bool> = info.layers.iter().map(|l| l.visible).collect();
        assert_eq!(vis, vec![true, true, true, false, false]);
        assert_eq!(info.layers[1].opacity, 0, "汉化覆盖蒙版 opacity must be 0");
        assert_eq!(info.layers[2].opacity, 255, "汉化覆盖层 opacity must be 255");

        // [7/7] 导出直出 PNG + 文件冲突保护验证
        let png_plan = OutputPlan {
            page_id,
            output_root: png_dir.clone(),
            relative_path: item.raw_page.relative_path.clone(),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let png_manifest = png_exporter
            .export(&layers, &png_plan, &ctx)
            .expect("export PNG");
        assert!(png_manifest.written_files[0].is_file());
        let conflict_err = png_exporter.export(&layers, &png_plan, &ctx);
        assert!(
            conflict_err.is_err(),
            "FailOnConflict must prevent overwriting existing PNG"
        );

        // [8/8] 轻量工程 .mrp 原子保存 + 块边界校验读回
        let mrp_path = mrp_dir.join(format!(
            "{}.mrp",
            item.raw_page
                .relative_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("page")
        ));
        let meta = ProjectMeta {
            version: 2,
            raw_path: item.raw_page.path.clone(),
            raw_region: item.raw_page.region,
            top_path: Some(top_ref.path.clone()),
            width: base.width(),
            height: base.height(),
            saved_png_path: Some(png_manifest.written_files[0].clone()),
            edited: false,
            issue_pixel_count: None,
        };
        save_lightweight_project(
            &mrp_path,
            &meta,
            top,
            mask,
            layers.review_text.as_ref(),
        )
        .expect("save .mrp");
        let loaded = load_lightweight_project_layers(&mrp_path).expect("reload .mrp");
        assert_eq!(loaded.top.dimensions(), top.dimensions());
        assert_eq!(loaded.mask.dimensions(), mask.dimensions());

        if mask_pct > 0.1 {
            non_empty_mask_count += 1;
        }
        rendered_count += 1;
    }

    assert_eq!(
        rendered_count, target_render_count,
        "expected {target_render_count} real pages rendered"
    );
    assert!(
        non_empty_mask_count >= (target_render_count / 2).max(1),
        "expected Koharu + RoMa V2 to produce non-empty masks on real matched pages, got {non_empty_mask_count}/{target_render_count}"
    );
    println!(
        "\n=== ALL 7 E2E CHECKS PASSED on {} real pages! Outputs in {} ===",
        rendered_count,
        out_root.display()
    );
}
