    use super::*;
    use crate::domain::StageReport;
    use image::{Luma, Rgb};

    fn make_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("manga_t08_export_{name}_{}", next_nonce()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_page_id(name: &str) -> PageId {
        PageId {
            source_root_id: "t08".to_string(),
            relative_path: PathBuf::from(name),
            region: CropRegion::Full,
        }
    }

    fn make_sample_layers() -> PageLayers {
        let (w, h) = (16u32, 16u32);
        let mut base = RgbImage::new(w, h);
        let mut top = RgbImage::new(w, h);
        let mut mask = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                base.put_pixel(x, y, Rgb([(x * 10) as u8, (y * 10) as u8, 40]));
                top.put_pixel(x, y, Rgb([240, (255 - x * 8) as u8, (y * 12) as u8]));
                let m = if (4..12).contains(&x) && (4..12).contains(&y) {
                    255
                } else if x < 4 {
                    128
                } else {
                    0
                };
                mask.put_pixel(x, y, Luma([m]));
            }
        }
        let flattened = crate::application::blend_soft_alpha_exact(&base, &top, &mask);
        PageLayers {
            review_text: None,
            base,
            top,
            mask: Some(mask),
            flattened,
            reports: vec![StageReport {
                page_id: make_page_id("01.png"),
                stage: PipelineStage::Blend,
                requested_algorithm: ids::BLEND_SOFT_ALPHA.to_string(),
                actual_algorithm: ids::BLEND_SOFT_ALPHA.to_string(),
                device: "cpu".to_string(),
                elapsed_ms: 1,
                warning_codes: Vec::new(),
                fallback_reason: None,
                align_metrics: None,
            alignment_metrics: None,
            details: None,
            }],
        }
    }

    fn has_temp_entries(dir: &Path) -> bool {
        fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().starts_with(".tmp_"))
    }

    #[test]
    fn test_image_exporter_png_exact_jpeg_webp_and_blank_block() {
        let dir = make_temp_dir("image");
        let layers = make_sample_layers();
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();

        // PNG pixel-exact
        let plan_png = OutputPlan {
            page_id: make_page_id("ch01/01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("ch01/01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let m_png = exporter.export(&layers, &plan_png, &ctx).expect("png export");
        assert_eq!(m_png.written_files.len(), 1);
        let decoded_png = image::open(&m_png.written_files[0]).expect("open png").to_rgb8();
        assert_eq!(decoded_png, layers.flattened);
        assert!(!has_temp_entries(m_png.written_files[0].parent().unwrap()));

        // JPEG size, format & bounded lossy error
        let plan_jpg = OutputPlan {
            format_ext: "jpg".to_string(),
            jpeg_quality: 95,
            ..plan_png.clone()
        };
        let m_jpg = exporter.export(&layers, &plan_jpg, &ctx).expect("jpg export");
        let decoded_jpg = image::open(&m_jpg.written_files[0]).expect("open jpg").to_rgb8();
        assert_eq!(decoded_jpg.dimensions(), layers.flattened.dimensions());
        let max_abs_diff = decoded_jpg
            .as_raw()
            .iter()
            .zip(layers.flattened.as_raw().iter())
            .map(|(a, b)| (*a as i16 - *b as i16).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(max_abs_diff <= 40, "unexpected JPEG max diff: {max_abs_diff}");

        // WebP size, format & decodable
        let plan_webp = OutputPlan {
            format_ext: "webp".to_string(),
            ..plan_png.clone()
        };
        let m_webp = exporter.export(&layers, &plan_webp, &ctx).expect("webp export");
        let decoded_webp = image::open(&m_webp.written_files[0]).expect("open webp").to_rgb8();
        assert_eq!(decoded_webp.dimensions(), layers.flattened.dimensions());

        // Blank project blocked by default
        let mut blank_layers = layers.clone();
        blank_layers.mask = Some(GrayImage::new(16, 16));
        blank_layers.reports.push(StageReport {
            page_id: make_page_id("02.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            actual_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            device: "cpu".to_string(),
            elapsed_ms: 0,
            warning_codes: Vec::new(),
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        });
        let mut auto = blank_layers.clone();
        let report = auto.reports.last_mut().unwrap();
        report.actual_algorithm = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
        report.requested_algorithm = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
        assert!(!is_blank_project(&auto));
        assert!(is_blank_project(&blank_layers));
        let err = exporter
            .export(
                &blank_layers,
                &OutputPlan {
                    relative_path: PathBuf::from("02.png"),
                    ..plan_png
                },
                &ctx,
            )
            .expect_err("blank project must be blocked");
        assert_eq!(err.code, ErrorCode::InvalidConfig);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_image_exporter_allows_ctd_dual_empty_mask() {
        let dir = make_temp_dir("ctd_dual_empty");
        let mut layers = make_sample_layers();
        layers.mask = Some(GrayImage::new(16, 16));
        layers.reports.push(StageReport {
            page_id: make_page_id("03.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            actual_algorithm: "ctd_dual".to_string(),
            device: "ctd".to_string(),
            elapsed_ms: 1,
            warning_codes: Vec::new(),
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: Some("ctd_dual".to_string()),
        });
        assert!(!is_blank_project(&layers));
        let exporter = ImageExporter::new();
        let plan = OutputPlan {
            page_id: make_page_id("03.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("03.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter
            .export(&layers, &plan, &RunContext::new())
            .expect("ctd_dual empty mask should export");
        assert_eq!(manifest.written_files.len(), 1);
        assert!(manifest.written_files[0].is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_layered_dir_exporter_preserves_unblended_top_and_legacy_bg_compat() {
        let dir = make_temp_dir("layered");
        let layers = make_sample_layers();

        let exporter = LayeredDirExporter::new();
        let plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter.export(&layers, &plan, &RunContext::new()).expect("layered export");
        let out_dir = dir.join("01");
        assert!(out_dir.join("base.png").is_file());
        assert!(out_dir.join("top.png").is_file());
        assert!(out_dir.join("mask.png").is_file());
        assert!(out_dir.join("preview.png").is_file());
        assert!(out_dir.join("manifest.json").is_file());
        assert_eq!(resolve_layered_dir_base_image(&out_dir), Some(out_dir.join("base.png")));

        let top_decoded = image::open(out_dir.join("top.png")).expect("open top").to_rgb8();
        let preview_decoded = image::open(out_dir.join("preview.png")).expect("open preview").to_rgb8();
        assert_eq!(top_decoded, layers.top);
        assert_eq!(preview_decoded, layers.flattened);
        assert_ne!(top_decoded, preview_decoded, "top.png must stay unblended");

        let json = fs::read_to_string(out_dir.join("manifest.json")).expect("read manifest");
        assert!(json.contains("\"stage_reports\""));
        assert!(manifest.warnings.is_empty());

        // Legacy bg.png compatibility
        let legacy_dir = dir.join("legacy_dir");
        fs::create_dir_all(&legacy_dir).expect("mkdir legacy");
        let legacy_bg = legacy_dir.join("bg.png");
        layers.base.save(&legacy_bg).expect("save legacy bg");
        assert_eq!(resolve_layered_dir_base_image(&legacy_dir), Some(legacy_bg));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_conflict_policy_fail_preserves_old_file_and_save_new_version() {
        let dir = make_temp_dir("conflict");
        let target_file = dir.join("01.png");
        let sentinel = b"EXISTING_GOOD_ARTIFACT_DO_NOT_TOUCH".to_vec();
        fs::write(&target_file, &sentinel).expect("write sentinel");

        let layers = make_sample_layers();
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();

        // FailOnConflict refuses overwrite, keeps original bytes verbatim, leaves no temp files
        let fail_plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let err = exporter
            .export(&layers, &fail_plan, &ctx)
            .expect_err("must reject conflict");
        assert_eq!(err.code, ErrorCode::OutputConflict);
        assert_eq!(fs::read(&target_file).expect("read sentinel"), sentinel);
        assert!(!has_temp_entries(&dir));

        // SaveNewVersion creates 01_v2.png without touching 01.png
        let v2_plan = OutputPlan {
            conflict_policy: ConflictPolicy::SaveNewVersion,
            ..fail_plan.clone()
        };
        let m_v2 = exporter.export(&layers, &v2_plan, &ctx).expect("v2 export");
        assert_eq!(m_v2.written_files, vec![dir.join("01_v2.png")]);
        assert_eq!(fs::read(&target_file).expect("sentinel intact"), sentinel);
        assert!(!has_temp_entries(&dir));

        // Retry with FailOnConflict still fails cleanly with no extra files
        let _ = exporter.export(&layers, &fail_plan, &ctx).expect_err("retry fail");
        assert!(!has_temp_entries(&dir));
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("readdir")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_native_psd_exporter_five_layers_without_models() {
        let dir = make_temp_dir("native_psd_5layers");
        let layers = make_sample_layers(); // review_text = None, mask = Some(...)
        let exporter = NativePsdExporter::new();
        let plan = OutputPlan {
            page_id: make_page_id("01.png"),
            output_root: dir.clone(),
            relative_path: PathBuf::from("01.png"),
            format_ext: "psd".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter
            .export(&layers, &plan, &RunContext::new())
            .expect("NativePsdExporter must export 5-layer PSD without any model");
        assert_eq!(manifest.written_files.len(), 1);
        let bytes = fs::read(&manifest.written_files[0]).expect("read psd");
        let info = inspect_psd_bytes(&bytes).expect("inspect 5-layer psd");

        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["高清原图", "汉化覆盖蒙版", "汉化覆盖层", "检测参考", "异常标记"]
        );
        assert!(info.layers[0].visible && info.layers[0].opacity == 255);
        assert!(info.layers[1].visible && info.layers[1].opacity == 0);
        assert!(info.layers[2].visible && info.layers[2].opacity == 255);
        assert!(!info.layers[3].visible && info.layers[3].flags == 0x02);
        assert!(!info.layers[4].visible && info.layers[4].flags == 0x02);

        // Both -2 mask channels contain valid 0 and 255 values
        for idx in [1, 2] {
            let m = info.layers[idx].mask_image.as_ref().expect("mask channel");
            assert_eq!(m, layers.mask.as_ref().unwrap());
            assert!(m.as_raw().contains(&0));
            assert!(m.as_raw().contains(&255));
        }

        // Preview image equals flattened pixel-for-pixel
        assert_eq!(info.preview_image, layers.flattened);
        assert!(!has_temp_entries(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_sanitizes_traversal_and_absolute_relative_paths() {
        let dir = make_temp_dir("sanitize_rel");
        let output_root = dir.join("out_root");
        let outside_file = dir.join("outside.png");
        fs::write(&outside_file, b"KEEP_RAW").expect("write outside sentinel");

        let layers = make_sample_layers();
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();

        for evil_rel in [
            PathBuf::from("../outside.png"),
            PathBuf::from("../../escape/01.png"),
            PathBuf::from("/abs/escape/02.png"),
            PathBuf::from(r"C:\raw_src\03.png"),
        ] {
            let plan = OutputPlan {
                page_id: make_page_id("01.png"),
                output_root: output_root.clone(),
                relative_path: evil_rel,
                format_ext: "png".to_string(),
                jpeg_quality: 95,
                conflict_policy: ConflictPolicy::Overwrite,
            };
            let manifest = exporter.export(&layers, &plan, &ctx).expect("sanitized export");
            let written = &manifest.written_files[0];
            assert!(
                written.starts_with(&output_root),
                "exported file {} escaped output_root {}",
                written.display(),
                output_root.display()
            );
            assert!(!written
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir)));
        }

        // Outside sentinel untouched
        assert_eq!(fs::read(&outside_file).expect("read sentinel"), b"KEEP_RAW");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_image_exporter_allows_ctd_fallback_empty_mask_and_blocks_skipped_or_blank() {
        let dir = make_temp_dir("ctd_fallback_empty");
        let exporter = ImageExporter::new();
        let ctx = RunContext::new();
        let mk_plan = |name: &str| OutputPlan {
            page_id: make_page_id(name),
            output_root: dir.clone(),
            relative_path: PathBuf::from(name),
            format_ext: "png".to_string(),
            jpeg_quality: 95,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };

        // 1. ctd_fallback with fallback_reason + all-zero mask is a valid textless page.
        let mut fallback_layers = make_sample_layers();
        fallback_layers.mask = Some(GrayImage::new(16, 16));
        fallback_layers.reports.push(StageReport {
            page_id: make_page_id("fallback.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            actual_algorithm: "ctd_fallback".to_string(),
            device: "ctd".to_string(),
            elapsed_ms: 2,
            warning_codes: vec!["segment.koharu_fallback_ctd".to_string()],
            fallback_reason: Some("koharu unavailable".to_string()),
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        });
        assert!(!is_blank_project(&fallback_layers));
        let manifest = exporter
            .export(&fallback_layers, &mk_plan("fallback.png"), &ctx)
            .expect("ctd_fallback empty mask should export");
        assert_eq!(manifest.written_files.len(), 1);
        assert!(manifest.written_files[0].is_file());

        // 2. poor_alignment skipped prediction + all-zero mask must still be blocked.
        let mut poor_align_layers = make_sample_layers();
        poor_align_layers.mask = Some(GrayImage::new(16, 16));
        poor_align_layers.reports.push(StageReport {
            page_id: make_page_id("poor.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            actual_algorithm: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            device: "cpu".to_string(),
            elapsed_ms: 1,
            warning_codes: vec!["overlay.poor_alignment".to_string()],
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: Some("poor_alignment".to_string()),
        });
        assert!(is_blank_project(&poor_align_layers));
        let err = exporter
            .export(&poor_align_layers, &mk_plan("poor.png"), &ctx)
            .expect_err("poor_alignment empty mask must be blocked");
        assert_eq!(err.code, ErrorCode::InvalidConfig);

        // 3. MASK_BLANK_PROJECT + all-zero mask must still be blocked.
        let mut blank_layers = make_sample_layers();
        blank_layers.mask = Some(GrayImage::new(16, 16));
        blank_layers.reports.push(StageReport {
            page_id: make_page_id("blank.png"),
            stage: PipelineStage::Segment,
            requested_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            actual_algorithm: ids::MASK_BLANK_PROJECT.to_string(),
            device: "cpu".to_string(),
            elapsed_ms: 0,
            warning_codes: Vec::new(),
            fallback_reason: None,
            align_metrics: None,
            alignment_metrics: None,
            details: None,
        });
        assert!(is_blank_project(&blank_layers));
        let err = exporter
            .export(&blank_layers, &mk_plan("blank.png"), &ctx)
            .expect_err("MASK_BLANK_PROJECT must be blocked");
        assert_eq!(err.code, ErrorCode::InvalidConfig);

        // 4. Empty reports + all-zero mask must still be blocked.
        let mut empty_reports_layers = make_sample_layers();
        empty_reports_layers.mask = Some(GrayImage::new(16, 16));
        empty_reports_layers.reports.clear();
        assert!(is_blank_project(&empty_reports_layers));
        let err = exporter
            .export(&empty_reports_layers, &mk_plan("empty.png"), &ctx)
            .expect_err("empty reports with all-zero mask must be blocked");
        assert_eq!(err.code, ErrorCode::InvalidConfig);

        let _ = fs::remove_dir_all(&dir);
    }
