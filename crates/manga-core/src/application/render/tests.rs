    use super::*;
    use crate::domain::{AlignmentQualityGrade, ConflictPolicy, PageRecord, WARN_ALIGN_NEEDS_REVIEW};
    use crate::ports::OutputManifest;
    use crate::split::CropRegion;
    use image::{Luma, Rgb};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct FixedShiftAligner {
        dx: i32,
        dy: i32,
    }

    impl Aligner for FixedShiftAligner {
        fn id(&self) -> &str {
            "align.test_fixed_shift"
        }

        fn align(
            &mut self,
            base: &RgbImage,
            top: &RgbImage,
            _ctx: &RunContext,
        ) -> Result<AlignedPage, EngineError> {
            let (w, h) = base.dimensions();
            let mut out = RgbImage::from_pixel(w, h, Rgb([0, 0, 0]));
            for y in 0..h {
                for x in 0..w {
                    let sx = x as i32 - self.dx;
                    let sy = y as i32 - self.dy;
                    if sx >= 0 && sy >= 0 && (sx as u32) < top.width() && (sy as u32) < top.height()
                    {
                        out.put_pixel(x, y, *top.get_pixel(sx as u32, sy as u32));
                    }
                }
            }
            Ok(AlignedPage {
                image: out,
                report: StageReport {
                    page_id: PageId {
                        source_root_id: String::new(),
                        relative_path: PathBuf::new(),
                        region: CropRegion::Full,
                    },
                    stage: PipelineStage::Align,
                    requested_algorithm: self.id().to_string(),
                    actual_algorithm: self.id().to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 0,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: None,
                alignment_metrics: None,
                details: None,
                },
            })
        }
    }

    type CapturedPage = (PageId, RgbImage, RgbImage, Option<GrayImage>);

    #[derive(Clone, Default)]
    struct InMemoryExporter {
        captured: Arc<Mutex<Vec<CapturedPage>>>,
    }

    impl Exporter for InMemoryExporter {
        fn id(&self) -> &str {
            "export.test_in_memory"
        }

        fn export(
            &self,
            layers: &PageLayers,
            target: &OutputPlan,
            _ctx: &RunContext,
        ) -> Result<OutputManifest, EngineError> {
            self.captured.lock().expect("lock").push((
                target.page_id.clone(),
                layers.top.clone(),
                layers.flattened.clone(),
                layers.mask.clone(),
            ));
            Ok(OutputManifest {
                page_id: target.page_id.clone(),
                exporter_id: self.id().to_string(),
                written_files: vec![target.output_root.join(&target.relative_path)],
                warnings: Vec::new(),
            })
        }
    }

    fn make_record(root: &str, path: PathBuf) -> PageRecord {
        PageRecord {
            display_name: "p01".to_string(),
            source_root_id: root.to_string(),
            relative_path: path.clone(),
            path,
            region: CropRegion::Full,
            content_fingerprint: None,
        }
    }

    fn make_base_config() -> ConfigV2 {
        let mut cfg = ConfigV2::default();
        cfg.align.algorithm_id = ids::ALIGN_DIRECT_RESIZE.to_string();
        cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
        cfg.output.blend_id = ids::BLEND_SOFT_ALPHA.to_string();
        cfg
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_render_test_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_soft_alpha_exact_formula_and_unblended_top() {
        let base = RgbImage::from_pixel(3, 1, Rgb([0, 0, 0]));
        let top = RgbImage::from_pixel(3, 1, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(3, 1);
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([128]));
        mask.put_pixel(2, 0, Luma([255]));

        let flattened = blend_soft_alpha_exact(&base, &top, &mask);

        assert_eq!(flattened.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(flattened.get_pixel(1, 0), &Rgb([128, 128, 128]));
        assert_eq!(flattened.get_pixel(2, 0), &Rgb([255, 255, 255]));
        // top layer must remain completely unblended
        for x in 0..3 {
            assert_eq!(top.get_pixel(x, 0), &Rgb([255, 255, 255]));
        }
    }

    #[test]
    fn test_blank_project_keeps_full_top_black_mask_and_base_flattened() {
        let base = RgbImage::from_pixel(8, 8, Rgb([20, 40, 60]));
        let top = RgbImage::from_pixel(8, 8, Rgb([200, 210, 220]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_BLANK_PROJECT.to_string();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize();

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect("blank project ok");

        assert_eq!(layers.top, top);
        assert_eq!(layers.flattened, base);
        let mask = layers.mask.expect("blank project produces mask");
        assert!(mask.pixels().all(|p| p[0] == 0));
    }

    #[test]
    fn test_missing_model_in_auto_mode_errors() {
        let base = RgbImage::from_pixel(8, 8, Rgb([20, 20, 20]));
        let top = RgbImage::from_pixel(8, 8, Rgb([20, 20, 20]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize();

        let err = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect_err("missing model must fail");
        assert_eq!(err.code, ErrorCode::MissingModel);
    }

    #[test]
    fn test_modular_contract_fixed_shift_aligner_and_in_memory_exporter() {
        let dir = temp_dir("contract");
        let raw_path = dir.join("raw.png");
        let cand_path = dir.join("cand.png");
        let base = RgbImage::from_pixel(12, 12, Rgb([10, 10, 10]));
        let mut top = RgbImage::from_pixel(12, 12, Rgb([10, 10, 10]));
        top.put_pixel(2, 3, Rgb([250, 240, 230]));
        base.save(&raw_path).expect("save raw");
        top.save(&cand_path).expect("save cand");

        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_FULL_TOP.to_string();
        let job = JobPlan::new(
            "job_contract",
            dir.join("out"),
            cfg.clone(),
            BTreeMap::new(),
            vec![plan.clone()],
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        );
        let ctx = RunContext::new();
        let exporter = InMemoryExporter::default();
        let mut engine = RenderEngine::new(Box::new(FixedShiftAligner { dx: 2, dy: 1 }));

        let preview_layers = engine
            .render_page_from_plan(&plan, &cfg, &ctx)
            .expect("preview render ok");
        assert_eq!(preview_layers.top.get_pixel(4, 4), &Rgb([250, 240, 230]));
        assert_eq!(
            preview_layers.flattened.get_pixel(4, 4),
            &Rgb([250, 240, 230])
        );

        let (outcomes, summary) = engine
            .run_batch_with_exporter(&job, &exporter, &ctx, |_, _, _, _| {})
            .expect("batch ok");
        assert_eq!(summary.total, 1);
        assert_eq!(summary.succeeded, 1);
        assert!(summary.is_balanced());
        assert_eq!(outcomes[0].status, PageOutcomeStatus::Succeeded);

        let captured = exporter.captured.lock().expect("lock");
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].1, preview_layers.top);
        assert_eq!(captured[0].2, preview_layers.flattened);
        assert_eq!(captured[0].3, preview_layers.mask);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preview_and_batch_png_pixel_exact() {
        let dir = temp_dir("png_exact");
        let raw_path = dir.join("raw.png");
        let cand_path = dir.join("cand.png");
        let base = RgbImage::from_pixel(16, 16, Rgb([10, 20, 30]));
        let top = RgbImage::from_pixel(16, 16, Rgb([210, 220, 230]));
        base.save(&raw_path).expect("save raw");
        top.save(&cand_path).expect("save cand");

        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_FULL_TOP.to_string();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize();

        let preview = engine
            .render_page_from_plan(&plan, &cfg, &ctx)
            .expect("preview ok");
        let png_path = dir.join("out.png");
        preview.flattened.save(&png_path).expect("save png");
        let decoded = image::open(&png_path).expect("open png").to_rgb8();
        assert_eq!(decoded, preview.flattened);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires RAW_PAGE and TOP_PAGE local fixture paths"]
    fn live_registration_coverage() {
        let raw = PathBuf::from(std::env::var_os("RAW_PAGE").unwrap());
        let top = PathBuf::from(std::env::var_os("TOP_PAGE").unwrap());
        let base = image::open(&raw).unwrap().to_rgb8();
        let input = image::open(&top).unwrap().to_rgb8();
        let plan = PagePlan {
            raw: make_record("raw", raw),
            matched: Some(make_record("cand", top)),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.into();
        cfg.mask.koharu_layout = true;
        cfg.mask.roma_refine = std::env::var_os("CHECK_ROMA").is_some();
        let models = std::path::Path::new("../../models");
        let registry = crate::bootstrap::probe_capabilities(Some(models), false, false);
        let sessions = crate::adapters::onnx::SessionManager::new();
        let mut engine = registry
            .build_render_engine(&sessions, &cfg, false, Some(models))
            .unwrap();
        let ctx = RunContext::new();
        let initial = DirectResizeAligner
            .align(&base, &input, &ctx)
            .unwrap()
            .image;
        let layers = engine
            .render_page(&base, &input, &plan, &cfg, &ctx)
            .unwrap();
        let mae = |img: &RgbImage| {
            base.iter()
                .zip(img.iter())
                .map(|(a, b)| a.abs_diff(*b) as u64)
                .sum::<u64>() as f64
                / base.len() as f64
        };
        if std::env::var_os("CHECK_LAYOUT").is_some() {
            let reference = layers.review_text.as_ref().unwrap();
            let mask = layers.mask.as_ref().unwrap();
            let mut changed = 0;
            for (x, y, a) in mask.enumerate_pixels() {
                assert!(a[0] == 0 || a[0] == 255);
                assert_eq!(
                    layers.flattened[(x, y)],
                    if a[0] == 0 {
                        base[(x, y)]
                    } else {
                        layers.top[(x, y)]
                    }
                );
                if a[0] > 0 {
                    changed += 1;
                }
            }
            eprintln!(
                "layout text={} overlay={} warnings={:?}",
                reference.iter().filter(|&&v| v > 0).count(),
                changed,
                layers
                    .reports
                    .iter()
                    .flat_map(|r| &r.warning_codes)
                    .collect::<Vec<_>>()
            );
            assert!(reference.iter().any(|&v| v > 0) && changed > 0);
        }
        assert!(mae(&layers.top) < mae(&initial));
    }

    #[test]
    fn high_mae_alignment_without_fallback_marks_needs_review() {
        let dir = std::env::temp_dir().join(format!(
            "manga_phase1_review_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("001.png");
        let cand_path = dir.join("001_cand.png");
        let base = RgbImage::from_pixel(64, 64, Rgb([20, 20, 20]));
        let top = RgbImage::from_pixel(64, 64, Rgb([220, 220, 220]));
        base.save(&raw_path).unwrap();
        top.save(&cand_path).unwrap();

        let page_plan = PagePlan {
            raw: PageRecord {
                path: raw_path.clone(),
                region: CropRegion::Full,
                display_name: "001.png".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("001.png"),
                content_fingerprint: None,
            },
            matched: Some(PageRecord {
                path: cand_path.clone(),
                region: CropRegion::Full,
                display_name: "001_cand.png".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("001_cand.png"),
                content_fingerprint: None,
            }),
            decision: None,
            no_mask: false,
        };
        let mut cfg = ConfigV2::default();
        cfg.align.algorithm_id = ids::ALIGN_DIRECT_RESIZE.to_string();
        cfg.align.align_review_mae_threshold = 28.0;
        cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();

        let job = JobPlan::new(
            "job_high_mae",
            dir.join("out"),
            cfg,
            BTreeMap::new(),
            vec![page_plan.clone()],
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        );
        let ctx = RunContext::new();
        let mut engine = RenderEngine::new(Box::new(FixedShiftAligner { dx: 0, dy: 0 }));

        let layers = engine
            .render_page(&base, &top, &page_plan, &job.config_snapshot, &ctx)
            .expect("render succeeds");
        let align_report = layers
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report exists");
        assert!(align_report.fallback_reason.is_none());
        let metrics = align_report
            .alignment_metrics
            .as_ref()
            .expect("alignment_metrics populated");
        assert!(metrics.mae_after > 32.0);
        assert_eq!(metrics.quality_grade, AlignmentQualityGrade::Poor);
        assert!(align_report
            .warning_codes
            .iter()
            .any(|w| w == WARN_ALIGN_NEEDS_REVIEW));

        let exporter = InMemoryExporter::default();
        let (outcomes, _summary) = engine
            .run_batch_with_exporter(&job, &exporter, &ctx, |_, _, _, _| {})
            .expect("batch succeeds");
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, PageOutcomeStatus::NeedsReview);
            let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_overlay_preserves_pixel_provenance_and_marks_poor_alignment() {
        let (w, h) = (48u32, 48u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([235, 240, 245]));
        let mut top = base.clone();

        // Draw distinctive bubble border pixels in base (must remain untouched).
        for i in 8..40 {
            base.put_pixel(i, 8, Rgb([10, 12, 14]));
            base.put_pixel(i, 39, Rgb([10, 12, 14]));
            base.put_pixel(8, i, Rgb([10, 12, 14]));
            base.put_pixel(39, i, Rgb([10, 12, 14]));
        }
        // Distinctive original text pixels in base vs translated pixels in top (shifted union region).
        for y in 14..22 {
            for x in 14..28 {
                base.put_pixel(x, y, Rgb([20, 30, 200]));
            }
        }
        for y in 20..32 {
            for x in 18..34 {
                top.put_pixel(x, y, Rgb([210, 40, 30]));
            }
        }

        // 1) Binary direct overlay guarantees strict pixel provenance (base or top only, zero interpolation).
        let mut soft_mask = GrayImage::new(w, h);
        for y in 14..32 {
            for x in 14..34 {
                // Intentionally include non-binary transition values around edges.
                let v = if x == 14 || y == 14 {
                    120
                } else if x == 33 || y == 31 {
                    128
                } else {
                    200
                };
                soft_mask.put_pixel(x, y, Luma([v]));
            }
        }
        let mut binary_mask = soft_mask;
        for a in binary_mask.iter_mut() {
            *a = if *a >= 128 { 255 } else { 0 };
        }
        let overlaid = blend_soft_alpha_exact(&base, &top, &binary_mask);
        for y in 0..h {
            for x in 0..w {
                let p = *overlaid.get_pixel(x, y);
                let b = *base.get_pixel(x, y);
                let t = *top.get_pixel(x, y);
                assert!(
                    p == b || p == t,
                    "pixel ({x},{y})={p:?} is neither base {b:?} nor top {t:?}"
                );
                if binary_mask.get_pixel(x, y)[0] == 0 {
                    assert_eq!(p, b, "unmasked pixel ({x},{y}) must remain original base");
                } else {
                    assert_eq!(p, t, "masked pixel ({x},{y}) must equal aligned top");
                }
            }
        }
        // Bubble border outside mask stays 100% original HD image.
        for i in 8..40 {
            assert_eq!(overlaid.get_pixel(i, 8), base.get_pixel(i, 8));
            assert_eq!(overlaid.get_pixel(8, i), base.get_pixel(8, i));
        }

        // 2) Under highres direct overlay, poor alignment (MAE > 32) flags warnings,
        // zeros the mask, bypasses Poisson blending, and preserves the original page 100%.
        let mismatched_top = RgbImage::from_pixel(w, h, Rgb([15, 20, 25]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.model_id = ids::MASK_HYBRID_TEXT_BUBBLE.to_string();
        cfg.mask.koharu_layout = true;
        cfg.output.blend_id = ids::BLEND_SOFT_ALPHA.to_string();

        let mut engine = RenderEngine::with_direct_resize();
        let res = engine
            .render_page(&base, &mismatched_top, &plan, &cfg, &RunContext::new())
            .expect("poor alignment highres render should succeed with warnings");

        let align_report = res
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report present");
        assert!(
            align_report
                .warning_codes
                .iter()
                .any(|c| c == WARN_ALIGN_NEEDS_REVIEW),
            "expected {WARN_ALIGN_NEEDS_REVIEW}, got {:?}",
            align_report.warning_codes
        );
        let seg_report = res
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report present");
        assert!(
            seg_report
                .warning_codes
                .iter()
                .any(|c| c == "overlay.poor_alignment"),
            "expected overlay.poor_alignment, got {:?}",
            seg_report.warning_codes
        );
        let out_mask = res.mask.expect("mask present");
        assert!(
            out_mask.as_raw().iter().all(|&v| v == 0),
            "poor alignment must zero out the overlay mask"
        );
        assert_eq!(
            res.flattened, base,
            "poor alignment must preserve 100% of original base image"
        );
    }

    #[test]
    fn koharu_layout_false_uses_ctd_directly_without_fallback_or_caching() {
        let mut engine = RenderEngine::with_direct_resize();
        let mut cfg = make_base_config();
        cfg.mask.koharu_layout = false;
        let page_id = make_record("raw", PathBuf::from("01.png")).page_id();

        let base = RgbImage::from_pixel(16, 16, Rgb([20, 20, 20]));
        let top = RgbImage::from_pixel(16, 16, Rgb([30, 30, 30]));
        let mut prior = GrayImage::new(16, 16);
        prior.put_pixel(8, 8, Luma([200]));

        let out = engine
            .run_layout_with_prior(&base, top, prior, &page_id, &cfg, &RunContext::new(), 5)
            .expect("koharu_layout=false must succeed with local CTD");

        assert_eq!(out.report.actual_algorithm, "ctd_dual");
        assert_eq!(out.report.device, "ctd");
        assert!(out.report.fallback_reason.is_none());
        assert!(out.report.warning_codes.is_empty());
        assert!(engine.layout_fallback_reason.is_none());
        let mask = out.raw_mask_opt.expect("ctd mask present");
        assert_eq!(mask.get_pixel(8, 8)[0], 255);
    }

    #[test]
    fn koharu_transient_errors_do_not_stick_while_permanent_errors_cache() {
        let mut engine = RenderEngine::with_direct_resize();
        let cfg = make_base_config();
        let page_id = make_record("raw", PathBuf::from("01.png")).page_id();

        let transient_cases = [
            "Koharu 单页推理失败：Koharu 推理超时（>300s）",
            "Koharu 单页推理失败：CUDA out of memory",
            "Koharu 单页推理失败：MPS backend out of memory",
            "Koharu 单页推理失败：BrokenPipe",
            "Koharu 单页推理失败：UnexpectedEof",
            "Koharu 单页推理失败：nonfinite prediction",
        ];
        for msg in transient_cases {
            let err = EngineError::new(PipelineStage::Segment, ErrorCode::ExternalToolFailed, msg);
            let out = engine
                .finalize_koharu_result(
                    Err(err),
                    GrayImage::new(8, 8),
                    RgbImage::new(8, 8),
                    &page_id,
                    &cfg,
                    3,
                )
                .expect("transient error falls back for this page");
            assert_eq!(out.report.actual_algorithm, "ctd_fallback");
            assert_eq!(out.report.fallback_reason.as_deref(), Some(msg));
            assert!(
                engine.layout_fallback_reason.is_none(),
                "transient error must not cache sticky fallback: {msg}"
            );
        }

        let missing_model_err = EngineError::new(
            PipelineStage::Segment,
            ErrorCode::MissingModel,
            "缺少 models/koharu.safetensors",
        );
        let out_perm1 = engine
            .finalize_koharu_result(
                Err(missing_model_err),
                GrayImage::new(8, 8),
                RgbImage::new(8, 8),
                &page_id,
                &cfg,
                3,
            )
            .expect("missing model falls back");
        assert!(out_perm1.report.fallback_reason.is_some());
        assert!(engine.layout_fallback_reason.is_some());

        engine.layout_fallback_reason = None;
        let preflight_err = EngineError::new(
            PipelineStage::Segment,
            ErrorCode::ExternalToolFailed,
            "Koharu 环境预检/启动失败：Python 依赖预检失败：MISSING_DEPS: torch",
        );
        let _ = engine
            .finalize_koharu_result(
                Err(preflight_err),
                GrayImage::new(8, 8),
                RgbImage::new(8, 8),
                &page_id,
                &cfg,
                3,
            )
            .expect("preflight failure falls back");
        assert!(engine.layout_fallback_reason.is_some());

        for perm_msg in [
            "环境体检未通过：模型不可用",
            "模型 koharu.safetensors 文件大小不符",
            "模型 koharu.safetensors SHA-256 校验失败",
            "脚本缺失或不存在",
        ] {
            let err = EngineError::new(
                PipelineStage::Segment,
                ErrorCode::ExternalToolFailed,
                perm_msg,
            );
            assert!(
                segment_stage::is_permanent_layout_error(&err),
                "expected permanent layout error for: {perm_msg}"
            );
        }
    }

    struct BadXFeatMockAligner {
        warped: RgbImage,
        mae_after: f32,
    }

    impl Aligner for BadXFeatMockAligner {
        fn id(&self) -> &str {
            ids::ALIGN_XFEAT_HOMOGRAPHY
        }

        fn align(
            &mut self,
            _base: &RgbImage,
            _top: &RgbImage,
            _ctx: &RunContext,
        ) -> Result<AlignedPage, EngineError> {
            use crate::domain::{AlignMetrics, AlignmentMetrics};
            Ok(AlignedPage {
                image: self.warped.clone(),
                report: StageReport {
                    page_id: make_record("raw", PathBuf::from("01.png")).page_id(),
                    stage: PipelineStage::Align,
                    requested_algorithm: ids::ALIGN_XFEAT_HOMOGRAPHY.to_string(),
                    actual_algorithm: ids::ALIGN_XFEAT_HOMOGRAPHY.to_string(),
                    device: "cpu".to_string(),
                    elapsed_ms: 1,
                    warning_codes: Vec::new(),
                    fallback_reason: None,
                    align_metrics: Some(AlignMetrics {
                        keypoints_base: 50,
                        keypoints_top: 50,
                        matches: 20,
                        inliers: 15,
                        inlier_ratio: 0.75,
                        median_reproj_error_px: Some(2.5),
                    }),
                    alignment_metrics: Some(AlignmentMetrics {
                        mode_used: ids::ALIGN_XFEAT_HOMOGRAPHY.to_string(),
                        mae_before: Some(10.0),
                        mae_after: self.mae_after,
                        inliers: Some(15),
                        total_matches: Some(20),
                        inlier_ratio: Some(0.75),
                        median_reproj_error_px: Some(2.5),
                        p95_reproj_error_px: Some(4.0),
                        max_displacement_px: Some(12.0),
                        quality_grade: AlignmentQualityGrade::Good,
                        reasons: Vec::new(),
                    }),
                    details: None,
                },
            })
        }
    }

    #[test]
    fn align_stage_direct_resize_fallback_isolates_metrics_and_no_mask_uses_threshold() {
        let base = RgbImage::from_pixel(64, 64, Rgb([10, 10, 10]));
        let top = RgbImage::from_pixel(64, 64, Rgb([10, 10, 10]));
        let bad_warped = RgbImage::from_pixel(64, 64, Rgb([200, 200, 200]));
        let page_id = make_record("raw", PathBuf::from("01.png")).page_id();
        let ctx = RunContext::new();

        let mut cfg = make_base_config();
        cfg.align.algorithm_id = ids::ALIGN_XFEAT_HOMOGRAPHY.to_string();

        let mut mock = BadXFeatMockAligner {
            warped: bad_warped.clone(),
            mae_after: 190.0,
        };
        let out = align_stage::align_and_refine_stage(
            &mut mock,
            &base,
            &top,
            &page_id,
            false,
            &cfg,
            &ctx,
        )
        .expect("fallback succeeds");

        assert_eq!(out.report.actual_algorithm, "direct_resize");
        assert!(out.report.fallback_reason.is_some());
        assert!(out.report.align_metrics.is_none());
        let am = out
            .report
            .alignment_metrics
            .expect("alignment_metrics present");
        assert!(am.inliers.is_none());
        assert!(am.total_matches.is_none());
        assert!(am.inlier_ratio.is_none());
        assert!(am.median_reproj_error_px.is_none());
        assert!(am.p95_reproj_error_px.is_none());
        assert!(am.max_displacement_px.is_none());

        // When uses_patch_reg == false (no_mask = true), custom align_review_mae_threshold is applied.
        let mut cfg_strict = make_base_config();
        cfg_strict.align.algorithm_id = ids::ALIGN_XFEAT_HOMOGRAPHY.to_string();
        cfg_strict.align.align_review_mae_threshold = 10.0;
        let mut mock_no_mask = BadXFeatMockAligner {
            warped: bad_warped,
            mae_after: 15.0,
        };
        let out_no_mask = align_stage::align_and_refine_stage(
            &mut mock_no_mask,
            &base,
            &top,
            &page_id,
            true,
            &cfg_strict,
            &ctx,
        )
        .expect("no_mask align succeeds");
        let am_no_mask = out_no_mask
            .report
            .alignment_metrics
            .expect("alignment_metrics present");
        assert_eq!(am_no_mask.quality_grade, AlignmentQualityGrade::Warning);
        assert!(am_no_mask.reasons.iter().any(|r| r.contains("10.00")));
        assert!(out_no_mask
            .report
            .warning_codes
            .iter()
            .any(|w| w == WARN_ALIGN_NEEDS_REVIEW));
    }
