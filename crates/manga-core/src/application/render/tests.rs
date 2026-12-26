    use super::*;
    use crate::domain::{AlignmentQualityGrade, ConflictPolicy, PageRecord, WARN_ALIGN_NEEDS_REVIEW};
    use crate::ports::OutputManifest;
    use crate::split::CropRegion;
    use image::Rgb;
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

    struct StubMaskModel {
        mask: GrayImage,
    }

    impl BubbleMaskModel for StubMaskModel {
        fn id(&self) -> &str {
            "mask.test_stub"
        }

        fn predict(
            &mut self,
            _base: &RgbImage,
            _config: &ConfigV2,
            _ctx: &RunContext,
        ) -> Result<(GrayImage, StageReport), EngineError> {
            Ok((
                self.mask.clone(),
                StageReport {
                    page_id: PageId {
                        source_root_id: String::new(),
                        relative_path: PathBuf::new(),
                        region: CropRegion::Full,
                    },
                    stage: PipelineStage::Segment,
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
            ))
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
        cfg.mask.model_id = ids::MASK_BUBBLE_UNET.to_string();
        cfg.enhance.auto_color = false;
        cfg.enhance.auto_gray = false;
        cfg.enhance.blur_filter.radius = 0;
        cfg.enhance.usm_filter.quantity = 0.0;
        cfg.mask.selection_contract = 0;
        cfg.mask.selection_feather = 0.0;
        cfg.mask.extract_non_white_text_alpha = false;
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

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &ctx)
            .expect("render ok");

        assert_eq!(layers.flattened.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(layers.flattened.get_pixel(1, 0), &Rgb([128, 128, 128]));
        assert_eq!(layers.flattened.get_pixel(2, 0), &Rgb([255, 255, 255]));
        // top layer must remain completely unblended
        for x in 0..3 {
            assert_eq!(layers.top.get_pixel(x, 0), &Rgb([255, 255, 255]));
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
        let mut engine = RenderEngine::with_direct_resize(None);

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
        let top = RgbImage::from_pixel(8, 8, Rgb([220, 220, 220]));
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(None);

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

        let mut mask = GrayImage::new(12, 12);
        mask.put_pixel(4, 4, Luma([255]));

        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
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
        let mut engine = RenderEngine::new(
            Box::new(FixedShiftAligner { dx: 2, dy: 1 }),
            Some(Box::new(StubMaskModel { mask })),
        );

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

        let mut mask = GrayImage::new(16, 16);
        for y in 4..12 {
            for x in 4..12 {
                mask.put_pixel(x, y, Luma([128]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", raw_path.clone()),
            matched: Some(make_record("cand", cand_path.clone())),
            decision: None,
            no_mask: false,
        };
        let cfg = make_base_config();
        let ctx = RunContext::new();
        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));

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
    fn test_mask_post_processing_and_auto_gray_conditions() {
        let base = RgbImage::from_pixel(16, 16, Rgb([120, 120, 120]));
        let top = RgbImage::from_pixel(16, 16, Rgb([240, 120, 60]));
        let mut mask = GrayImage::new(16, 16);
        for y in 2..14 {
            for x in 2..14 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let ctx = RunContext::new();

        // auto_gray enabled on gray base -> uniform gray top
        let mut cfg_gray = make_base_config();
        cfg_gray.enhance.auto_gray = true;
        let mut engine_gray =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_gray = engine_gray
            .render_page(&base, &top, &plan, &cfg_gray, &ctx)
            .expect("gray ok");
        let px = res_gray.top.get_pixel(8, 8);
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);

        // contract + feather enabled -> edges shrink/soften
        let mut cfg_cf = make_base_config();
        cfg_cf.mask.selection_contract = 2;
        cfg_cf.mask.selection_feather = 1.0;
        let mut engine_cf =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_cf = engine_cf
            .render_page(&base, &top, &plan, &cfg_cf, &ctx)
            .expect("contract+feather ok");
        let m_cf = res_cf.mask.expect("mask");
        assert!(m_cf.get_pixel(2, 2)[0] < 128);
        assert!(m_cf.get_pixel(8, 8)[0] > 200);

        // extract_non_white_text_alpha enabled -> runs without panic and produces same dimensions
        let mut cfg_ext = make_base_config();
        cfg_ext.mask.extract_non_white_text_alpha = true;
        let mut engine_ext =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_ext = engine_ext
            .render_page(&base, &top, &plan, &cfg_ext, &ctx)
            .expect("extract ok");
        assert_eq!(res_ext.mask.expect("mask").dimensions(), (16, 16));
    }
    #[test]
    fn hybrid_respects_extra_ink_switch() {
        let mut base=RgbImage::from_pixel(600,600,Rgb([255;3]));
        let mut top=base.clone();
        for y in 200..270 {for x in 200..205 {
            base[(x,y)]=Rgb([0;3]); top[(x+11,y)]=Rgb([0;3]);
        }}
        let plan=PagePlan{raw:make_record("raw","r.png".into()),matched:Some(make_record("top","t.png".into())),decision:None,no_mask:false};
        let mut cfg=make_base_config();
        cfg.mask.model_id=ids::MASK_HYBRID_TEXT_BUBBLE.into();
        let mut engine=RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel{mask:GrayImage::new(600,600)})));
        for enabled in [false,true] {
            cfg.mask.extract_non_white_text_alpha=enabled;
            let layers=engine.render_page(&base,&top,&plan,&cfg,&RunContext::new()).unwrap();
            let seg=layers.reports.iter().find(|r|r.stage==PipelineStage::Segment).unwrap();
            assert_eq!(seg.details.as_deref().unwrap().contains("extra_ink"),enabled);
        }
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
        cfg.mask.extract_non_white_text_alpha = true;
        if std::env::var_os("CHECK_LAYOUT").is_some(){
            cfg.mask.model_id=ids::MASK_HYBRID_TEXT_BUBBLE.into();
            cfg.mask.koharu_layout=true;
            cfg.mask.roma_refine=std::env::var_os("CHECK_ROMA").is_some();
        }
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
        if std::env::var_os("CHECK_LAYOUT").is_some(){
            let reference=layers.review_text.as_ref().unwrap();
            let mask=layers.mask.as_ref().unwrap();
            let mut changed=0;
            for (x,y,a) in mask.enumerate_pixels(){
                assert!(a[0]==0 || a[0]==255);
                assert_eq!(layers.flattened[(x,y)],if a[0]==0{base[(x,y)]}else{layers.top[(x,y)]});
                if a[0]>0{changed+=1;}
            }
            eprintln!("layout text={} overlay={} warnings={:?}",reference.iter().filter(|&&v|v>0).count(),changed,layers.reports.iter().flat_map(|r|&r.warning_codes).collect::<Vec<_>>());
            assert!(reference.iter().any(|&v|v>0) && changed>0);
        }
        if std::env::var_os("COMPARE_INK").is_some() {
            let mut off = cfg.clone();
            off.mask.extract_non_white_text_alpha = false;
            let old = engine.render_page(&base, &input, &plan, &off, &ctx).unwrap();
            let (mut removed, mut added) = ([0usize;3],[0usize;3]);
            for (x,y,p) in base.enumerate_pixels() {
                let q = layers.top[(x,y)][1];
                let counts = if p[1] < 90 && q > 205 { &mut removed }
                    else if p[1] > 205 && q < 90 { &mut added } else { continue };
                counts[0]+=1;
                counts[1]+=(old.flattened[(x,y)][1].abs_diff(q)<20) as usize;
                counts[2]+=(layers.flattened[(x,y)][1].abs_diff(q)<20) as usize;
            }
            eprintln!("coverage [total,off,on] dark_to_light {removed:?} light_to_dark {added:?}");
        }
        let mask = layers.mask.unwrap();
        let original = engine
            .mask_model
            .as_mut()
            .unwrap()
            .predict(&base, &cfg, &ctx)
            .unwrap()
            .0;
        let added = mask
            .iter()
            .zip(original.iter())
            .filter(|(m, o)| **m == 255 && **o == 0)
            .count();
        eprintln!(
            "mae {} -> {}, supplemental pixels {}",
            mae(&initial),
            mae(&layers.top),
            added
        );
        if base.dimensions() == (1762, 2500) {
            for (x0, y0, x1, y1) in [
                (995, 690, 1080, 1000),
                (1530, 685, 1725, 1040),
                (725, 1270, 920, 1660),
                (1460, 190, 1700, 600),
            ] {
                let (mut changed, mut kept, mut old, mut new) = (0, 0, 0u64, 0u64);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = base[(x, y)][1];
                        let q = layers.top[(x, y)][1];
                        old += p.abs_diff(initial[(x, y)][1]) as u64;
                        new += p.abs_diff(q) as u64;
                        if p.abs_diff(q) > 130 {
                            changed += 1;
                            if layers.flattened[(x, y)][1].abs_diff(q) < 20 {
                                kept += 1;
                            }
                        }
                    }
                }
                eprintln!(
                    "region {}: strong differences covered {}/{}; error {} -> {}",
                    x0, kept, changed, old, new
                );
            }
        }
        assert!(mae(&layers.top) < mae(&initial));
        assert!(added > 0 && added < mask.len() / 3);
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
        cfg.mask.model_id = ids::MASK_BUBBLE_UNET.to_string();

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
        let mut engine = RenderEngine::new(
            Box::new(FixedShiftAligner { dx: 0, dy: 0 }),
            Some(Box::new(StubMaskModel {
                mask: GrayImage::from_pixel(64, 64, Luma([255])),
            })),
        );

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
    fn test_render_pipeline_respects_preserve_bubble_border_toggle() {
        let (w, h) = (96, 96);
        let mut base = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
        let mut top = base.clone();
        let mut mask = GrayImage::new(w, h);

        // 3px black bubble outline [16..80, 16..80]
        for y in 16..80 {
            for x in 16..80 {
                if !(19..77).contains(&x) || !(19..77).contains(&y) {
                    base.put_pixel(x, y, Rgb([10, 10, 10]));
                    top.put_pixel(x, y, Rgb([14, 14, 14]));
                }
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Replaced text inside bubble
        for y in 36..56 {
            for x in 30..46 {
                base.put_pixel(x, y, Rgb([15, 15, 15]));
                top.put_pixel(x, y, Rgb([250, 250, 250]));
            }
            for x in 50..66 {
                base.put_pixel(x, y, Rgb([250, 250, 250]));
                top.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let ctx = RunContext::new();
        let mean_rect = |img: &GrayImage, x0: u32, y0: u32, x1: u32, y1: u32| -> f32 {
            let mut sum = 0u64;
            let mut n = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += u64::from(img.get_pixel(x, y)[0]);
                    n += 1;
                }
            }
            sum as f32 / n.max(1) as f32
        };

        // 1) preserve_bubble_border = true with good alignment -> protects border & records details
        let mut cfg_on = make_base_config();
        cfg_on.mask.preserve_bubble_border = true;
        let mut engine_on =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_on = engine_on
            .render_page(&base, &top, &plan, &cfg_on, &ctx)
            .expect("render on ok");
        let mask_on = res_on.mask.expect("mask on");
        let border_on = mean_rect(&mask_on, 20, 16, 76, 19);
        let text_on = mean_rect(&mask_on, 30, 36, 46, 56);
        assert!(border_on < 40.0, "expected protected border < 40, got {border_on}");
        assert!(text_on >= 200.0, "expected replaced text >= 200, got {text_on}");
        let seg_on = res_on
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            seg_on
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "expected border_lineart_protected in details, got {:?}",
            seg_on.details
        );

        // 2) preserve_bubble_border = false -> skips border protection
        let mut cfg_off = make_base_config();
        cfg_off.mask.preserve_bubble_border = false;
        let mut engine_off =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_off = engine_off
            .render_page(&base, &top, &plan, &cfg_off, &ctx)
            .expect("render off ok");
        let mask_off = res_off.mask.expect("mask off");
        let border_off = mean_rect(&mask_off, 20, 16, 76, 19);
        assert!(
            border_off >= 240.0,
            "expected unprotected border >= 240, got {border_off}"
        );
        let seg_off = res_off
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            !seg_off
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "did not expect border_lineart_protected when toggle is false"
        );

        // 3) preserve_bubble_border = true under poor_alignment (MAE > 32) -> skips protection
        let mut poor_top = RgbImage::from_pixel(w, h, Rgb([40, 40, 40]));
        for y in 16..80 {
            for x in 16..80 {
                if !(19..77).contains(&x) || !(19..77).contains(&y) {
                    poor_top.put_pixel(x, y, Rgb([14, 14, 14]));
                }
            }
        }
        let mut engine_poor =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_poor = engine_poor
            .render_page(&base, &poor_top, &plan, &cfg_on, &ctx)
            .expect("render poor ok");
        let align_poor = res_poor
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .and_then(|r| r.alignment_metrics.as_ref())
            .expect("alignment metrics");
        assert_eq!(align_poor.quality_grade, AlignmentQualityGrade::Poor);
        let mask_poor = res_poor.mask.expect("mask poor");
        let border_poor = mean_rect(&mask_poor, 20, 16, 76, 19);
        assert!(
            border_poor >= 240.0,
            "expected poor alignment to skip border protection, got {border_poor}"
        );
        let seg_poor = res_poor
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Segment)
            .expect("segment report");
        assert!(
            !seg_poor
                .details
                .as_deref()
                .unwrap_or("")
                .contains("border_lineart_protected"),
            "did not expect border_lineart_protected under poor alignment"
        );
    }

    #[test]
    fn test_render_pipeline_applies_nonrigid_refinement_when_enabled() {
        let (w, h) = (480u32, 480u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([238, 238, 238]));
        for y in 0..h {
            for x in 0..w {
                let mut v = 238i32;
                if x % 32 == 0 || y % 32 == 0 {
                    v = 40;
                } else if (x + y) % 29 == 0 {
                    v = 75;
                } else if ((x as i32 - y as i32).abs() % 37) == 0 {
                    v = 110;
                }
                let cx = (x % 64) as i32 - 32;
                let cy = (y % 64) as i32 - 32;
                if cx * cx + cy * cy < 120 && ((x / 64 + y / 64) % 2 == 0) {
                    v = 30;
                }
                let u = v.clamp(0, 255) as u8;
                base.put_pixel(x, y, Rgb([u, u, u]));
            }
        }

        let mut top = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fy = y as f32 / h as f32;
                let fx = x as f32 / w as f32;
                let dx = 6.0 * (std::f32::consts::PI * fy).sin() * (std::f32::consts::PI * fx).sin();
                let dy = 4.0 * (std::f32::consts::PI * fx).sin();
                let sx = (x as f32 - dx).clamp(0.0, (w - 1) as f32);
                let sy = (y as f32 - dy).clamp(0.0, (h - 1) as f32);
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let ax = sx - x0 as f32;
                let ay = sy - y0 as f32;
                let p00 = base.get_pixel(x0, y0);
                let p10 = base.get_pixel(x1, y0);
                let p01 = base.get_pixel(x0, y1);
                let p11 = base.get_pixel(x1, y1);
                let mut rgb = [0u8; 3];
                for c in 0..3 {
                    let v0 = p00[c] as f32 * (1.0 - ax) + p10[c] as f32 * ax;
                    let v1 = p01[c] as f32 * (1.0 - ax) + p11[c] as f32 * ax;
                    rgb[c] = (v0 * (1.0 - ay) + v1 * ay).round().clamp(0.0, 255.0) as u8;
                }
                top.put_pixel(x, y, Rgb(rgb));
            }
        }

        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mask = GrayImage::new(w, h);

        let mut cfg_enabled = make_base_config();
        cfg_enabled.align.enable_nonrigid_refine = true;
        let mut engine_enabled =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: mask.clone() })));
        let res_enabled = engine_enabled
            .render_page(&base, &top, &plan, &cfg_enabled, &RunContext::new())
            .expect("render with nonrigid enabled");
        let align_enabled = res_enabled
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report enabled");
        assert!(
            align_enabled
                .details
                .as_deref()
                .unwrap_or("")
                .contains("+nonrigid_mesh"),
            "expected +nonrigid_mesh in align details, got {:?}",
            align_enabled.details
        );
        let am_enabled = align_enabled
            .alignment_metrics
            .as_ref()
            .expect("alignment_metrics enabled");
        assert!(
            am_enabled.mae_after < am_enabled.mae_before.unwrap_or(f32::MAX),
            "expected mae_after ({:.2}) < mae_before ({:?})",
            am_enabled.mae_after,
            am_enabled.mae_before
        );

        let mut cfg_disabled = make_base_config();
        cfg_disabled.align.enable_nonrigid_refine = false;
        let mut engine_disabled =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res_disabled = engine_disabled
            .render_page(&base, &top, &plan, &cfg_disabled, &RunContext::new())
            .expect("render with nonrigid disabled");
        let align_disabled = res_disabled
            .reports
            .iter()
            .find(|r| r.stage == PipelineStage::Align)
            .expect("align report disabled");
        assert!(
            !align_disabled
                .details
                .as_deref()
                .unwrap_or("")
                .contains("+nonrigid_mesh"),
            "did not expect +nonrigid_mesh when disabled, got {:?}",
            align_disabled.details
        );
    }

    #[test]
    fn test_postprocess_applies_contract_and_feather_after_non_white_extraction() {
        let base = RgbImage::from_pixel(32, 32, Rgb([250, 250, 250]));
        let top = base.clone();
        let mut mask = GrayImage::new(32, 32);
        for y in 6..26 {
            for x in 6..26 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let plan = PagePlan {
            raw: make_record("raw", PathBuf::from("01.png")),
            matched: Some(make_record("cand", PathBuf::from("01.png"))),
            decision: None,
            no_mask: false,
        };
        let mut cfg = make_base_config();
        cfg.mask.extract_non_white_text_alpha = true;
        cfg.mask.selection_contract = 3;
        cfg.mask.selection_feather = 1.5;

        let mut engine = RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask })));
        let res = engine
            .render_page(&base, &top, &plan, &cfg, &RunContext::new())
            .expect("render ok");
        let out = res.mask.expect("mask present");
        assert_eq!(out.dimensions(), (32, 32));
        assert!(
            out.get_pixel(6, 16)[0] < 128,
            "expected contracted edge < 128, got {}",
            out.get_pixel(6, 16)[0]
        );
        assert!(
            out.get_pixel(16, 16)[0] > 200,
            "expected interior > 200, got {}",
            out.get_pixel(16, 16)[0]
        );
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
        cfg.output.blend_id = ids::BLEND_POISSON.to_string();

        let stub_mask = GrayImage::from_pixel(w, h, Luma([255]));
        let mut engine =
            RenderEngine::with_direct_resize(Some(Box::new(StubMaskModel { mask: stub_mask })));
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
