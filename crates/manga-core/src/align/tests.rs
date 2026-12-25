    use super::*;
    use crate::ports::Aligner;

    #[test]
    fn test_ransac_homography_recovers_matrix_with_outliers() {
        let h_true = Matrix3::new(
            1.05, 0.04, 18.0,
            -0.03, 0.98, -12.0,
            0.0001, -0.00005, 1.0,
        );

        let mut src = Vec::new();
        let mut dst = Vec::new();
        // 40 inliers
        for i in 0..40 {
            let x = (i % 8) as f64 * 45.0 + 20.0;
            let y = (i / 8) as f64 * 55.0 + 15.0;
            let p = [x, y];
            let q = apply_homography(&h_true, p).expect("valid projection");
            src.push(p);
            dst.push(q);
        }
        // 15 outliers
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
        for _ in 0..15 {
            src.push([rng.next_usize(400) as f64, rng.next_usize(400) as f64]);
            dst.push([rng.next_usize(400) as f64 + 120.0, rng.next_usize(400) as f64 - 80.0]);
        }

        let (h_est, inliers) = ransac_homography(&src, &dst, 1000, 5.0).expect("ransac ok");
        assert!(inliers.len() >= 40);

        let mut max_err = 0.0f64;
        for i in 0..40 {
            let q_est = apply_homography(&h_est, src[i]).expect("valid proj");
            let err = ((q_est[0] - dst[i][0]).powi(2) + (q_est[1] - dst[i][1]).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.0, "max reprojection error was {max_err}");
    }

    #[test]
    fn test_tps_fit_and_eval_error() {
        let deform = |p: [f64; 2]| -> [f64; 2] {
            let dx = 4.0 * (p[1] / 120.0).sin();
            let dy = 3.0 * (p[0] / 150.0).cos();
            [p[0] + dx, p[1] + dy]
        };

        let mut dst_pts = Vec::new();
        let mut src_pts = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let p = [gx as f64 * 40.0 + 10.0, gy as f64 * 40.0 + 10.0];
                dst_pts.push(p);
                src_pts.push(deform(p));
            }
        }

        let tps = TpsModel::fit(&dst_pts, &src_pts, TPS_LAMBDA).expect("tps fit ok");
        let mut max_err = 0.0f64;
        for (&p, &expected) in dst_pts.iter().zip(src_pts.iter()) {
            let got = tps.eval(p);
            let err = ((got[0] - expected[0]).powi(2) + (got[1] - expected[1]).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.5, "max TPS error was {max_err}");
    }

    #[test]
    fn test_direct_resize_matches_ref_dimensions_and_rejects_missing_xfeat_session() {
        let ref_img = RgbImage::new(320, 480);
        let top_img = RgbImage::from_pixel(200, 300, Rgb([100, 150, 200]));
        let report =
            align_image(&ref_img, &top_img, None, AlignMode::DirectResize).expect("direct ok");
        assert!(!report.fallback_used);
        assert_eq!(report.mode_used, AlignMode::DirectResize);
        assert_eq!(report.aligned_image.dimensions(), (320, 480));
        assert!(report.warning.is_none());

        assert!(align_image(&ref_img, &top_img, None, AlignMode::Homography).is_err());
        assert!(align_image(&ref_img, &top_img, None, AlignMode::Tps).is_err());
    }

    struct StubCorrespondenceProvider {
        result: CorrespondenceResult,
    }

    impl CorrespondenceProvider for StubCorrespondenceProvider {
        fn id(&self) -> &str {
            "provider.test_stub"
        }

        fn find_correspondences(
            &mut self,
            _base: &RgbImage,
            _top: &RgbImage,
            _ctx: &RunContext,
        ) -> Result<CorrespondenceResult, EngineError> {
            Ok(self.result.clone())
        }
    }

    fn median_error(errors: &mut [f64]) -> f64 {
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = errors.len();
        if n % 2 == 1 {
            errors[n / 2]
        } else {
            0.5 * (errors[n / 2 - 1] + errors[n / 2])
        }
    }

    #[test]
    fn test_t07_homography_held_out_control_points_under_1px() {
        let h_true = Matrix3::new(
            1.02, 0.03, 12.0,
            -0.02, 0.99, -8.0,
            0.00015, -0.00008, 1.0,
        );
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_0007);
        let mut fit_top = Vec::new();
        let mut fit_base = Vec::new();
        for _ in 0..32 {
            let p = [
                20.0 + rng.next_usize(360) as f64,
                20.0 + rng.next_usize(360) as f64,
            ];
            fit_top.push(p);
            fit_base.push(apply_homography(&h_true, p).expect("proj"));
        }

        // Held-out independent control points (never passed to RANSAC/DLT)
        let mut held_top = Vec::new();
        let mut held_base = Vec::new();
        for _ in 0..20 {
            let p = [
                30.0 + rng.next_usize(340) as f64,
                30.0 + rng.next_usize(340) as f64,
            ];
            held_top.push(p);
            held_base.push(apply_homography(&h_true, p).expect("proj"));
        }

        let (h_est, inliers) =
            ransac_homography(&fit_top, &fit_base, 1000, 3.0).expect("ransac ok");
        let check = evaluate_homography_quality(
            &h_est,
            &fit_top,
            &fit_base,
            &inliers,
            (400, 400),
            (400, 400),
            &AlignQualityThresholds::default(),
        );
        assert!(check.passed, "expected quality pass, got {:?}", check.reasons);

        let mut errs: Vec<f64> = held_top
            .iter()
            .zip(held_base.iter())
            .map(|(&pt, &pb)| {
                let est = apply_homography(&h_est, pt).expect("held proj");
                ((est[0] - pb[0]).powi(2) + (est[1] - pb[1]).powi(2)).sqrt()
            })
            .collect();
        let med = median_error(&mut errs);
        assert!(med <= 1.0, "held-out median error was {med:.4}px > 1.0px");
    }

    #[test]
    fn test_t07_tps_held_out_control_points_and_aligner() {
        // Non-rigid smooth deformation mapping base -> top
        let deform_base_to_top = |p: [f64; 2]| -> [f64; 2] {
            let dx = 5.0 * (p[1] / 80.0).sin();
            let dy = 4.0 * (p[0] / 90.0).cos();
            [p[0] + dx, p[1] + dy]
        };

        let mut fit_base = Vec::new();
        let mut fit_top = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let pb = [gx as f64 * 45.0 + 15.0, gy as f64 * 45.0 + 15.0];
                fit_base.push(pb);
                fit_top.push(deform_base_to_top(pb));
            }
        }

        // Held-out grid points halfway between training nodes
        let mut held_errs = Vec::new();
        let tps = TpsModel::fit(&fit_base, &fit_top, TPS_LAMBDA).expect("tps fit ok");
        for gy in 0..5 {
            for gx in 0..5 {
                let pb = [gx as f64 * 45.0 + 37.5, gy as f64 * 45.0 + 37.5];
                let expected = deform_base_to_top(pb);
                let got = tps.eval(pb);
                held_errs.push(((got[0] - expected[0]).powi(2) + (got[1] - expected[1]).powi(2)).sqrt());
            }
        }
        let med = median_error(&mut held_errs);
        assert!(med <= 1.5, "TPS held-out median error was {med:.4}px > 1.5px");

        // Image-level verification via TpsAligner
        let base = RgbImage::from_pixel(280, 280, Rgb([0, 0, 0]));
        let top = RgbImage::from_fn(280, 280, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let provider = Box::new(StubCorrespondenceProvider {
            result: CorrespondenceResult {
                kp_base_count: fit_base.len(),
                kp_top_count: fit_top.len(),
                pts_top: fit_top,
                pts_base: fit_base,
                device: "cpu".to_string(),
                warnings: Vec::new(),
            },
        });
        let thresholds = AlignQualityThresholds {
            ransac_reproj_thresh_px: 10.0,
            max_median_reproj_error_px: 2.0,
            ..Default::default()
        };
        let mut aligner = TpsAligner::new(provider, thresholds, false);
        let ctx = RunContext::new();
        let aligned = aligner.align(&base, &top, &ctx).expect("tps align ok");
        assert_eq!(aligned.image.dimensions(), (280, 280));
        assert_eq!(aligned.report.actual_algorithm, ids::ALIGN_XFEAT_TPS);
        assert!(aligned.report.fallback_reason.is_none());
        let m = aligned.report.align_metrics.expect("metrics present");
        assert!(m.inliers >= 16);
    }

    #[test]
    fn test_t07_quality_gates_reject_and_fallback_reports_honestly() {
        let base = RgbImage::from_pixel(200, 200, Rgb([10, 10, 10]));
        let top = RgbImage::from_pixel(200, 200, Rgb([220, 220, 220]));
        let ctx = RunContext::new();

        // 1. Blank page (0 keypoints / 0 matches)
        let blank_corr = CorrespondenceResult {
            kp_base_count: 0,
            kp_top_count: 0,
            pts_top: Vec::new(),
            pts_base: Vec::new(),
            device: "cpu".to_string(),
            warnings: Vec::new(),
        };
        let mut strict_blank = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: blank_corr.clone(),
            }),
            AlignQualityThresholds::default(),
            false,
        );
        let err = strict_blank
            .align(&base, &top, &ctx)
            .expect_err("blank page must fail");
        assert_eq!(err.code, ErrorCode::AlignmentFailed);

        // With allow_resize_fallback = true -> honest fallback report
        let mut fb_blank = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider { result: blank_corr }),
            AlignQualityThresholds::default(),
            true,
        );
        let fb = fb_blank.align(&base, &top, &ctx).expect("fallback ok");
        assert_eq!(fb.report.requested_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        assert_eq!(fb.report.actual_algorithm, ids::ALIGN_DIRECT_RESIZE);
        assert!(fb.report.fallback_reason.is_some());
        assert!(fb
            .report
            .warning_codes
            .iter()
            .any(|w| w == "align_fallback_to_resize"));
        assert!(fb
            .report
            .warning_codes
            .iter()
            .any(|w| w == "needs_review"));

        // 2. Collinear points
        let collinear: Vec<[f64; 2]> = (0..24).map(|i| [10.0 + i as f64 * 7.0, 50.0]).collect();
        let mut collinear_aligner = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: CorrespondenceResult {
                    kp_base_count: 24,
                    kp_top_count: 24,
                    pts_top: collinear.clone(),
                    pts_base: collinear,
                    device: "cpu".to_string(),
                    warnings: Vec::new(),
                },
            }),
            AlignQualityThresholds::default(),
            false,
        );
        assert_eq!(
            collinear_aligner.align(&base, &top, &ctx).unwrap_err().code,
            ErrorCode::AlignmentFailed
        );

        // 3. Extreme stretch (20x scale) and flip (reflection)
        let mut grid_top = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                grid_top.push([x as f64 * 30.0 + 20.0, y as f64 * 30.0 + 20.0]);
            }
        }
        let stretched_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [p[0] * 20.0, p[1] * 20.0]).collect();
        let flipped_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [200.0 - p[0], p[1]]).collect();
        let id_h = Matrix3::identity();
        let stretch_h = Matrix3::new(20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 1.0);
        let flip_h = Matrix3::new(-1.0, 0.0, 200.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let idx_all: Vec<usize> = (0..grid_top.len()).collect();
        assert!(
            !evaluate_homography_quality(
                &stretch_h,
                &grid_top,
                &stretched_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );
        assert!(
            !evaluate_homography_quality(
                &flip_h,
                &grid_top,
                &flipped_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );

        // 4. Out-of-bounds no overlap
        let oob_base: Vec<[f64; 2]> =
            grid_top.iter().map(|p| [p[0] + 1000.0, p[1] + 1000.0]).collect();
        let oob_h = Matrix3::new(1.0, 0.0, 1000.0, 0.0, 1.0, 1000.0, 0.0, 0.0, 1.0);
        assert!(
            !evaluate_homography_quality(
                &oob_h,
                &grid_top,
                &oob_base,
                &idx_all,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );

        // 5. Low inlier ratio (< 0.35)
        let partial_idx: Vec<usize> = (0..16).collect();
        let mut many_top = grid_top.clone();
        let mut many_base = grid_top.clone();
        for i in 0..40 {
            many_top.push([i as f64, 0.0]);
            many_base.push([0.0, i as f64]);
        }
        assert!(
            !evaluate_homography_quality(
                &id_h,
                &many_top,
                &many_base,
                &partial_idx,
                (200, 200),
                (200, 200),
                &AlignQualityThresholds::default(),
            )
            .passed
        );
    }

    #[test]
    fn test_t07_homography_aligner_wires_into_render_engine() {
        use crate::application::RenderEngine;
        use crate::domain::{ConfigV2, PagePlan, PageRecord};

        let mut pts_top = Vec::new();
        let mut pts_base = Vec::new();
        for y in 0..5 {
            for x in 0..5 {
                let p = [x as f64 * 20.0 + 10.0, y as f64 * 20.0 + 10.0];
                pts_top.push(p);
                pts_base.push([p[0] + 5.0, p[1] + 3.0]);
            }
        }
        let aligner = HomographyAligner::new(
            Box::new(StubCorrespondenceProvider {
                result: CorrespondenceResult {
                    kp_base_count: pts_base.len(),
                    kp_top_count: pts_top.len(),
                    pts_top,
                    pts_base,
                    device: "cpu".to_string(),
                    warnings: Vec::new(),
                },
            }),
            AlignQualityThresholds::default(),
            false,
        );
        let mut engine = RenderEngine::new(Box::new(aligner), None);

        let base = RgbImage::from_pixel(120, 120, Rgb([20, 20, 20]));
        let mut top = RgbImage::from_pixel(120, 120, Rgb([10, 10, 10]));
        top.put_pixel(30, 30, Rgb([250, 200, 150]));

        let rec = PageRecord {
            path: PathBuf::from("01.png"),
            region: CropRegion::Full,
            display_name: "01".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("01.png"),
            content_fingerprint: None,
        };
        let plan = PagePlan {
            raw: rec.clone(),
            matched: Some(rec),
            decision: None,
            no_mask: true,
        };
        let mut cfg = ConfigV2::default();
        cfg.mask.model_id = ids::MASK_BLANK_PROJECT.to_string();
        cfg.enhance.auto_color = false;
        cfg.enhance.auto_gray = false;
        cfg.enhance.blur_filter.radius = 0;
        cfg.enhance.usm_filter.quantity = 0.0;

        let layers = engine
            .render_page(&base, &top, &plan, &cfg, &RunContext::new())
            .expect("render_page with HomographyAligner ok");
        assert_eq!(layers.top.dimensions(), (120, 120));
        // (30, 30) in top shifted by (+5, +3) lands at (35, 33) in base
        assert_eq!(layers.top.get_pixel(35, 33), &Rgb([250, 200, 150]));
        assert_eq!(layers.reports[0].actual_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        assert!(layers.reports[0].align_metrics.is_some());
    }

    #[test]
    fn test_live_xfeat_onnx_homography_and_tps_alignment() {
        use crate::adapters::onnx::{resolve_model_path, xfeat_descriptor, SessionManager};

        let Some(model_path) = resolve_model_path("xfeat_backbone.onnx", None) else {
            eprintln!("skipping test_live_xfeat_onnx_homography_and_tps_alignment: xfeat_backbone.onnx not found");
            return;
        };
        let data_path = model_path.with_extension("onnx.data");
        if !data_path.is_file() {
            eprintln!("skipping test_live_xfeat_onnx_homography_and_tps_alignment: xfeat_backbone.onnx.data not found");
            return;
        }

        let (w, h) = (512u32, 512u32);
        let mut base = RgbImage::from_pixel(w, h, Rgb([242, 242, 242]));
        for y in 0..h {
            for x in 0..w {
                let mut v = 240i32;
                if ((24..=488).contains(&x) && (y == 24 || y == 25 || y == 487 || y == 488 || y == 256 || y == 257))
                    || ((24..=488).contains(&y) && (x == 24 || x == 25 || x == 487 || x == 488 || x == 256 || x == 257))
                {
                    v = 20;
                }
                let cell_x = x / 64;
                let cell_y = y / 64;
                let lx = (x % 64) as i32 - 32;
                let ly = (y % 64) as i32 - 32;
                let hash = ((cell_x * 37 + cell_y * 73 + 11) % 7) as i32;
                match hash {
                    0 => {
                        if lx.abs() + ly.abs() < 20 && (lx.abs() + ly.abs()) % 5 < 2 {
                            v = 35;
                        }
                    }
                    1 => {
                        let r2 = lx * lx + ly * ly;
                        if r2 < 420 && ((x + y) % 6 < 2) {
                            v = 45;
                        }
                    }
                    2 => {
                        if lx.abs() < 18 && ly.abs() < 18 && ((lx / 6 + ly / 6) & 1) == 0 {
                            v = 55;
                        }
                    }
                    3 => {
                        if ((lx - ly).abs() < 5 || (lx + ly).abs() < 5) && lx.abs() < 22 && ly.abs() < 22 {
                            v = 25;
                        }
                    }
                    4 => {
                        let r2 = lx * lx + ly * ly;
                        if (r2 - 320).abs() < 80 || (lx.abs() < 6 && ly.abs() < 22) {
                            v = 30;
                        }
                    }
                    5 => {
                        if ly.abs() < 20 && lx.abs() < 22 && ((x * 3 + y * 5) % 11 < 3) {
                            v = 50;
                        }
                    }
                    _ => {
                        if (lx.abs() < 20 && (ly == -12 || ly == 0 || ly == 12))
                            || (ly.abs() < 20 && (lx == -12 || lx == 12))
                        {
                            v = 40;
                        }
                    }
                }
                let u = v.clamp(0, 255) as u8;
                base.put_pixel(x, y, Rgb([u, u, u]));
            }
        }

        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let theta = 1.5_f64.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        let scale = 1.02_f64;
        let tx = 10.0_f64;
        let ty = -8.0_f64;
        let mut top = RgbImage::from_pixel(w, h, Rgb([242, 242, 242]));
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx - tx;
                let dy = y as f64 - cy - ty;
                let sx = (ct * dx + st * dy) / scale + cx;
                let sy = (-st * dx + ct * dy) / scale + cy;
                let px = sample_bilinear_rgb(&base, sx, sy);
                top.put_pixel(x, y, px);
            }
        }

        let unaligned_mae = sampled_g_mae(&base, &top);
        assert!(
            unaligned_mae > 10.0,
            "expected meaningful unaligned MAE, got {unaligned_mae}"
        );

        let desc = xfeat_descriptor();
        let ctx = RunContext::new();
        let mgr = SessionManager::new();

        let managed_h = mgr
            .get_or_load(&desc, &model_path, false, false)
            .expect("load verified xfeat session for homography");
        let extractor_h = XFeatOnnxExtractor::new(managed_h);
        let provider_h = ExtractorCorrespondenceProvider::new(Box::new(extractor_h), 0.85);
        let mut h_aligner = HomographyAligner::new(
            Box::new(provider_h),
            AlignQualityThresholds::default(),
            false,
        );
        let h_res = h_aligner
            .align(&base, &top, &ctx)
            .expect("live XFeat HomographyAligner should succeed without fallback");
        assert!(h_res.report.fallback_reason.is_none());
        assert_eq!(h_res.report.actual_algorithm, ids::ALIGN_XFEAT_HOMOGRAPHY);
        let h_am = h_res
            .report
            .alignment_metrics
            .as_ref()
            .expect("HomographyAligner must populate alignment_metrics");
        assert!(
            h_am.inliers.unwrap_or(0) >= 12,
            "expected >=12 homography inliers, got {:?}",
            h_am.inliers
        );
        assert!(h_am.total_matches.unwrap_or(0) >= h_am.inliers.unwrap_or(0));
        assert!(h_am.inlier_ratio.unwrap_or(0.0) > 0.0);
        assert!(h_am.median_reproj_error_px.is_some());
        assert!(h_am.p95_reproj_error_px.is_some());
        assert!(h_am.mae_before.is_some());
        assert!(
            h_am.mae_after < unaligned_mae * 0.6,
            "expected homography mae_after ({:.2}) < 60% of unaligned ({:.2})",
            h_am.mae_after,
            unaligned_mae
        );

        let managed_t = mgr
            .get_or_load(&desc, &model_path, false, false)
            .expect("load verified xfeat session for tps");
        let extractor_t = XFeatOnnxExtractor::new(managed_t);
        let provider_t = ExtractorCorrespondenceProvider::new(Box::new(extractor_t), 0.85);
        let mut t_aligner = TpsAligner::new(
            Box::new(provider_t),
            AlignQualityThresholds::default(),
            false,
        );
        let t_res = t_aligner
            .align(&base, &top, &ctx)
            .expect("live XFeat TpsAligner should succeed without fallback");
        assert!(t_res.report.fallback_reason.is_none());
        assert_eq!(t_res.report.actual_algorithm, ids::ALIGN_XFEAT_TPS);
        let t_am = t_res
            .report
            .alignment_metrics
            .as_ref()
            .expect("TpsAligner must populate alignment_metrics");
        assert!(
            t_am.inliers.unwrap_or(0) >= 12,
            "expected >=12 tps inliers, got {:?}",
            t_am.inliers
        );
        assert!(t_am.median_reproj_error_px.is_some());
        assert!(t_am.p95_reproj_error_px.is_some());
        assert!(t_am.mae_before.is_some());
        assert!(
            t_am.mae_after < unaligned_mae * 0.6,
            "expected tps mae_after ({:.2}) < 60% of unaligned ({:.2})",
            t_am.mae_after,
            unaligned_mae
        );
    }
