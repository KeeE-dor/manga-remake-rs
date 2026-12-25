pub mod config_v2;
pub mod error;
pub mod types;

pub use config_v2::{
    ids, migrate_legacy_config, AlignConfig, ConfigMigrationReport, ConfigV2,
    ConfigValidationError, EnhanceConfig, MatchConfig, MaskConfig, OutputConfig, RawConfigValue,
    ResourceConfig, CONFIG_V2_VERSION,
};
pub use error::{EngineError, ErrorCode, PipelineStage};
pub use types::{
    warning_requires_review, AlignMetrics, AlignmentMetrics, AlignmentQualityGrade, BatchSummary,
    ConflictPolicy, JobPlan, MatchCandidate, MatchDecision, MatchSource, MatchStatus, PageId,
    PageLayers, PageOutcome, PageOutcomeStatus, PagePlan, PageRecord, StageReport,
    WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW, WARN_MASK_EMPTY, WARN_MASK_EXCESSIVE_DIFF,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AlignMode, BlendMode, ColorLevelConfig, MatcherModel, OutputMode, RemakeConfig, SegmentModel};
    use crate::ort_session::CoreError;
    use crate::split::CropRegion;
    use image::{GrayImage, RgbImage};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn sample_page_id(root: &str, rel: &str) -> PageId {
        PageId {
            source_root_id: root.to_string(),
            relative_path: PathBuf::from(rel),
            region: CropRegion::Full,
        }
    }

    #[test]
    fn test_match_decision_invariants_no_score_for_manual_and_by_order() {
        let raw = sample_page_id("raw", "001.png");
        let cand = sample_page_id("cand", "001.png");

        let manual = MatchDecision::manual(
            raw.clone(),
            Some(cand.clone()),
            MatchStatus::Confirmed,
            Some("manual pick".to_string()),
        );
        assert_eq!(manual.source, MatchSource::Manual);
        assert!(manual.score.is_none());
        assert!(manual.locked);

        let by_order = MatchDecision::by_order(raw.clone(), Some(cand), None);
        assert_eq!(by_order.source, MatchSource::ByOrder);
        assert!(by_order.score.is_none());
        assert_eq!(by_order.status, MatchStatus::NeedsReview);
        assert!(!by_order.locked);

        let by_order_unmatched = MatchDecision::by_order(raw, None, Some("missing".to_string()));
        assert!(by_order_unmatched.score.is_none());
        assert_eq!(by_order_unmatched.status, MatchStatus::Unmatched);
    }

    #[test]
    fn test_batch_summary_count_conservation() {
        let outcomes = vec![
            PageOutcome {
                page_id: sample_page_id("raw", "1.png"),
                status: PageOutcomeStatus::Succeeded,
                output_paths: vec![],
                error_code: None,
                message: None,
                retryable: false,
                elapsed_ms: 10,
            },
            PageOutcome {
                page_id: sample_page_id("raw", "2.png"),
                status: PageOutcomeStatus::NeedsReview,
                output_paths: vec![],
                error_code: None,
                message: None,
                retryable: true,
                elapsed_ms: 12,
            },
            PageOutcome {
                page_id: sample_page_id("raw", "3.png"),
                status: PageOutcomeStatus::Failed,
                output_paths: vec![],
                error_code: Some(ErrorCode::MissingModel),
                message: Some("no model".to_string()),
                retryable: true,
                elapsed_ms: 2,
            },
            PageOutcome {
                page_id: sample_page_id("raw", "4.png"),
                status: PageOutcomeStatus::Skipped,
                output_paths: vec![],
                error_code: None,
                message: None,
                retryable: false,
                elapsed_ms: 0,
            },
            PageOutcome {
                page_id: sample_page_id("raw", "5.png"),
                status: PageOutcomeStatus::Cancelled,
                output_paths: vec![],
                error_code: Some(ErrorCode::Cancelled),
                message: None,
                retryable: true,
                elapsed_ms: 1,
            },
        ];

        let summary = BatchSummary::from_outcomes(&outcomes);
        assert_eq!(summary.total, 5);
        assert!(summary.is_balanced());
        assert!(summary.validate().is_ok());

        let broken = BatchSummary {
            total: 10,
            succeeded: 1,
            ..BatchSummary::default()
        };
        assert!(!broken.is_balanced());
        assert!(broken.validate().is_err());
    }

    #[test]
    fn test_page_layers_validate_geometry() {
        let ok = PageLayers {
            review_text: None,
            base: RgbImage::new(32, 24),
            top: RgbImage::new(32, 24),
            mask: Some(GrayImage::new(32, 24)),
            flattened: RgbImage::new(32, 24),
            reports: Vec::new(),
        };
        assert!(ok.validate_geometry().is_ok());

        let bad_mask = PageLayers {
            mask: Some(GrayImage::new(16, 24)),
            ..ok
        };
        let err = bad_mask.validate_geometry().expect_err("mask size mismatch");
        assert_eq!(err.code, ErrorCode::InvalidShape);
    }

    #[test]
    fn test_config_migration_is_idempotent_and_preserves_unknown_fields() {
        let legacy = RemakeConfig {
            matcher_model: MatcherModel::Dinov2,
            align_mode: AlignMode::Tps,
            segment_model: SegmentModel::ComicTextDetector,
            blend_mode: BlendMode::Poisson,
            output_mode: OutputMode::NativePsd,
            similar_threshold: 0.82,
            ..Default::default()
        };

        let mut unknown = BTreeMap::new();
        unknown.insert(
            "legacy_extra".to_string(),
            RawConfigValue::String("keep_me".to_string()),
        );
        unknown.insert("future_flag".to_string(), RawConfigValue::Bool(true));

        let report1 = migrate_legacy_config(&legacy, unknown.clone());
        assert_eq!(report1.migrated_from_version, 1);
        assert_eq!(report1.config.version, CONFIG_V2_VERSION);
        assert_eq!(report1.config.matching.matcher_id, ids::MATCHER_DINOV2);
        assert_eq!(report1.config.align.algorithm_id, ids::ALIGN_XFEAT_TPS);
        assert_eq!(report1.config.mask.model_id, ids::MASK_COMIC_TEXT_DETECTOR);
        assert_eq!(report1.config.output.blend_id, ids::BLEND_POISSON);
        assert_eq!(report1.config.output.exporter_id, ids::EXPORT_NATIVE_PSD);
        assert_eq!(report1.preserved_unknown_keys.len(), 2);
        assert_eq!(report1.config.unknown_fields, unknown);

        // Round-trip through legacy and migrate again -> identical config semantics.
        let roundtrip_legacy = report1.config.to_legacy();
        let report2 = migrate_legacy_config(&roundtrip_legacy, report1.config.unknown_fields.clone());
        assert_eq!(report1.config, report2.config);
    }

    #[test]
    fn test_config_v2_validation_catches_invalid_parameters() {
        let mut cfg = ConfigV2::default();
        assert!(cfg.validate().is_ok());

        cfg.matching.similar_threshold = 1.5;
        cfg.mask.tile_size = 32;
        cfg.enhance.color_level = ColorLevelConfig {
            black: 200,
            white: 100,
            gray: 0.0,
        };
        cfg.output.jpeg_quality = 0;
        cfg.mask.selection_feather = -1.0;
        cfg.output.output_root = Some(PathBuf::new());

        let errs = cfg.validate().expect_err("must reject invalid config");
        let fields: Vec<&str> = errs.iter().map(|e| e.field.as_str()).collect();
        assert!(fields.contains(&"matching.similar_threshold"));
        assert!(fields.contains(&"mask.tile_size"));
        assert!(fields.contains(&"enhance.color_level"));
        assert!(fields.contains(&"enhance.color_level.gray"));
        assert!(fields.contains(&"output.jpeg_quality"));
        assert!(fields.contains(&"mask.selection_feather"));
        assert!(fields.contains(&"output.output_root"));

        let mut overlap_cfg = ConfigV2::default();
        overlap_cfg.mask.tile_size = 128;
        overlap_cfg.mask.tile_overlap = 64;
        let overlap_errs = overlap_cfg
            .validate()
            .expect_err("overlap >= tile_size / 2 must fail");
        assert!(overlap_errs.iter().any(|e| e.field == "mask.tile_overlap"));
    }

    #[test]
    fn test_job_plan_snapshot_is_isolated_from_later_edits() {
        let mut live_cfg = ConfigV2::default();
        live_cfg.matching.similar_threshold = 0.77;
        let plan = JobPlan::new(
            "job_001",
            PathBuf::from("out"),
            live_cfg.clone(),
            BTreeMap::new(),
            Vec::new(),
            BTreeMap::new(),
            ConflictPolicy::FailOnConflict,
        );

        live_cfg.matching.similar_threshold = 0.99;
        assert!((plan.config_snapshot.matching.similar_threshold - 0.77).abs() < 1e-6);
        assert_eq!(plan.config_version, CONFIG_V2_VERSION);
    }

    #[test]
    fn test_engine_error_roundtrip_with_core_error() {
        let orig = EngineError::new(
            PipelineStage::Align,
            ErrorCode::InvalidShape,
            "bad tensor dims",
        )
        .with_page_id(sample_page_id("raw", "001.png"))
        .with_source("ort session failed");
        assert!(orig.to_string().contains("align:invalid_shape"));

        let core: CoreError = orig.into();
        let back: EngineError = core.into();
        assert_eq!(back.code, ErrorCode::InvalidShape);
        assert!(!back.source_chain.is_empty());
    }

    #[test]
    fn test_legacy_minimal_json_defaults_and_hybrid_roundtrip() {
        let minimal_legacy_json = r#"{
            "match_to_dir": "raw",
            "match_from_dir": "cand",
            "similar_threshold": 0.8
        }"#;
        let legacy: RemakeConfig =
            serde_json::from_str(minimal_legacy_json).expect("minimal legacy config deserializes");
        assert_eq!(legacy.match_to_dir, PathBuf::from("raw"));
        assert!((legacy.similar_threshold - 0.8).abs() < 1e-6);
        assert!(legacy.preserve_bubble_border);
        assert!(!legacy.enable_nonrigid_refine);
        assert!((legacy.align_review_mae_threshold - 28.0).abs() < 1e-6);
        assert_eq!(legacy.segment_model, SegmentModel::ResNetUNet);
        assert_eq!(legacy.tile_size, 1024);

        let minimal_v2_json = r#"{
            "matching": { "similar_threshold": 0.85 },
            "align": { "algorithm_id": "align.xfeat_homography" },
            "mask": { "model_id": "mask.hybrid_text_bubble" }
        }"#;
        let v2: ConfigV2 =
            serde_json::from_str(minimal_v2_json).expect("minimal v2 config deserializes");
        assert_eq!(v2.version, CONFIG_V2_VERSION);
        assert!((v2.matching.similar_threshold - 0.85).abs() < 1e-6);
        assert!(!v2.align.enable_nonrigid_refine);
        assert!((v2.align.align_review_mae_threshold - 28.0).abs() < 1e-6);
        assert!(v2.mask.preserve_bubble_border);
        assert_eq!(v2.mask.model_id, ids::MASK_HYBRID_TEXT_BUBBLE);

        let back_legacy = v2.to_legacy();
        assert_eq!(back_legacy.segment_model, SegmentModel::HybridTextBubble);
        let roundtrip_v2 = ConfigV2::from_legacy(&back_legacy);
        assert_eq!(roundtrip_v2.mask.model_id, ids::MASK_HYBRID_TEXT_BUBBLE);
        assert!(roundtrip_v2.mask.preserve_bubble_border);
        assert!(!roundtrip_v2.align.enable_nonrigid_refine);
        assert!((roundtrip_v2.align.align_review_mae_threshold - 28.0).abs() < 1e-6);

        assert!(warning_requires_review(WARN_ALIGN_NEEDS_REVIEW));
        assert!(warning_requires_review(WARN_ALIGN_FALLBACK));
        assert!(warning_requires_review(WARN_MASK_EMPTY));
        assert!(warning_requires_review(WARN_MASK_EXCESSIVE_DIFF));
        assert!(warning_requires_review("对齐需复核：MAE过高"));
        assert!(warning_requires_review("自动蒙版为空，保留底图，请人工复核"));
        assert!(!warning_requires_review("auto_gray_applied"));
    }

    #[test]
    fn test_overwrite_existing_remake_default_and_config_v2_json_roundtrip() {
        let legacy_default = RemakeConfig::default();
        assert!(!legacy_default.overwrite_existing_remake);

        let v2_default = ConfigV2::default();
        assert!(!v2_default.output.overwrite_existing_remake);

        let minimal_v2_json = r#"{}"#;
        let deserialized_default: ConfigV2 =
            serde_json::from_str(minimal_v2_json).expect("empty v2 json deserializes");
        assert!(!deserialized_default.output.overwrite_existing_remake);

        let mut v2_enabled = ConfigV2::default();
        v2_enabled.output.overwrite_existing_remake = true;
        let json = serde_json::to_string(&v2_enabled).expect("serialize ConfigV2");
        let parsed: ConfigV2 = serde_json::from_str(&json).expect("deserialize ConfigV2");
        assert!(parsed.output.overwrite_existing_remake);
        assert!(parsed.to_legacy().overwrite_existing_remake);
        assert!(ConfigV2::from_legacy(&parsed.to_legacy())
            .output
            .overwrite_existing_remake);
    }

    #[test]
    fn test_raw_and_top_recursive_roundtrip_and_legacy_fallback() {
        let mut legacy = RemakeConfig::default();
        assert!(legacy.match_to_son);
        assert!(legacy.match_from_son);

        legacy.match_to_son = false;
        legacy.match_from_son = true;
        let v2 = ConfigV2::from_legacy(&legacy);
        assert!(v2.matching.recursive);
        assert_eq!(v2.matching.raw_recursive, Some(false));
        assert_eq!(v2.matching.top_recursive, Some(true));

        let json = serde_json::to_string(&v2).expect("serialize ConfigV2");
        let parsed: ConfigV2 = serde_json::from_str(&json).expect("deserialize ConfigV2");
        assert_eq!(parsed.matching.raw_recursive, Some(false));
        assert_eq!(parsed.matching.top_recursive, Some(true));
        let back_legacy = parsed.to_legacy();
        assert!(!back_legacy.match_to_son);
        assert!(back_legacy.match_from_son);

        // Reverse combination
        legacy.match_to_son = true;
        legacy.match_from_son = false;
        let v2_rev = ConfigV2::from_legacy(&legacy);
        let parsed_rev: ConfigV2 =
            serde_json::from_str(&serde_json::to_string(&v2_rev).unwrap()).unwrap();
        let back_rev = parsed_rev.to_legacy();
        assert!(back_rev.match_to_son);
        assert!(!back_rev.match_from_son);

        // Legacy V2 JSON with only matching.recursive = false
        let legacy_v2_json = r#"{ "matching": { "recursive": false } }"#;
        let legacy_v2: ConfigV2 =
            serde_json::from_str(legacy_v2_json).expect("deserialize legacy ConfigV2");
        assert_eq!(legacy_v2.matching.raw_recursive, None);
        assert_eq!(legacy_v2.matching.top_recursive, None);
        let legacy_fallback = legacy_v2.to_legacy();
        assert!(!legacy_fallback.match_to_son);
        assert!(!legacy_fallback.match_from_son);
    }
}
