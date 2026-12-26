pub mod adapters;
pub mod align;
pub mod application;
pub mod blend;
pub mod bootstrap;
pub mod config;
pub mod domain;
pub mod matcher;
pub mod ort_session;
pub mod ports;
pub mod psd_writer;
pub mod rename;
pub mod segment;
pub mod split;

pub use application::{
    compute_algorithm_signature, compute_config_fingerprint, deserialize_persisted_job_record,
    execute_resumable_batch, filter_pages_for_resume, is_fatal_batch_error,
    load_persisted_job_record, page_plan_fingerprint_key, resolve_page_input_fingerprint,
    run_bounded_pipeline, run_serial_pipeline, save_persisted_job_record,
    select_failed_pages_for_retry, serialize_persisted_job_record, BatchExecutionReport,
    BatchLifecycleState, BatchProgress, PageResult, PersistedJobRecord, PersistedPageEntry,
    PipelineBudget, PipelinePageItem, PipelinePageResult, PipelineStats, ResumeSplit,
};
pub use adapters::{
    json_escape, resolve_layered_dir_base_image, CacheLookup, CacheMetrics,
    CachedFeatureExtractor, FeatureCacheConfig, FeatureCacheKey, FeatureCacheStore, ImageExporter,
    LayeredDirExporter, NativePsdExporter, TempPathGuard,
};
pub use align::{
    align_image, evaluate_homography_quality, evaluate_tps_quality, match_descriptors_mnn,
    AlignQualityCheck, AlignQualityThresholds, AlignReport, CorrespondenceProvider,
    CorrespondenceResult, ExtractorCorrespondenceProvider, HomographyAligner, KeypointExtractor,
    KeypointSet, TpsAligner, XFeatOnnxExtractor,
};
pub use config::{
    AlignMode, BlendMode, MatcherModel, OutputFormat, OutputMode, RemakeConfig, SegmentModel,
};
pub use domain::types::MatchSource;
pub use matcher::{
    assign_matches, compute_similarity_matrix, compute_similarity_matrix_with_diagnostics,
    greedy_match, hungarian_match, match_by_order, AssignmentOptions,
    AssignmentStrategy, MatchItem, MatchProgress, MatchStats,
    ResNet50FeatureExtractor,
};
pub use ort_session::{build_session, CoreError};
pub use psd_writer::{
    inspect_psd_bytes, write_layered_psd, write_layered_psd_with_preview, PsdInspectedLayer,
    PsdInspection,
};
pub use rename::{
    batch_rename, execute_rename_pages, preflight_rename_plan, RenameAction, RenameItem,
    RenamePreflightConflict, RenameReport,
};
pub use segment::{union_gray_masks, ComicTextDetectorOnnx, DualTextMasks};
pub use split::{
    compute_file_fingerprint, load_page_rgb, natural_cmp, scan_pages, scan_pages_with_options,
    CropRegion, PageRef, ReadingDirection, ScanOptions, ScanResult,
};
mod registration;

pub mod layout_worker;
pub mod model_download;
pub mod overlay_quality;
pub mod project;
