pub mod adapters;
pub mod align;
pub mod application;
pub mod bootstrap;
pub mod color;
pub mod composite;
pub mod config;
pub mod domain;
pub mod filters;
pub mod mask_refine;
pub mod matcher;
pub mod nonrigid;
pub mod ort_session;
pub mod poisson;
pub mod ports;
pub mod ps_bridge;
pub mod psd_writer;
pub mod rename;
pub mod segment;
pub mod split;
pub mod upscale;

pub use application::{
    compute_algorithm_signature, compute_config_fingerprint, deserialize_persisted_job_record,
    execute_resumable_batch, filter_pages_for_resume, is_fatal_batch_error,
    load_persisted_job_record, page_plan_fingerprint_key, resolve_page_input_fingerprint,
    run_bounded_pipeline, run_serial_pipeline, save_persisted_job_record,
    select_failed_pages_for_retry, serialize_persisted_job_record, BatchExecutionReport,
    BatchLifecycleState, PersistedJobRecord, PersistedPageEntry, PipelineBudget, PipelinePageItem,
    PipelinePageResult, PipelineStats, ResumeSplit,
};
pub use adapters::{
    json_escape, resolve_layered_dir_base_image, CacheLookup, CacheMetrics,
    CachedFeatureExtractor, FeatureCacheConfig, FeatureCacheKey, FeatureCacheStore, ImageExporter,
    LayeredDirExporter, NativePsdExporter, PhotoshopExporter, PsBridgeFn, TempPathGuard,
};
pub use align::{
    align_image, evaluate_homography_quality, evaluate_tps_quality, match_descriptors_mnn,
    AlignQualityCheck, AlignQualityThresholds, AlignReport, CorrespondenceProvider,
    CorrespondenceResult, ExtractorCorrespondenceProvider, HomographyAligner, KeypointExtractor,
    KeypointSet, TpsAligner, XFeatOnnxExtractor,
};
pub use color::{align_image_color, is_gray_map};
pub use composite::{
    process_batch, process_batch_with_manifests, process_single_page, BatchProgress, PageResult,
    PageTask,
};
pub use config::{
    AlignMode, BlendMode, BlurFilterConfig, ColorLevelConfig, MatcherModel, OutputFormat,
    OutputMode, RemakeConfig, SegmentModel, UsmFilterConfig,
};
pub use filters::{apply_levels, contract_and_feather_mask, surface_blur, usm_sharpen};
pub use mask_refine::preserve_shared_lineart_and_borders;
pub use matcher::{
    assign_matches, compute_similarity_matrix, compute_similarity_matrix_with_diagnostics,
    greedy_match, hungarian_match, match_by_order, match_pages, AssignmentOptions,
    AssignmentStrategy, MatchItem, MatchProgress, MatchSource, MatchStats,
    ResNet50FeatureExtractor,
};
pub use ort_session::{build_session, CoreError};
pub use nonrigid::{refine_local_mesh, NonRigidRefineResult};
pub use poisson::poisson_blend;
pub use ps_bridge::export_via_photoshop;
pub use psd_writer::{
    inspect_psd_bytes, write_layered_psd, write_layered_psd_with_preview, PsdInspectedLayer,
    PsdInspection,
};
pub use rename::{
    batch_rename, execute_rename_pages, preflight_rename_plan, RenameAction, RenameItem,
    RenamePreflightConflict, RenameReport,
};
pub use segment::{
    extract_non_white_text_alpha, fuse_hybrid_text_bubble_mask, tiled_inference, ComicTextDetectorOnnx, DualTextMasks, MaskPredictor,
    ResNetUNetOnnx,
};
pub use split::{
    compute_file_fingerprint, load_page_rgb, natural_cmp, scan_pages, scan_pages_with_options,
    CropRegion, PageRef, ReadingDirection, ScanOptions, ScanResult,
};
pub use upscale::{collect_merged_rois, upscale_bubble_rois, RoiRect};
mod registration;

mod text_repair;
pub mod layout_worker;
pub mod overlay_quality;
pub mod project;
