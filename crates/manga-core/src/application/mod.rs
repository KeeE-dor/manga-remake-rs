pub mod batch;
pub mod pipeline;
pub mod render;

pub use batch::{
    compute_algorithm_signature, compute_config_fingerprint, deserialize_persisted_job_record,
    execute_resumable_batch, filter_pages_for_resume, is_fatal_batch_error,
    load_persisted_job_record, page_plan_fingerprint_key, resolve_page_input_fingerprint,
    save_persisted_job_record, select_failed_pages_for_retry, serialize_persisted_job_record,
    BatchExecutionReport, BatchLifecycleState, BatchProgress, PageResult, PersistedJobRecord,
    PersistedPageEntry, ResumeSplit,
};
pub use pipeline::{
    run_bounded_pipeline, run_serial_pipeline, PipelineBudget, PipelinePageItem,
    PipelinePageResult, PipelineStats,
};
pub use render::{blend_soft_alpha_exact, DirectResizeAligner, RenderEngine};

pub mod checkpoint;
