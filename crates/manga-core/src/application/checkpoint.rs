use super::batch::PersistedPageEntry;
use crate::domain::{EngineError, ErrorCode, PageOutcomeStatus, PagePlan, PipelineStage};
use crate::split::compute_file_fingerprint;
use std::path::{Path, PathBuf};

pub fn verify_sources(page: &PagePlan) -> Result<(), EngineError> {
    for r in std::iter::once(&page.raw).chain(page.matched.iter()) {
        if let Some(expected) = &r.content_fingerprint {
            if compute_file_fingerprint(&r.path).as_ref().ok() != Some(expected) {
                return Err(EngineError::new(
                    PipelineStage::Scan,
                    ErrorCode::Io,
                    format!("源文件变化或不可读，请重新匹配: {}", r.path.display()),
                ));
            }
        }
    }
    Ok(())
}

// Bind both inputs and the files actually committed. A missing digest never authorizes skipping.
pub fn receipt(page: &PagePlan, root: &Path, paths: &[PathBuf]) -> Option<String> {
    let top = page.matched.as_ref()?;
    if paths.is_empty() {
        return None;
    }
    let mut key = format!(
        "v2:{:?}:{}:{:?}:{}:{}",
        page.raw.page_id(),
        page.raw.content_fingerprint.as_ref()?,
        top.page_id(),
        top.content_fingerprint.as_ref()?,
        page.no_mask
    );
    let root = root.canonicalize().ok()?;
    for path in paths {
        let real = path.canonicalize().ok()?;
        if !real.starts_with(&root) || !real.is_file() {
            return None;
        }
        key.push_str(&format!(
            ":{:?}:{}",
            real,
            compute_file_fingerprint(&real).ok()?
        ));
    }
    Some(key)
}

pub fn reusable(page: &PagePlan, root: &Path, entry: &PersistedPageEntry) -> bool {
    entry.page_id == page.raw.page_id()
        && matches!(entry.outcome.status, PageOutcomeStatus::Succeeded | PageOutcomeStatus::NeedsReview)
        && entry.input_fingerprint.is_some()
        && entry.input_fingerprint == receipt(page, root, &entry.output_paths)
}
