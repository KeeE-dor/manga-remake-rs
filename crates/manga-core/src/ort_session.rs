use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("invalid path or metadata: {0}")]
    InvalidInput(String),
}

pub(crate) fn shared_env() -> Result<Arc<ort::environment::Environment>, CoreError> {
    static ENV: OnceLock<Result<Arc<ort::environment::Environment>, String>> = OnceLock::new();
    let res = ENV.get_or_init(|| {
        let env = ort::init()
            .with_name("manga-remake")
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(env))
    });
    match res {
        Ok(env) => Ok(Arc::clone(env)),
        Err(msg) => Err(CoreError::Ort(msg.clone())),
    }
}

pub fn build_session(model_path: &Path, use_directml: bool) -> Result<Session, CoreError> {
    if !model_path.exists() {
        return Err(CoreError::InvalidInput(format!(
            "ONNX model not found: {}",
            model_path.display()
        )));
    }

    let env = shared_env()?;

    let mut builder = Session::builder(&env)
        .map_err(|e| CoreError::Ort(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| CoreError::Ort(e.to_string()))?;

    #[cfg(windows)]
    if use_directml {
        let dml = ort::ep::DirectML::default().build();
        match builder.with_execution_providers([dml]) {
            Ok(b) => {
                builder = b;
            }
            Err(err) => {
                eprintln!(
                    "[ort_session] DirectML EP registration failed ({}), falling back to CPU",
                    err
                );
                builder = Session::builder(&env)
                    .map_err(|e| CoreError::Ort(e.to_string()))?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| CoreError::Ort(e.to_string()))?;
            }
        }
    }

    #[cfg(target_os = "macos")]
    if use_directml {
        let coreml = ort::ep::CoreML::default().build();
        match builder.with_execution_providers([coreml]) {
            Ok(b) => {
                builder = b;
            }
            Err(err) => {
                eprintln!(
                    "[ort_session] CoreML EP registration failed ({}), falling back to CPU",
                    err
                );
                builder = Session::builder(&env)
                    .map_err(|e| CoreError::Ort(e.to_string()))?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| CoreError::Ort(e.to_string()))?;
            }
        }
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    let _ = use_directml;

    builder
        .commit_from_file(model_path)
        .map_err(|e| CoreError::Ort(e.to_string()))
}
