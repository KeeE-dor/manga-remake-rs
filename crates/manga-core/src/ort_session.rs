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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    DirectMl,
    CoreMl,
    Cpu,
}

fn build_cpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<Session, String> {
    Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))
}

#[cfg(windows)]
fn try_gpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<(Session, DeviceKind), String> {
    let dml = ort::ep::DirectML::default().build().error_on_failure();
    let session = Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|b| b.with_execution_providers([dml]).map_err(|e| e.to_string()))
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))?;
    Ok((session, DeviceKind::DirectMl))
}

#[cfg(target_os = "macos")]
fn try_gpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<(Session, DeviceKind), String> {
    let coreml = ort::ep::CoreML::default().build().error_on_failure();
    let session = Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|b| {
            b.with_execution_providers([coreml])
                .map_err(|e| e.to_string())
        })
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))?;
    Ok((session, DeviceKind::CoreMl))
}

pub fn build_session_with_device(
    model_path: &Path,
    prefer_gpu: bool,
    error_on_ep_failure: bool,
) -> Result<(Session, DeviceKind, Option<String>), CoreError> {
    if !model_path.is_file() {
        return Err(CoreError::InvalidInput(format!(
            "ONNX model not found: {}",
            model_path.display()
        )));
    }

    let env = shared_env()?;

    #[cfg(any(windows, target_os = "macos"))]
    if prefer_gpu {
        match try_gpu_session(&env, model_path) {
            Ok((session, kind)) => return Ok((session, kind, None)),
            Err(gpu_err) => {
                if error_on_ep_failure {
                    return Err(CoreError::Ort(format!("GPU EP 初始化失败: {gpu_err}")));
                }
                let cpu_session = build_cpu_session(&env, model_path).map_err(|cpu_err| {
                    CoreError::Ort(format!("{gpu_err}; CPU fallback: {cpu_err}"))
                })?;
                let warn =
                    format!("请求 GPU 执行提供程序，但初始化失败 ({gpu_err})，已如实回退至 CPU");
                return Ok((cpu_session, DeviceKind::Cpu, Some(warn)));
            }
        }
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    let _ = (prefer_gpu, error_on_ep_failure);

    let session = build_cpu_session(&env, model_path).map_err(CoreError::Ort)?;
    Ok((session, DeviceKind::Cpu, None))
}

pub fn build_session(model_path: &Path, use_directml: bool) -> Result<Session, CoreError> {
    let (session, _, warning) = build_session_with_device(model_path, use_directml, false)?;
    if let Some(warn) = warning {
        eprintln!("[ort_session] {warn}");
    }
    Ok(session)
}

