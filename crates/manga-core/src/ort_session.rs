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

    #[cfg(windows)]
    if prefer_gpu {
        let mut dml = ort::ep::DirectML::default().build();
        if error_on_ep_failure {
            dml = dml.error_on_failure();
        }
        let dml_attempt = Session::builder(&env)
            .map_err(|e| e.to_string())
            .and_then(|b| {
                b.with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| e.to_string())
            })
            .and_then(|b| b.with_execution_providers([dml]).map_err(|e| e.to_string()))
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));

        match dml_attempt {
            Ok(session) => return Ok((session, DeviceKind::DirectMl, None)),
            Err(dml_err) => {
                let cpu_session = build_cpu_session(&env, model_path).map_err(|cpu_err| {
                    CoreError::Ort(format!("{dml_err}; CPU fallback: {cpu_err}"))
                })?;
                let warn =
                    format!("请求 DirectML GPU，但初始化失败 ({dml_err})，已如实回退至 CPU");
                return Ok((cpu_session, DeviceKind::Cpu, Some(warn)));
            }
        }
    }

    #[cfg(target_os = "macos")]
    if prefer_gpu {
        let mut coreml = ort::ep::CoreML::default().build();
        if error_on_ep_failure {
            coreml = coreml.error_on_failure();
        }
        let coreml_attempt = Session::builder(&env)
            .map_err(|e| e.to_string())
            .and_then(|b| {
                b.with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| e.to_string())
            })
            .and_then(|b| {
                b.with_execution_providers([coreml])
                    .map_err(|e| e.to_string())
            })
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));

        match coreml_attempt {
            Ok(session) => return Ok((session, DeviceKind::CoreMl, None)),
            Err(coreml_err) => {
                let cpu_session = build_cpu_session(&env, model_path).map_err(|cpu_err| {
                    CoreError::Ort(format!("{coreml_err}; CPU fallback: {cpu_err}"))
                })?;
                let warn =
                    format!("请求 CoreML GPU，但初始化失败 ({coreml_err})，已如实回退至 CPU");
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

