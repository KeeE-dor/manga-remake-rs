use crate::domain::{ids, EngineError, ErrorCode, PipelineStage};
use crate::ort_session::shared_env;
use crate::split::compute_file_fingerprint;
use ndarray::Array4;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{Outlet, Tensor, ValueType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActualDevice {
    DirectMl,
    CoreMl,
    Cpu,
    Unknown,
}

impl ActualDevice {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DirectMl => "DirectML",
            Self::CoreMl => "CoreML",
            Self::Cpu => "CPU",
            Self::Unknown => "Unknown",
        }
    }
}

impl fmt::Display for ActualDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorContract {
    pub name: String,
    pub rank: usize,
    pub expected_hw: Option<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub version: String,
    pub stage: PipelineStage,
    pub filename: String,
    pub input_contract: TensorContract,
    pub output_contract: TensorContract,
    pub expected_output_dim1: Option<usize>,
    pub preprocess_version: String,
    pub output_has_sigmoid: bool,
    pub available_devices: Vec<ActualDevice>,
    pub unavailable_reason: Option<String>,
}

pub fn matcher_resnet50_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: ids::MATCHER_RESNET50.to_string(),
        version: "1.0.0".to_string(),
        stage: PipelineStage::Match,
        filename: "matcher_resnet50.onnx".to_string(),
        input_contract: TensorContract {
            name: "input".to_string(),
            rank: 4,
            expected_hw: Some((224, 224)),
        },
        output_contract: TensorContract {
            name: "embedding".to_string(),
            rank: 2,
            expected_hw: None,
        },
        expected_output_dim1: Some(2048),
        preprocess_version: "imagenet_letterbox_rgb_v1".to_string(),
        output_has_sigmoid: false,
        available_devices: Vec::new(),
        unavailable_reason: None,
    }
}

pub fn bubble_unet_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: ids::MASK_BUBBLE_UNET.to_string(),
        version: "1.0.0".to_string(),
        stage: PipelineStage::Segment,
        filename: "bubble_unet.onnx".to_string(),
        input_contract: TensorContract {
            name: "input".to_string(),
            rank: 4,
            expected_hw: Some((512, 512)),
        },
        output_contract: TensorContract {
            name: "output".to_string(),
            rank: 4,
            expected_hw: Some((512, 512)),
        },
        expected_output_dim1: Some(1),
        preprocess_version: "imagenet_letterbox_rgb_v1".to_string(),
        output_has_sigmoid: true,
        available_devices: Vec::new(),
        unavailable_reason: None,
    }
}

pub fn ctd_descriptor()->ModelDescriptor{
    let mut d=bubble_unet_descriptor();
    d.id=ids::MASK_COMIC_TEXT_DETECTOR.into();
    d.filename="ctd.onnx".into();
    d.input_contract.name="images".into();
    d.input_contract.expected_hw=Some((1024,1024));
    d.output_contract.name="seg".into();
    d.output_contract.expected_hw=Some((1024,1024));
    d.preprocess_version="ctd_rgb_1024_v1".into();
    d
}
/// Note: if `dinov2_vits14.onnx` is exported at 518x518 via `scripts/export_models.py`,
/// `input_contract.expected_hw` must match the exported input dimensions.
pub fn dino_descriptor()->ModelDescriptor{
    let mut d=matcher_resnet50_descriptor();
    d.id=ids::MATCHER_DINOV2.into();
    d.filename="dinov2_vits14.onnx".into();
    d.input_contract.name="pixel_values".into();
    d.output_contract.name="last_hidden_state".into();
    d.output_contract.rank=3;
    d.expected_output_dim1=None;
    d.preprocess_version="dino_cls_224_v1".into();
    d
}

pub fn xfeat_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "xfeat.backbone".to_string(),
        version: "1.0.0".to_string(),
        stage: PipelineStage::Align,
        filename: "xfeat_backbone.onnx".to_string(),
        input_contract: TensorContract {
            name: "image".to_string(),
            rank: 4,
            expected_hw: None,
        },
        output_contract: TensorContract {
            name: "descriptors".to_string(),
            rank: 4,
            expected_hw: None,
        },
        expected_output_dim1: Some(64),
        preprocess_version: "imagenet_letterbox_rgb_v1".to_string(),
        output_has_sigmoid: false,
        available_devices: Vec::new(),
        unavailable_reason: None,
    }
}

pub fn descriptor_for_id(id: &str) -> Option<ModelDescriptor> {
    match id {
        ids::MATCHER_RESNET50 => Some(matcher_resnet50_descriptor()),
        ids::MATCHER_DINOV2 => Some(dino_descriptor()),
        ids::ALIGN_XFEAT_HOMOGRAPHY | ids::ALIGN_XFEAT_TPS => Some(xfeat_descriptor()),
        ids::MASK_COMIC_TEXT_DETECTOR => Some(ctd_descriptor()),
        ids::MASK_BUBBLE_UNET | ids::MASK_HYBRID_TEXT_BUBBLE => Some(bubble_unet_descriptor()),
        _ => None,
    }
}

/// Known exact byte sizes for pinned model weights (measured from workspace `models/`).
pub fn expected_model_size(name: &str) -> Option<u64> {
    match name {
        "bubble_unet.onnx" => Some(98_046_991),
        "ctd.onnx" => Some(94_669_756),
        "dinov2_vits14.onnx" => Some(88_513_997),
        "koharu.safetensors" => Some(186_458_372),
        "mangajanai_x2.onnx" => Some(67_191_396),
        "matcher_resnet50.onnx" => Some(93_950_654),
        "roma.pt" => Some(1_095_883_548),
        "xfeat_backbone.onnx" => Some(187_433),
        "xfeat_backbone.onnx.data" => Some(2_632_324),
        _ => None,
    }
}

pub(crate) fn expected_model_sha256(name: &str) -> Option<String> {
    let hashes = include_str!("../../../../scripts/models.sha256");
    hashes
        .lines()
        .filter_map(|l| l.split_once("  "))
        .find(|(_, f)| f.trim() == name)
        .map(|(h, _)| h.trim().to_ascii_lowercase())
}

pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(data);
    format!("{:x}", hash.finalize())
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or("model");
    let mut file = std::fs::File::open(path).map_err(|e| format!("{name} 打开失败: {e}"))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash).map_err(|e| format!("{name} 读取失败: {e}"))?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Pure integrity check verifying existence, exact byte size, and lowercase SHA-256 hex digest.
pub fn verify_weight_against(
    path: &Path,
    expected_size: u64,
    expected_sha256: &str,
) -> Result<(), String> {
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| "无效模型路径".to_string())?;
    if !path.is_file() {
        return Err(format!("{name} 缺失或不存在: {}", path.display()));
    }
    let metadata =
        std::fs::metadata(path).map_err(|e| format!("{name} 读取文件元数据失败: {e}"))?;
    let actual_size = metadata.len();
    if actual_size != expected_size {
        return Err(format!(
            "{name} 文件大小不符（实际 {actual_size} 字节，预期 {expected_size} 字节）"
        ));
    }
    let actual_hex = sha256_file(path)?;
    let expected_hex = expected_sha256.trim().to_ascii_lowercase();
    if actual_hex != expected_hex {
        return Err(format!(
            "{name} SHA-256 校验失败（文件可能已损坏，实际 {actual_hex}，预期 {expected_hex}）"
        ));
    }
    Ok(())
}

/// Pinned releases prevent incomplete downloads and incompatible exports from reaching ORT.
pub fn verify_weight(path: &Path) -> Result<(), String> {
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| "无效模型路径".to_string())?;
    if !path.is_file() {
        return Err(format!("{name} 缺失或不存在: {}", path.display()));
    }
    let expected = expected_model_sha256(name)
        .ok_or_else(|| format!("未登记的模型 {name}"))?;
    let expected_size =
        expected_model_size(name).ok_or_else(|| format!("未登记预期大小的模型 {name}"))?;
    verify_weight_against(path, expected_size, &expected)?;
    if name == "xfeat_backbone.onnx" {
        verify_weight(&path.with_file_name("xfeat_backbone.onnx.data"))?;
    }
    Ok(())
}

pub(crate) fn user_config_models_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(appdata).join("manga-remake-ui").join("models"));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(profile)
                    .join(".config")
                    .join("manga-remake-ui")
                    .join("models"),
            );
        }
        None
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("manga-remake-ui").join("models"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(home)
                    .join(".config")
                    .join("manga-remake-ui")
                    .join("models"),
            );
        }
        None
    }
}

/// Resolves a model filename strictly in priority order without relying on process CWD:
/// 1. Explicit `user_models_dir` (if provided)
/// 2. Executable sibling `<exe_dir>/models/` directory
/// 3. User config `<user_config_dir>/manga-remake-ui/models/` directory
/// 4. Development/test workspace `models/` directory (only when running tests or from `target/`)
pub fn resolve_model_path(filename: &str, user_models_dir: Option<&Path>) -> Option<PathBuf> {
    if filename.is_empty() {
        return None;
    }

    if let Some(dir) = user_models_dir {
        let candidate = dir.join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let candidate = exe_dir.join("models").join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Some(cfg_dir) = user_config_models_dir() {
        let candidate = cfg_dir.join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    // Only binaries inside this checkout's target directory (or unit tests) may use development weights.
    if !cfg!(test) {
        let build_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)?
            .join("target");
        if !std::env::current_exe().ok()?.starts_with(build_root) {
            return None;
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut cur = Some(manifest_dir.as_path());
    for _ in 0..4 {
        if let Some(dir) = cur {
            let candidate = dir.join("models").join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
            cur = dir.parent();
        } else {
            break;
        }
    }

    None
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionKey {
    pub model_id: String,
    pub file_fingerprint: String,
    pub prefer_gpu: bool,
}

impl SessionKey {
    pub fn from_path(
        model_id: impl Into<String>,
        model_path: &Path,
        prefer_gpu: bool,
    ) -> Result<Self, EngineError> {
        if !model_path.is_file() {
            return Err(EngineError::new(
                PipelineStage::Config,
                ErrorCode::MissingModel,
                format!("ONNX 模型文件不存在: {}", model_path.display()),
            ));
        }
        let fp = compute_file_fingerprint(model_path).map_err(|e| {
            EngineError::new(
                PipelineStage::Config,
                ErrorCode::MissingModel,
                format!("无法读取模型指纹 ({}): {e}", model_path.display()),
            )
            .with_source(e.to_string())
        })?;
        Ok(Self {
            model_id: model_id.into(),
            file_fingerprint: fp,
            prefer_gpu,
        })
    }
}

pub struct ManagedSession {
    pub key: SessionKey,
    pub model_path: PathBuf,
    pub session: Arc<Mutex<Session>>,
    pub actual_device: ActualDevice,
    pub device_warning: Option<String>,
    pub contract_summary: String,
    pub init_count: usize,
}

impl ManagedSession {
    pub fn diagnostic(&self) -> SessionDiagnostic {
        SessionDiagnostic {
            key: self.key.clone(),
            model_path: self.model_path.clone(),
            actual_device: self.actual_device,
            device_warning: self.device_warning.clone(),
            contract_summary: self.contract_summary.clone(),
            init_count: self.init_count,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionDiagnostic {
    pub key: SessionKey,
    pub model_path: PathBuf,
    pub actual_device: ActualDevice,
    pub device_warning: Option<String>,
    pub contract_summary: String,
    pub init_count: usize,
}

pub(crate) fn build_ort_session_with_device(
    model_path: &Path,
    stage: PipelineStage,
    prefer_gpu: bool,
) -> Result<(Session, ActualDevice, Option<String>), EngineError> {
    if !model_path.is_file() {
        return Err(EngineError::new(
            stage,
            ErrorCode::MissingModel,
            format!("ONNX 模型不存在: {}", model_path.display()),
        ));
    }

    let env = shared_env().map_err(|e| {
        EngineError::new(stage, ErrorCode::Other, format!("ONNX 环境初始化失败: {e}"))
    })?;

    #[cfg(not(windows))]
    {
        #[cfg(target_os = "macos")]
        if prefer_gpu {
            let coreml = ort::ep::CoreML::default().build().error_on_failure();
            let coreml_attempt = Session::builder(&env)
                .map_err(|e| e.to_string())
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string()))
                .and_then(|b| b.with_execution_providers([coreml]).map_err(|e| e.to_string()))
                .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));

            match coreml_attempt {
                Ok(session) => return Ok((session, ActualDevice::CoreMl, None)),
                Err(coreml_err) => {
                    let cpu_session = Session::builder(&env)
                        .map_err(|e| e.to_string())
                        .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string()))
                        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))
                        .map_err(|cpu_err| {
                            EngineError::new(
                                stage,
                                ErrorCode::InvalidShape,
                                format!(
                                    "加载模型失败 ({}): {}",
                                    model_path.display(),
                                    cpu_err
                                ),
                            )
                            .with_source(coreml_err.clone())
                            .with_source(cpu_err)
                        })?;
                    let warn = format!(
                        "请求 CoreML GPU，但初始化失败 ({coreml_err})，已如实回退至 CPU"
                    );
                    return Ok((cpu_session, ActualDevice::Cpu, Some(warn)));
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = prefer_gpu;
    }

    #[cfg(windows)]
    if prefer_gpu {
        let dml = ort::ep::DirectML::default().build().error_on_failure();
        let dml_attempt = Session::builder(&env)
            .map_err(|e| e.to_string())
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string()))
            .and_then(|b| b.with_execution_providers([dml]).map_err(|e| e.to_string()))
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));

        match dml_attempt {
            Ok(session) => return Ok((session, ActualDevice::DirectMl, None)),
            Err(dml_err) => {
                let cpu_session = Session::builder(&env)
                    .map_err(|e| e.to_string())
                    .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string()))
                    .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))
                    .map_err(|cpu_err| {
                        EngineError::new(
                            stage,
                            ErrorCode::InvalidShape,
                            format!(
                                "加载模型失败 ({}): {}",
                                model_path.display(),
                                cpu_err
                            ),
                        )
                        .with_source(dml_err.clone())
                        .with_source(cpu_err)
                    })?;
                let warn = format!(
                    "请求 DirectML GPU，但初始化失败 ({dml_err})，已如实回退至 CPU"
                );
                return Ok((cpu_session, ActualDevice::Cpu, Some(warn)));
            }
        }
    }

    let session = Session::builder(&env)
        .map_err(|e| e.to_string())
        .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string()))
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))
        .map_err(|e| {
            EngineError::new(
                stage,
                ErrorCode::InvalidShape,
                format!("加载模型失败 ({}): {e}", model_path.display()),
            )
            .with_source(e)
        })?;

    Ok((session, ActualDevice::Cpu, None))
}

fn tensor_dims(value_type: &ValueType) -> Option<Vec<i64>> {
    match value_type {
        ValueType::Tensor { shape, .. } => Some(shape.iter().copied().collect()),
        _ => None,
    }
}

fn validate_single_input(input: &Outlet, contract: &TensorContract, stage: PipelineStage) -> Result<String, EngineError> {
    if input.name() != contract.name {
        return Err(EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!(
                "输入张量名不匹配：期望 `{}`，实际 `{}`",
                contract.name,
                input.name()
            ),
        ));
    }
    let dims = tensor_dims(input.dtype()).ok_or_else(|| {
        EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!("输入 `{}` 不是张量类型", input.name()),
        )
    })?;
    if dims.len() != contract.rank {
        return Err(EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!(
                "输入 `{}` 维度阶数不匹配：期望 rank={}，实际 dims={dims:?}",
                input.name(),
                contract.rank
            ),
        ));
    }
    if let Some((eh, ew)) = contract.expected_hw {
        let ah = dims[dims.len() - 2];
        let aw = dims[dims.len() - 1];
        if (ah > 0 && ah as usize != eh) || (aw > 0 && aw as usize != ew) {
            return Err(EngineError::new(
                stage,
                ErrorCode::InvalidShape,
                format!(
                    "输入 `{}` HxW 不匹配：期望 ({eh}, {ew})，实际 ({ah}, {aw})",
                    input.name()
                ),
            ));
        }
    }
    Ok(format!("{}:{dims:?}", input.name()))
}

fn validate_single_output(
    output: &Outlet,
    contract: &TensorContract,
    expected_dim1: Option<usize>,
    stage: PipelineStage,
) -> Result<String, EngineError> {
    if output.name() != contract.name {
        return Err(EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!(
                "输出张量名不匹配：期望 `{}`，实际 `{}`",
                contract.name,
                output.name()
            ),
        ));
    }
    let dims = tensor_dims(output.dtype()).ok_or_else(|| {
        EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!("输出 `{}` 不是张量类型", output.name()),
        )
    })?;
    if dims.len() != contract.rank {
        return Err(EngineError::new(
            stage,
            ErrorCode::InvalidShape,
            format!(
                "输出 `{}` 维度阶数不匹配：期望 rank={}，实际 dims={dims:?}",
                output.name(),
                contract.rank
            ),
        ));
    }
    if let Some(d1) = expected_dim1 {
        let actual_d1 = dims[1];
        if actual_d1 > 0 && actual_d1 as usize != d1 {
            return Err(EngineError::new(
                stage,
                ErrorCode::InvalidShape,
                format!(
                    "输出 `{}` dim[1] 不匹配：期望 {d1}，实际 {actual_d1}",
                    output.name()
                ),
            ));
        }
    }
    if let Some((eh, ew)) = contract.expected_hw {
        let ah = dims[dims.len() - 2];
        let aw = dims[dims.len() - 1];
        if (ah > 0 && ah as usize != eh) || (aw > 0 && aw as usize != ew) {
            return Err(EngineError::new(
                stage,
                ErrorCode::InvalidShape,
                format!(
                    "输出 `{}` HxW 不匹配：期望 ({eh}, {ew})，实际 ({ah}, {aw})",
                    output.name()
                ),
            ));
        }
    }
    Ok(format!("{}:{dims:?}", output.name()))
}

pub fn validate_session_contracts(
    session: &Session,
    descriptor: &ModelDescriptor,
) -> Result<String, EngineError> {
    let input = session.inputs().first().ok_or_else(|| {
        EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 没有任何输入张量", descriptor.id),
        )
    })?;
    let output = session.outputs().iter().find(|o|o.name()==descriptor.output_contract.name).ok_or_else(|| {
        EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 没有任何输出张量", descriptor.id),
        )
    })?;

    let in_summary = validate_single_input(input, &descriptor.input_contract, descriptor.stage)?;
    let out_summary = validate_single_output(
        output,
        &descriptor.output_contract,
        descriptor.expected_output_dim1,
        descriptor.stage,
    )?;

    Ok(format!(
        "model={} v{} in=({}) out=({}) sigmoid={}",
        descriptor.id,
        descriptor.version,
        in_summary,
        out_summary,
        descriptor.output_has_sigmoid
    ))
}

fn run_smoke_inference(
    session: &mut Session,
    descriptor: &ModelDescriptor,
) -> Result<(), EngineError> {
    let (h, w) = descriptor.input_contract.expected_hw.unwrap_or((224, 224));
    let dummy = Array4::<f32>::zeros((1, 3, h, w));
    let input_tensor = Tensor::from_array(dummy).map_err(|e| {
        EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("构造试跑张量失败: {e}"),
        )
    })?;
    let outputs = session.run(ort::inputs![input_tensor]).map_err(|e| {
        EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 试跑推理失败: {e}", descriptor.id),
        )
    })?;
    if outputs.len() == 0 {
        return Err(EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 试跑无输出", descriptor.id),
        ));
    }
    let (shape, data) = outputs[descriptor.output_contract.name.as_str()].try_extract_tensor::<f32>().map_err(|e| {
        EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 试跑输出提取失败: {e}", descriptor.id),
        )
    })?;
    if descriptor.id == ids::MATCHER_DINOV2 && shape.as_ref()!=[1,257,384] {
        return Err(EngineError::new(descriptor.stage,ErrorCode::InvalidShape,"DINOv2 需要 257×384 token 张量"));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::new(
            descriptor.stage,
            ErrorCode::InvalidShape,
            format!("模型 `{}` 试跑输出包含非有限值 (NaN/Inf)", descriptor.id),
        ));
    }

    if let Some(d1) = descriptor.expected_output_dim1 {
        if shape.len() >= 2 && shape[1] != d1 as i64 {
            return Err(EngineError::new(
                descriptor.stage,
                ErrorCode::InvalidShape,
                format!(
                    "模型 `{}` 试跑输出 dim[1] 不符：期望 {d1}，实际 {}",
                    descriptor.id, shape[1]
                ),
            ));
        }
    }
    if descriptor.output_has_sigmoid {
        let min_v = data.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if min_v < -1e-4 || max_v > 1.0 + 1e-4 {
            return Err(EngineError::new(
                descriptor.stage,
                ErrorCode::InvalidShape,
                format!(
                    "模型 `{}` 声明已过 sigmoid，但试跑值域为 [{min_v:.4}, {max_v:.4}]",
                    descriptor.id
                ),
            ));
        }
    }
    Ok(())
}

/// Thread-safe ONNX session cache and lifecycle manager keyed by `(model_id, file_fingerprint, prefer_gpu)`.
pub struct SessionManager {
    cache: Mutex<HashMap<SessionKey, Arc<Mutex<ManagedSession>>>>,
    init_locks: Mutex<HashMap<SessionKey, Arc<Mutex<()>>>>,
    key_init_counts: Mutex<HashMap<SessionKey, usize>>,
    total_inits: AtomicUsize,
}

impl Default for SessionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionManager {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            init_locks: Mutex::new(HashMap::new()),
            key_init_counts: Mutex::new(HashMap::new()),
            total_inits: AtomicUsize::new(0),
        }
    }

    fn key_lock(&self, key: &SessionKey) -> Arc<Mutex<()>> {
        let mut locks = self.init_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            locks
                .entry(key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    pub fn get_or_load(
        &self,
        descriptor: &ModelDescriptor,
        model_path: &Path,
        prefer_gpu: bool,
        run_smoke_probe: bool,
    ) -> Result<Arc<Mutex<ManagedSession>>, EngineError> {
        let key = SessionKey::from_path(&descriptor.id, model_path, prefer_gpu)?;
        self.get_or_load_with_key(key, descriptor, model_path, run_smoke_probe)
    }

    pub fn get_or_load_with_key(
        &self,
        key: SessionKey,
        descriptor: &ModelDescriptor,
        model_path: &Path,
        run_smoke_probe: bool,
    ) -> Result<Arc<Mutex<ManagedSession>>, EngineError> {
        if let Some(existing) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            return Ok(existing);
        }

        let per_key_lock = self.key_lock(&key);
        let _guard = per_key_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Double-check after acquiring per-key initialization lock.
        if let Some(existing) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            return Ok(existing);
        }

        let (mut session, mut actual_device, mut device_warning) =
            build_ort_session_with_device(model_path, descriptor.stage, key.prefer_gpu)?;
        let contract_summary = validate_session_contracts(&session, descriptor)?;
        let is_gpu_ep = matches!(actual_device, ActualDevice::DirectMl | ActualDevice::CoreMl);
        if run_smoke_probe || descriptor.id == ids::MATCHER_DINOV2 || is_gpu_ep {
            if let Err(err)=run_smoke_inference(&mut session,descriptor){
                if !is_gpu_ep { return Err(err); }
                let failed_ep = actual_device.as_str();
                (session,actual_device,_)=build_ort_session_with_device(model_path,descriptor.stage,false)?;
                run_smoke_inference(&mut session,descriptor)?;
                device_warning=Some(format!("{failed_ep} 试跑失败，已回退 CPU: {err}"));
            }
        }

        self.total_inits.fetch_add(1, Ordering::Relaxed);
        let init_count = {
            let mut counts = self
                .key_init_counts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let entry = counts.entry(key.clone()).or_insert(0);
            *entry += 1;
            *entry
        };

        let managed = Arc::new(Mutex::new(ManagedSession {
            key: key.clone(),
            model_path: model_path.to_path_buf(),
            session: Arc::new(Mutex::new(session)),
            actual_device,
            device_warning,
            contract_summary,
            init_count,
        }));

        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, Arc::clone(&managed));

        Ok(managed)
    }

    pub fn release(&self, key: &SessionKey) -> bool {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
            .is_some()
    }

    pub fn release_all(&self) {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn reload(
        &self,
        key: &SessionKey,
        descriptor: &ModelDescriptor,
        model_path: &Path,
        run_smoke_probe: bool,
    ) -> Result<Arc<Mutex<ManagedSession>>, EngineError> {
        self.release(key);
        self.get_or_load_with_key(key.clone(), descriptor, model_path, run_smoke_probe)
    }

    pub fn init_count(&self, key: &SessionKey) -> usize {
        self.key_init_counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
            .unwrap_or(0)
    }

    pub fn total_init_count(&self) -> usize {
        self.total_inits.load(Ordering::Relaxed)
    }

    pub fn cached_count(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn session_diagnostics(&self) -> Vec<SessionDiagnostic> {
        let entries: Vec<Arc<Mutex<ManagedSession>>> = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        entries
            .into_iter()
            .filter_map(|m| m.lock().ok().map(|g| g.diagnostic()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Instant;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "manga_remake_t04_{}_{}",
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_missing_and_corrupted_model_rejected() {
        let mgr = SessionManager::new();
        let desc = matcher_resnet50_descriptor();

        let missing = Path::new("this_model_definitely_does_not_exist_t04.onnx");
        let err = match mgr.get_or_load(&desc, missing, false, false) {
            Ok(_) => panic!("missing model must return Err"),
            Err(e) => e,
        };
        assert_eq!(err.code, ErrorCode::MissingModel);
        assert_eq!(mgr.cached_count(), 0);

        let dir = temp_dir("corrupt");
        let corrupt_path = dir.join("corrupt.onnx");
        fs::write(&corrupt_path, b"not a valid onnx protobuf").expect("write corrupt");
        let err2 = match mgr.get_or_load(&desc, &corrupt_path, false, false) {
            Ok(_) => panic!("corrupt model must return Err"),
            Err(e) => e,
        };
        assert_eq!(err2.code, ErrorCode::InvalidShape);
        assert_eq!(mgr.cached_count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_reuse_ten_times_and_reload_and_wrong_model() {
        let Some(resnet_path) = resolve_model_path("matcher_resnet50.onnx", None) else {
            eprintln!("[T04] Skipping live ResNet50 reuse test: model not found");
            return;
        };

        let mgr = SessionManager::new();
        let resnet_desc = matcher_resnet50_descriptor();
        let key = SessionKey::from_path(&resnet_desc.id, &resnet_path, false).expect("key ok");

        for _ in 0..10 {
            let _sess = mgr
                .get_or_load_with_key(key.clone(), &resnet_desc, &resnet_path, false)
                .expect("load resnet50");
        }
        assert_eq!(mgr.init_count(&key), 1, "10 loads must reuse 1 session");
        assert_eq!(mgr.cached_count(), 1);

        // Wrong model shape/contract: pass matcher_resnet50.onnx as mask.bubble_unet.
        let unet_desc = bubble_unet_descriptor();
        let wrong_err = match mgr.get_or_load(&unet_desc, &resnet_path, false, false) {
            Ok(_) => panic!("resnet50 must be rejected for bubble_unet contract"),
            Err(e) => e,
        };
        assert_eq!(wrong_err.code, ErrorCode::InvalidShape);

        // Switching device preference creates a separate SessionKey.
        let key_gpu = SessionKey::from_path(&resnet_desc.id, &resnet_path, true).expect("gpu key");
        assert_ne!(key, key_gpu);

        // Reload increments init_count; release removes from cache.
        let _reloaded = mgr
            .reload(&key, &resnet_desc, &resnet_path, false)
            .expect("reload ok");
        assert_eq!(mgr.init_count(&key), 2);
        assert!(mgr.release(&key));
        assert_eq!(mgr.cached_count(), 0);
    }

    #[test]
    fn test_live_cpu_inference_resnet50_and_unet() {
        let mgr = SessionManager::new();

        if let Some(resnet_path) = resolve_model_path("matcher_resnet50.onnx", None) {
            let desc = matcher_resnet50_descriptor();
            let t0 = Instant::now();
            let managed = mgr
                .get_or_load(&desc, &resnet_path, false, true)
                .expect("load + smoke resnet50");
            let guard = managed.lock().expect("lock managed");
            let actual_device = guard.actual_device;
            let mut session = guard.session.lock().expect("lock ort session");
            let input = Array4::<f32>::zeros((1, 3, 224, 224));
            let tensor = Tensor::from_array(input).expect("tensor");
            let outputs = session.run(ort::inputs![tensor]).expect("run resnet50");
            let (shape, data) = outputs[0].try_extract_tensor::<f32>().expect("extract");
            assert_eq!(shape.as_ref(), &[1, 2048]);
            let norm: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "expected L2 norm ~1.0, got {norm}");
            eprintln!(
                "[T04] matcher_resnet50 device={actual_device} norm={norm:.6} elapsed={}ms",
                t0.elapsed().as_millis()
            );
        } else {
            eprintln!("[T04] matcher_resnet50.onnx not present; skipped live CPU check");
        }

        if let Some(unet_path) = resolve_model_path("bubble_unet.onnx", None) {
            let desc = bubble_unet_descriptor();
            let t0 = Instant::now();
            let managed = mgr
                .get_or_load(&desc, &unet_path, false, true)
                .expect("load + smoke unet");
            let guard = managed.lock().expect("lock managed");
            let actual_device = guard.actual_device;
            let mut session = guard.session.lock().expect("lock ort session");
            let input = Array4::<f32>::zeros((1, 3, 512, 512));
            let tensor = Tensor::from_array(input).expect("tensor");
            let outputs = session.run(ort::inputs![tensor]).expect("run unet");
            let (shape, data) = outputs[0].try_extract_tensor::<f32>().expect("extract");
            assert_eq!(shape.as_ref(), &[1, 1, 512, 512]);
            let min_v = data.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(min_v >= -1e-4 && max_v <= 1.0 + 1e-4, "range [{min_v}, {max_v}]");
            eprintln!(
                "[T04] bubble_unet device={actual_device} range=[{min_v:.4}, {max_v:.4}] elapsed={}ms",
                t0.elapsed().as_millis()
            );
        } else {
            eprintln!("[T04] bubble_unet.onnx not present; skipped live CPU check");
        }
    }

    #[test]
    fn test_verify_weight_against_cases() {
        use sha2::{Digest, Sha256};

        let dir = temp_dir("verify_weight");
        let file_path = dir.join("sample_model.onnx");
        let content = b"manga-remaker-phase2-integrity-check-payload";
        fs::write(&file_path, content).expect("write sample model");

        let mut hasher = Sha256::new();
        hasher.update(content);
        let lower_hex = format!("{:x}", hasher.finalize());
        let upper_hex = lower_hex.to_ascii_uppercase();
        let mixed_hex: String = lower_hex
            .chars()
            .enumerate()
            .map(|(i, c)| if i % 2 == 0 { c.to_ascii_uppercase() } else { c })
            .collect();
        let expected_size = content.len() as u64;

        // 1. Valid file + lowercase SHA-256 passes
        assert!(verify_weight_against(&file_path, expected_size, &lower_hex).is_ok());

        // 2. Valid file + uppercase / mixed-case SHA-256 passes
        assert!(verify_weight_against(&file_path, expected_size, &upper_hex).is_ok());
        assert!(verify_weight_against(&file_path, expected_size, &mixed_hex).is_ok());
        assert!(verify_weight_against(&file_path, expected_size, &format!("  {mixed_hex}\n")).is_ok());

        // 3. Same-length tampered content fails SHA-256 with filename and reason
        let mut tampered = content.to_vec();
        tampered[0] ^= 0xFF;
        fs::write(&file_path, &tampered).expect("write tampered");
        let err_sha = verify_weight_against(&file_path, expected_size, &lower_hex).unwrap_err();
        assert!(err_sha.contains("sample_model.onnx"), "got: {err_sha}");
        assert!(err_sha.contains("SHA-256"), "got: {err_sha}");

        // 4. Wrong size fails with filename and actual/expected sizes
        let err_size = verify_weight_against(&file_path, expected_size + 7, &lower_hex).unwrap_err();
        assert!(err_size.contains("sample_model.onnx"), "got: {err_size}");
        assert!(err_size.contains("大小"), "got: {err_size}");

        // 5. Missing file fails with filename and missing reason
        let missing_path = dir.join("missing_model.onnx");
        let err_missing = verify_weight_against(&missing_path, 123, &lower_hex).unwrap_err();
        assert!(err_missing.contains("missing_model.onnx"), "got: {err_missing}");
        assert!(err_missing.contains("缺失"), "got: {err_missing}");
        let err_verify_missing = verify_weight(&missing_path).unwrap_err();
        assert!(err_verify_missing.contains("missing_model.onnx"), "got: {err_verify_missing}");
        assert!(err_verify_missing.contains("缺失"), "got: {err_verify_missing}");

        let _ = fs::remove_dir_all(&dir);
    }
}
