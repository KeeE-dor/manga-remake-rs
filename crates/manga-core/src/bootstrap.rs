use crate::adapters::onnx::{
    bubble_unet_descriptor, matcher_resnet50_descriptor, resolve_model_path, xfeat_descriptor,
    ActualDevice,
    ManagedSession, SessionManager,
};
use crate::adapters::{
    ImageExporter, LayeredDirExporter, MaskPredictorAdapter, NativePsdExporter,
};
use crate::application::{DirectResizeAligner, RenderEngine};
use crate::domain::{ids, ConfigV2, EngineError, ErrorCode, PipelineStage};
use crate::ports::{BubbleMaskModel, Exporter};
use crate::segment::ResNetUNetOnnx;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub type HybridModelsResult = (
    Option<Box<dyn BubbleMaskModel>>,
    Option<crate::segment::ComicTextDetectorOnnx>,
    Vec<String>,
);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapabilityStatus {
    VerifiedFile { model_path: PathBuf },
    Available {
        actual_device: ActualDevice,
        model_path: PathBuf,
    },
    Unavailable {
        reason: String,
    },
}

impl CapabilityStatus {
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. } | Self::VerifiedFile { .. })
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        match self {
            Self::Unavailable { reason } => Some(reason.as_str()),
            Self::Available { .. } | Self::VerifiedFile { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgorithmCapability {
    pub id: String,
    pub display_name: String,
    pub stage: PipelineStage,
    pub version: String,
    pub status: CapabilityStatus,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CapabilityRegistry {
    capabilities: Vec<AlgorithmCapability>,
}

impl CapabilityRegistry {
    pub fn new(capabilities: Vec<AlgorithmCapability>) -> Self {
        Self { capabilities }
    }

    pub fn all(&self) -> &[AlgorithmCapability] {
        &self.capabilities
    }

    pub fn get(&self, id: &str) -> Option<&AlgorithmCapability> {
        self.capabilities.iter().find(|c| c.id == id)
    }

    pub fn is_available(&self, id: &str) -> bool {
        self.get(id)
            .map(|c| c.status.is_available())
            .unwrap_or(false)
    }

    pub fn unavailable_reason(&self, id: &str) -> Option<&str> {
        self.get(id).and_then(|c| c.status.unavailable_reason())
    }

    pub fn ensure_available(&self, id: &str, stage: PipelineStage) -> Result<&AlgorithmCapability, EngineError> {
        let Some(cap) = self.get(id) else {
            return Err(EngineError::new(
                stage,
                ErrorCode::MissingModel,
                format!("未知算法能力 ID: {id}"),
            ));
        };
        match &cap.status {
            CapabilityStatus::Available { .. } | CapabilityStatus::VerifiedFile { .. } => Ok(cap),
            CapabilityStatus::Unavailable { reason } => Err(EngineError::new(
                stage,
                ErrorCode::MissingModel,
                format!("{} 暂不可用：{reason}", cap.display_name),
            )),
        }
    }

    /// Lazy-loads or reuses a matcher ONNX session only when the Match stage is invoked.
    pub fn load_matcher_session(
        &self,
        manager: &SessionManager,
        matcher_id: &str,
        user_models_dir: Option<&Path>,
        prefer_gpu: bool,
    ) -> Result<Arc<Mutex<ManagedSession>>, EngineError> {
        self.ensure_available(matcher_id, PipelineStage::Match)?;
        match matcher_id {
            ids::MATCHER_RESNET50 | ids::MATCHER_DINOV2 => {
                let desc = crate::adapters::onnx::descriptor_for_id(matcher_id).unwrap();
                let path = resolve_model_path(&desc.filename, user_models_dir).ok_or_else(|| {
                    EngineError::new(
                        PipelineStage::Match,
                        ErrorCode::MissingModel,
                        format!("找不到模型文件: {}", desc.filename),
                    )
                })?;
                manager.get_or_load(&desc, &path, prefer_gpu, false)
            }
            _ => Err(EngineError::new(
                PipelineStage::Match,
                ErrorCode::MissingModel,
                format!("匹配模型 `{matcher_id}` 暂未接入"),
            )),
        }
    }

    /// Lazy-loads or reuses a bubble segmentation model only when the Segment stage is invoked.
    pub fn load_bubble_mask_model(
        &self,
        manager: &SessionManager,
        mask_id: &str,
        user_models_dir: Option<&Path>,
        prefer_gpu: bool,
    ) -> Result<Box<dyn BubbleMaskModel>, EngineError> {
        self.ensure_available(mask_id, PipelineStage::Segment)?;
        match mask_id {
            ids::MASK_BUBBLE_UNET | ids::MASK_COMIC_TEXT_DETECTOR => {
                let desc = crate::adapters::onnx::descriptor_for_id(mask_id).unwrap();
                let path = resolve_model_path(&desc.filename, user_models_dir).ok_or_else(|| {
                    EngineError::new(
                        PipelineStage::Segment,
                        ErrorCode::MissingModel,
                        format!("找不到模型文件: {}", desc.filename),
                    )
                })?;
                let managed = manager.get_or_load(&desc, &path, prefer_gpu, false)?;
                let (ort_session, actual_device, device_warning) = {
                    let g = managed.lock().map_err(|e| {
                        EngineError::new(
                            PipelineStage::Segment,
                            ErrorCode::Other,
                            format!("锁定托管会话失败: {e}"),
                        )
                    })?;
                    (
                        Arc::clone(&g.session),
                        g.actual_device,
                        g.device_warning.clone(),
                    )
                };
                if mask_id == ids::MASK_COMIC_TEXT_DETECTOR {
                    return Ok(Box::new(MaskPredictorAdapter::new(
                        ids::MASK_COMIC_TEXT_DETECTOR,
                        actual_device,
                        device_warning,
                        crate::segment::ComicTextDetectorOnnx::new(ort_session),
                    )));
                }
                let inner = ResNetUNetOnnx::new(ort_session);
                Ok(Box::new(MaskPredictorAdapter::new(
                    ids::MASK_BUBBLE_UNET,
                    actual_device,
                    device_warning,
                    inner,
                )))
            }
            ids::MASK_HYBRID_TEXT_BUBBLE => Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::InvalidConfig,
                "HybridTextBubble 需要同时加载 ctd.onnx 与 bubble_unet.onnx，请使用 load_hybrid_models，禁止以单一模型冒充",
            )),
            _ => Err(EngineError::new(
                PipelineStage::Segment,
                ErrorCode::MissingModel,
                format!("蒙版模型 `{mask_id}` 暂未接入"),
            )),
        }
    }

    /// Loads both UNet bubble model and ComicTextDetector for `MASK_HYBRID_TEXT_BUBBLE`.
    /// Fails explicitly if either file is missing or fails integrity verification (no silent fallback).
    pub fn load_hybrid_models(
        &self,
        manager: &SessionManager,
        user_models_dir: Option<&Path>,
        prefer_gpu: bool,
    ) -> Result<HybridModelsResult, EngineError> {
        self.ensure_available(ids::MASK_HYBRID_TEXT_BUBBLE, PipelineStage::Segment)?;
        let unet_desc = bubble_unet_descriptor();
        let ctd_desc = crate::adapters::onnx::ctd_descriptor();

        let unet_path = verify_optional_model_file(&unet_desc.filename, user_models_dir).map_err(
            |reason| {
                EngineError::new(
                    PipelineStage::Segment,
                    if reason.contains("缺失") {
                        ErrorCode::MissingModel
                    } else {
                        ErrorCode::InvalidShape
                    },
                    format!("HybridTextBubble 加载 {} 失败：{reason}", unet_desc.filename),
                )
            },
        )?;
        let ctd_path = verify_optional_model_file(&ctd_desc.filename, user_models_dir).map_err(
            |reason| {
                EngineError::new(
                    PipelineStage::Segment,
                    if reason.contains("缺失") {
                        ErrorCode::MissingModel
                    } else {
                        ErrorCode::InvalidShape
                    },
                    format!("HybridTextBubble 加载 {} 失败：{reason}", ctd_desc.filename),
                )
            },
        )?;

        let unet_managed = manager.get_or_load(&unet_desc, &unet_path, prefer_gpu, false)?;
        let (ort_session, actual_device, device_warning) = {
            let g = unet_managed.lock().map_err(|e| {
                EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::Other,
                    format!("锁定托管会话失败: {e}"),
                )
            })?;
            (
                Arc::clone(&g.session),
                g.actual_device,
                g.device_warning.clone(),
            )
        };
        let unet_model = Box::new(MaskPredictorAdapter::new(
            ids::MASK_BUBBLE_UNET,
            actual_device,
            device_warning,
            ResNetUNetOnnx::new(ort_session),
        )) as Box<dyn BubbleMaskModel>;

        let ctd_managed = manager.get_or_load(&ctd_desc, &ctd_path, prefer_gpu, false)?;
        let ctd_session = {
            let g = ctd_managed.lock().map_err(|e| {
                EngineError::new(
                    PipelineStage::Segment,
                    ErrorCode::Other,
                    format!("锁定托管会话失败: {e}"),
                )
            })?;
            Arc::clone(&g.session)
        };
        let ctd_model = crate::segment::ComicTextDetectorOnnx::new(ctd_session);

        Ok((Some(unet_model), Some(ctd_model), Vec::new()))
    }

    /// Constructs a `RenderEngine` from the capability registry without leaking ORT sessions to UI.
    pub fn build_render_engine(
        &self,
        manager: &SessionManager,
        config: &ConfigV2,
        no_mask: bool,
        user_models_dir: Option<&Path>,
    ) -> Result<RenderEngine<'static>, EngineError> {
        let aligner: Box<dyn crate::ports::Aligner> =
            match config.align.algorithm_id.as_str() {
                ids::ALIGN_DIRECT_RESIZE => Box::new(DirectResizeAligner),
                ids::ALIGN_XFEAT_HOMOGRAPHY | ids::ALIGN_XFEAT_TPS => {
                    use crate::align::*;
                    let id = config.align.algorithm_id.as_str();
                    self.ensure_available(id, PipelineStage::Align)?;
                    let path = resolve_model_path("xfeat_backbone.onnx", user_models_dir)
                        .ok_or_else(|| {
                            EngineError::new(
                                PipelineStage::Align,
                                ErrorCode::MissingModel,
                                "XFeat 文件缺失",
                            )
                        })?;
                    let desc = xfeat_descriptor();
                    let managed =
                        manager.get_or_load(&desc, &path, config.resource.use_gpu_directml, false)?;
                    let extractor = XFeatOnnxExtractor::new(managed);
                    let device = extractor.actual_device_name();
                    let provider = Box::new(
                        ExtractorCorrespondenceProvider::new(Box::new(extractor), 0.85)
                            .with_device(device),
                    );
                    if id == ids::ALIGN_XFEAT_TPS {
                        Box::new(TpsAligner::new(provider, Default::default(), true))
                    } else {
                        Box::new(HomographyAligner::new(provider, Default::default(), true))
                    }
                }
                other => {
                    return Err(EngineError::new(
                        PipelineStage::Align,
                        ErrorCode::MissingModel,
                        format!("对齐算法 `{other}` 暂不可用（缺少已验证 XFeat 模型会话）"),
                    ));
                }
            };

        let (mask_model, ctd_model, hybrid_warnings) =
            if config.mask.model_id == ids::MASK_HYBRID_TEXT_BUBBLE && !no_mask {
                self.ensure_available(ids::MASK_HYBRID_TEXT_BUBBLE, PipelineStage::Segment)?;
                self.load_hybrid_models(
                    manager,
                    user_models_dir,
                    config.resource.use_gpu_directml,
                )?
            } else {
                let mask_model = if no_mask
                    || config.mask.model_id == ids::MASK_BLANK_PROJECT
                    || config.mask.model_id == ids::MASK_FULL_TOP
                {
                    None
                } else {
                    Some(self.load_bubble_mask_model(
                        manager,
                        &config.mask.model_id,
                        user_models_dir,
                        config.resource.use_gpu_directml,
                    )?)
                };

                (mask_model, None, Vec::new())
            };

        let mut engine = RenderEngine::new(aligner, mask_model)
            .with_user_models_dir(user_models_dir.map(Path::to_path_buf))
            .with_ctd_model(ctd_model)
            .with_hybrid_warnings(hybrid_warnings);
        if !no_mask && !(config.mask.koharu_layout && config.mask.model_id == ids::MASK_HYBRID_TEXT_BUBBLE) && config.enhance.enable_bubble_upscale {
            self.ensure_available(ids::UPSCALE_MANGAJANAI_2X, PipelineStage::Enhance)?;
            let path = resolve_model_path("mangajanai_x2.onnx", user_models_dir).ok_or_else(|| {
                EngineError::new(
                    PipelineStage::Enhance,
                    ErrorCode::MissingModel,
                    "模型文件缺失 mangajanai_x2.onnx",
                )
            })?;
            crate::adapters::onnx::verify_weight(&path).map_err(|e| {
                EngineError::new(PipelineStage::Enhance, ErrorCode::InvalidShape, e)
            })?;
            let session = crate::ort_session::build_session(&path, config.resource.use_gpu_directml)
                .map_err(|e| {
                    EngineError::new(PipelineStage::Enhance, ErrorCode::Other, e.to_string())
                })?;
            engine.upscale = Some(session);
        }
        Ok(engine)
    }

    /// Constructs a unified `Exporter` implementation from the capability registry and config.
    pub fn build_exporter(&self, config: &ConfigV2) -> Result<Box<dyn Exporter>, EngineError> {
        let exporter_id = match config.output.exporter_id.as_str() {
            "export.photoshop" => ids::EXPORT_NATIVE_PSD,
            other => other,
        };
        self.ensure_available(exporter_id, PipelineStage::Export)?;
        make_exporter(exporter_id)
    }
}

fn make_exporter(exporter_id: &str) -> Result<Box<dyn Exporter>, EngineError> {
    match exporter_id {
        ids::EXPORT_IMAGE => Ok(Box::new(ImageExporter::new())),
        ids::EXPORT_LAYERED_DIR => Ok(Box::new(LayeredDirExporter::new())),
        ids::EXPORT_NATIVE_PSD => Ok(Box::new(NativePsdExporter::new())),
        other => Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidConfig,
            format!("未知导出器 ID: {other}"),
        )),
    }
}

fn builtin_available(id: &str, display_name: &str, stage: PipelineStage) -> AlgorithmCapability {
    AlgorithmCapability {
        id: id.to_string(),
        display_name: display_name.to_string(),
        stage,
        version: "1.0.0".to_string(),
        status: CapabilityStatus::Available {
            actual_device: ActualDevice::Cpu,
            model_path: PathBuf::new(),
        },
    }
}

fn unavailable(
    id: &str,
    display_name: &str,
    stage: PipelineStage,
    reason: &str,
) -> AlgorithmCapability {
    AlgorithmCapability {
        id: id.to_string(),
        display_name: display_name.to_string(),
        stage,
        version: "0.0.0".to_string(),
        status: CapabilityStatus::Unavailable {
            reason: reason.to_string(),
        },
    }
}

/// Resolves and verifies an optional model weight file (`existence`, `size`, and `SHA-256`).
pub fn verify_optional_model_file(
    filename: &str,
    user_models_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(dir) = user_models_dir {
        let explicit = dir.join(filename);
        if !explicit.is_file() {
            return Err(format!("缺少模型文件 {filename}"));
        }
        crate::adapters::onnx::verify_weight(&explicit)?;
        return Ok(explicit);
    }
    let path = resolve_model_path(filename, None)
        .ok_or_else(|| format!("缺少模型文件 {filename}"))?;
    crate::adapters::onnx::verify_weight(&path)?;
    Ok(path)
}

/// Verifies integrity of `koharu.safetensors`.
pub fn verify_koharu_weight(user_models_dir: Option<&Path>) -> Result<PathBuf, String> {
    verify_optional_model_file("koharu.safetensors", user_models_dir)
}

/// Verifies integrity of `roma.pt`.
pub fn verify_roma_weight(user_models_dir: Option<&Path>) -> Result<PathBuf, String> {
    verify_optional_model_file("roma.pt", user_models_dir)
}

// Optional models are validated lazily on first use to avoid allocating every GPU session at startup.
fn optional(
    id: &str,
    label: &str,
    stage: PipelineStage,
    file: &str,
    dir: Option<&Path>,
) -> AlgorithmCapability {
    match verify_optional_model_file(file, dir) {
        Ok(path) => AlgorithmCapability {
            id: id.to_owned(),
            display_name: label.to_owned(),
            stage,
            version: "1.0.0".into(),
            status: CapabilityStatus::VerifiedFile { model_path: path },
        },
        Err(reason) => unavailable(id, label, stage, &reason),
    }
}

fn probe_hybrid_capability(user_models_dir: Option<&Path>) -> AlgorithmCapability {
    let mut errors = Vec::new();
    let ctd_res = verify_optional_model_file("ctd.onnx", user_models_dir);
    if let Err(err) = &ctd_res {
        errors.push(err.clone());
    }
    let unet_res = verify_optional_model_file("bubble_unet.onnx", user_models_dir);
    if let Err(err) = &unet_res {
        errors.push(err.clone());
    }
    if !errors.is_empty() {
        return unavailable(
            ids::MASK_HYBRID_TEXT_BUBBLE,
            "HybridTextBubble",
            PipelineStage::Segment,
            &errors.join("；"),
        );
    }
    AlgorithmCapability {
        id: ids::MASK_HYBRID_TEXT_BUBBLE.to_owned(),
        display_name: "HybridTextBubble".to_owned(),
        stage: PipelineStage::Segment,
        version: "1.0.0".into(),
        status: CapabilityStatus::VerifiedFile {
            model_path: ctd_res.unwrap_or_default(),
        },
    }
}

fn probe_onnx_capability(
    manager: &SessionManager,
    display_name: &str,
    descriptor: &crate::adapters::onnx::ModelDescriptor,
    user_models_dir: Option<&Path>,
    prefer_gpu: bool,
    run_smoke_probe: bool,
) -> AlgorithmCapability {
    let status = match resolve_model_path(&descriptor.filename, user_models_dir) {
        None => CapabilityStatus::Unavailable {
            reason: format!("缺少模型文件 {}", descriptor.filename),
        },
        Some(path) => match crate::adapters::onnx::verify_weight(&path) {
            Err(reason) => CapabilityStatus::Unavailable { reason },
            Ok(()) => match manager.get_or_load(descriptor, &path, prefer_gpu, run_smoke_probe) {
                Ok(managed) => {
                    let actual_device = managed
                        .lock()
                        .map(|g| g.actual_device)
                        .unwrap_or(ActualDevice::Unknown);
                    CapabilityStatus::Available {
                        actual_device,
                        model_path: path,
                    }
                }
                Err(err) => CapabilityStatus::Unavailable {
                    reason: err.to_string(),
                },
            },
        },
    };

    AlgorithmCapability {
        id: descriptor.id.clone(),
        display_name: display_name.to_string(),
        stage: descriptor.stage,
        version: descriptor.version.clone(),
        status,
    }
}

/// Probes all registered algorithms and marks model-backed capabilities `Available`
/// only when their model file exists and passes contract validation (and optional smoke test).
pub fn probe_capabilities_with_manager(
    manager: &SessionManager,
    user_models_dir: Option<&Path>,
    prefer_gpu: bool,
    run_smoke_probe: bool,
) -> CapabilityRegistry {
    let resnet_desc = matcher_resnet50_descriptor();
    let unet_desc = bubble_unet_descriptor();

    let capabilities = vec![
        probe_onnx_capability(
            manager,
            "ResNet50 匹配",
            &resnet_desc,
            user_models_dir,
            prefer_gpu,
            run_smoke_probe,
        ),
        optional(ids::MATCHER_DINOV2,"DINOv2",PipelineStage::Match,"dinov2_vits14.onnx",user_models_dir),
        builtin_available(
            ids::ALIGN_DIRECT_RESIZE,
            "直接缩放对齐",
            PipelineStage::Align,
        ),
        optional(ids::ALIGN_XFEAT_HOMOGRAPHY,"XFeat Homography",PipelineStage::Align,"xfeat_backbone.onnx",user_models_dir),
        optional(ids::ALIGN_XFEAT_TPS,"XFeat TPS",PipelineStage::Align,"xfeat_backbone.onnx",user_models_dir),
        probe_onnx_capability(
            manager,
            "ResNetUNet 气泡蒙版",
            &unet_desc,
            user_models_dir,
            prefer_gpu,
            run_smoke_probe,
        ),
        optional(ids::MASK_COMIC_TEXT_DETECTOR,"ComicTextDetector",PipelineStage::Segment,"ctd.onnx",user_models_dir),
        probe_hybrid_capability(user_models_dir),
        builtin_available(
            ids::MASK_BLANK_PROJECT,
            "空白蒙版工程",
            PipelineStage::Segment,
        ),
        builtin_available(
            ids::MASK_FULL_TOP,
            "整页上图",
            PipelineStage::Segment,
        ),
        optional(ids::UPSCALE_MANGAJANAI_2X,"MangaJaNai",PipelineStage::Enhance,"mangajanai_x2.onnx",user_models_dir),
        builtin_available(
            ids::BLEND_SOFT_ALPHA,
            "SoftAlpha 软融合",
            PipelineStage::Blend,
        ),
        builtin_available(
            ids::BLEND_POISSON,
            "Poisson 泊松融合",
            PipelineStage::Blend,
        ),
        builtin_available(ids::EXPORT_IMAGE, "直接图片导出", PipelineStage::Export),
        builtin_available(
            ids::EXPORT_LAYERED_DIR,
            "分层目录导出",
            PipelineStage::Export,
        ),
        builtin_available(
            ids::EXPORT_NATIVE_PSD,
            "原生 PSD 导出",
            PipelineStage::Export,
        ),
    ];

    CapabilityRegistry::new(capabilities)
}

pub fn probe_capabilities(
    user_models_dir: Option<&Path>,
    prefer_gpu: bool,
    run_smoke_probe: bool,
) -> CapabilityRegistry {
    let temp_manager = SessionManager::new();
    probe_capabilities_with_manager(&temp_manager, user_models_dir, prefer_gpu, run_smoke_probe)
}

pub fn output_exporter(cfg: &crate::config::RemakeConfig) -> Box<dyn crate::ports::Exporter> {
    use crate::config::OutputMode;
    let exporter_id = match cfg.output_mode {
        OutputMode::DirectImage => ids::EXPORT_IMAGE,
        OutputMode::LayeredFolder => ids::EXPORT_LAYERED_DIR,
        OutputMode::NativePsd => ids::EXPORT_NATIVE_PSD,
    };
    make_exporter(exporter_id).expect("built-in exporter ID must be valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_marks_unverified_models_unavailable_and_blocks_ctd() {
        let reg = probe_capabilities(Some(Path::new("nonexistent_models_dir_t04")), false, false);
        assert!(!reg.is_available(ids::MATCHER_DINOV2));
        assert!(!reg.is_available(ids::MASK_COMIC_TEXT_DETECTOR));
        assert!(!reg.is_available(ids::ALIGN_XFEAT_HOMOGRAPHY));
        assert!(!reg.is_available(ids::ALIGN_XFEAT_TPS));
        assert!(!reg.is_available(ids::UPSCALE_MANGAJANAI_2X));
        assert!(reg.is_available(ids::ALIGN_DIRECT_RESIZE));
        assert!(reg.is_available(ids::MASK_BLANK_PROJECT));
        assert!(reg.is_available(ids::BLEND_SOFT_ALPHA));
        assert!(reg.is_available(ids::EXPORT_IMAGE));

        let mgr = SessionManager::new();
        let err = match reg.load_bubble_mask_model(&mgr, ids::MASK_COMIC_TEXT_DETECTOR, None, false)
        {
            Ok(_) => panic!("CTD must be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.code, ErrorCode::MissingModel);
        assert!(err.message.contains("ComicTextDetector"));
    }
}
