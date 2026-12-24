use crate::adapters::{
    ImageExporter, LayeredDirExporter, NativePsdExporter, PhotoshopExporter,
};
use crate::application::RenderEngine;
use crate::config::{OutputFormat, OutputMode, RemakeConfig};
use crate::domain::{
    ConfigV2, ConflictPolicy, EngineError, PagePlan, PageRecord, PipelineStage, StageReport,
};
use crate::ort_session::CoreError;
use crate::ports::{BubbleMaskModel, Exporter, OutputManifest, OutputPlan, RunContext};
use crate::segment::MaskPredictor;
use crate::split::{load_page_rgb, PageRef};
use image::{GrayImage, RgbImage};
use ort::session::Session;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct PageTask {
    pub raw: PageRef,
    pub matched: PageRef,
}

#[derive(Debug, Clone)]
pub struct PageResult {
    pub display_name: String,
    pub output_path: PathBuf,
    pub elapsed_ms: u128,
    pub warning: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BatchProgress {
    pub done: usize,
    pub total: usize,
    pub current_name: String,
    pub elapsed_ms: u128,
}

struct LegacyMaskPredictorAdapter<'a, 'p> {
    inner: &'a mut (dyn MaskPredictor + 'p),
}

impl BubbleMaskModel for LegacyMaskPredictorAdapter<'_, '_> {
    fn id(&self) -> &str {
        "mask.legacy_predictor"
    }

    fn predict(
        &mut self,
        base: &RgbImage,
        config: &ConfigV2,
        _ctx: &RunContext,
    ) -> Result<(GrayImage, StageReport), EngineError> {
        let legacy_cfg = config.to_legacy();
        let mask = self
            .inner
            .predict_mask(base, &legacy_cfg)
            .map_err(EngineError::from)?;
        Ok((
            mask,
            StageReport {
                page_id: crate::domain::PageId {
                    source_root_id: String::new(),
                    relative_path: PathBuf::new(),
                    region: crate::split::CropRegion::Full,
                },
                stage: PipelineStage::Segment,
                requested_algorithm: self.id().to_string(),
                actual_algorithm: self.id().to_string(),
                device: "cpu".to_string(),
                elapsed_ms: 0,
                warning_codes: Vec::new(),
                fallback_reason: None,
                align_metrics: None,
                alignment_metrics: None,
                details: None,
            },
        ))
    }
}

fn make_legacy_page_plan(raw: &PageRef, matched: &PageRef, no_mask: bool) -> PagePlan {
    PagePlan {
        raw: PageRecord::from_page_ref(raw, "raw", raw.relative_path.clone(), raw.content_fingerprint.clone()),
        matched: Some(PageRecord::from_page_ref(
            matched,
            "cand",
            matched.relative_path.clone(),
            matched.content_fingerprint.clone(),
        )),
        decision: None,
        no_mask,
    }
}

pub fn process_single_page<'p>(
    raw_img: &RgbImage,
    matched_img: &RgbImage,
    config: &RemakeConfig,
    xfeat_session: Option<&mut Session>,
    _upscale_session: Option<&mut Session>,
    predictor: Option<&mut (dyn MaskPredictor + 'p)>,
    no_mask: bool,
) -> Result<(RgbImage, Option<GrayImage>, Option<String>), CoreError> {
    if !matches!(config.align_mode, crate::config::AlignMode::DirectResize)
        && xfeat_session.is_none()
    {
        return Err(CoreError::InvalidInput(format!(
            "对齐模式 {:?} 缺少可用的 XFeat 模型会话，禁止静默退回 DirectResize",
            config.align_mode
        )));
    }

    let cfg_v2 = ConfigV2::from_legacy(config);
    let plan = PagePlan {
        raw: PageRecord {
            path: PathBuf::new(),
            region: crate::split::CropRegion::Full,
            display_name: "single".to_string(),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from("single"),
            content_fingerprint: None,
        },
        matched: None,
        decision: None,
        no_mask,
    };
    let mask_model: Option<Box<dyn BubbleMaskModel + '_>> = predictor.map(|p| {
        Box::new(LegacyMaskPredictorAdapter { inner: p }) as Box<dyn BubbleMaskModel + '_>
    });
    let mut engine = RenderEngine::with_direct_resize(mask_model);
    let ctx = RunContext::new();
    let layers = engine
        .render_page(raw_img, matched_img, &plan, &cfg_v2, &ctx)
        .map_err(CoreError::from)?;

    let warnings: Vec<String> = layers
        .reports
        .iter()
        .flat_map(|r| r.warning_codes.iter().cloned())
        .collect();
    let warning = if warnings.is_empty() {
        None
    } else {
        Some(warnings.join("; "))
    };
    Ok((layers.flattened, layers.mask, warning))
}

pub fn process_batch<'p, F>(
    tasks: &[PageTask],
    config: &RemakeConfig,
    predictor: Option<&mut (dyn MaskPredictor + 'p)>,
    no_mask: bool,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<Vec<PageResult>, CoreError>
where
    F: Fn(BatchProgress) + Sync,
{
    let (results, _manifests) =
        process_batch_with_manifests(tasks, config, predictor, no_mask, cancel, on_progress)?;
    Ok(results)
}

pub fn process_batch_with_manifests<'p, F>(
    tasks: &[PageTask],
    config: &RemakeConfig,
    predictor: Option<&mut (dyn MaskPredictor + 'p)>,
    no_mask: bool,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<(Vec<PageResult>, Vec<OutputManifest>), CoreError>
where
    F: Fn(BatchProgress) + Sync,
{
    let batch_start = Instant::now();
    let total = tasks.len();
    let mut results = Vec::with_capacity(total);
    let mut manifests = Vec::with_capacity(total);

    if no_mask && matches!(config.output_mode, OutputMode::DirectImage) {
        return Err(CoreError::InvalidInput(
            "空白蒙版工程（no_mask=true）禁止使用 DirectImage 直出普通图片（会导出纯底图），请改用 NativePsd 或 LayeredFolder 导出"
                .to_string(),
        ));
    }

    if !matches!(config.align_mode, crate::config::AlignMode::DirectResize) && !tasks.is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "对齐模式 {:?} 缺少可用的 XFeat 模型会话，禁止静默退回 DirectResize",
            config.align_mode
        )));
    }

    let cfg_v2 = ConfigV2::from_legacy(config);
    let mask_model: Option<Box<dyn BubbleMaskModel + '_>> = predictor.map(|p| {
        Box::new(LegacyMaskPredictorAdapter { inner: p }) as Box<dyn BubbleMaskModel + '_>
    });
    let mut engine = RenderEngine::with_direct_resize(mask_model);
    let ctx = RunContext::with_cancel(cancel.clone());
    let exporter: Box<dyn Exporter> = match config.output_mode {
        OutputMode::DirectImage => Box::new(ImageExporter::new()),
        OutputMode::NativePsd => Box::new(NativePsdExporter::new()),
        OutputMode::LayeredFolder => Box::new(LayeredDirExporter::new()),
        OutputMode::PhotoshopCompat => Box::new(PhotoshopExporter::new(config.clone())),
    };

    for (idx, task) in tasks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let page_start = Instant::now();
        let raw_img = load_page_rgb(&task.raw)?;
        let matched_img = load_page_rgb(&task.matched)?;

        let plan = make_legacy_page_plan(&task.raw, &task.matched, no_mask);
        let layers = engine
            .render_page(&raw_img, &matched_img, &plan, &cfg_v2, &ctx)
            .map_err(CoreError::from)?;

        let raw_dir = task
            .raw
            .path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let (output_root, format_ext) = match config.output_mode {
            OutputMode::DirectImage => {
                let ext = match config.output_format {
                    OutputFormat::Png => "png",
                    OutputFormat::Jpg => "jpg",
                    OutputFormat::Webp => "webp",
                };
                (raw_dir.join("remake_output"), ext.to_string())
            }
            OutputMode::NativePsd | OutputMode::PhotoshopCompat => {
                (raw_dir.join("remake_psd"), "psd".to_string())
            }
            OutputMode::LayeredFolder => (raw_dir.join("remake_layers"), "png".to_string()),
        };

        let target = OutputPlan {
            page_id: plan.raw.page_id(),
            output_root,
            relative_path: PathBuf::from(&task.raw.display_name),
            format_ext,
            jpeg_quality: config.jpeg_quality,
            conflict_policy: ConflictPolicy::FailOnConflict,
        };
        let manifest = exporter
            .export(&layers, &target, &ctx)
            .map_err(CoreError::from)?;

        let output_path = match config.output_mode {
            OutputMode::LayeredFolder => manifest
                .written_files
                .first()
                .and_then(|p| p.parent())
                .map(PathBuf::from)
                .unwrap_or_else(|| target.output_root.join(&task.raw.display_name)),
            _ => manifest
                .written_files
                .first()
                .cloned()
                .unwrap_or_else(|| target.output_root.join(&task.raw.display_name)),
        };

        let warning = if manifest.warnings.is_empty() {
            None
        } else {
            Some(manifest.warnings.join("; "))
        };

        results.push(PageResult {
            display_name: task.raw.display_name.clone(),
            output_path,
            elapsed_ms: page_start.elapsed().as_millis(),
            warning,
        });
        manifests.push(manifest);

        on_progress(BatchProgress {
            done: idx + 1,
            total,
            current_name: task.raw.display_name.clone(),
            elapsed_ms: batch_start.elapsed().as_millis(),
        });
    }

    Ok((results, manifests))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AlignMode;
    use crate::split::CropRegion;
    use image::Rgb;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct StubMaskPredictor;
    impl MaskPredictor for StubMaskPredictor {
        fn predict_mask(&mut self, img: &RgbImage, _config: &RemakeConfig) -> Result<GrayImage, CoreError> {
            Ok(GrayImage::from_pixel(img.width(), img.height(), image::Luma([255])))
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("manga_comp_test_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_process_batch_direct_psd_and_layered_folder() {
        let dir = temp_dir("modes");
        let raw_path = dir.join("raw_01.png");
        let matched_path = dir.join("matched_01.png");
        RgbImage::from_pixel(48, 48, Rgb([180, 180, 180]))
            .save(&raw_path)
            .expect("save raw");
        RgbImage::from_pixel(48, 48, Rgb([230, 230, 230]))
            .save(&matched_path)
            .expect("save matched");

        let task = PageTask {
            raw: PageRef {
                path: raw_path.clone(),
                region: CropRegion::Full,
                display_name: "第01话_01".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw_01.png"),
                content_fingerprint: None,
            },
            matched: PageRef {
                path: matched_path.clone(),
                region: CropRegion::Full,
                display_name: "第01话_01".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("matched_01.png"),
                content_fingerprint: None,
            },
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let mut pred = StubMaskPredictor;

        let mut cfg = RemakeConfig::default();
        cfg.align_mode = AlignMode::DirectResize;
        cfg.output_mode = OutputMode::DirectImage;
        cfg.auto_color = false;
        let res_img = process_batch(&[task.clone()], &cfg, Some(&mut pred), false, cancel.clone(), |_| {})
            .expect("direct batch");
        assert_eq!(res_img.len(), 1);
        assert!(res_img[0].output_path.exists());

        cfg.output_mode = OutputMode::NativePsd;
        let res_psd = process_batch(&[task.clone()], &cfg, Some(&mut pred), false, cancel.clone(), |_| {})
            .expect("psd batch");
        assert!(res_psd[0].output_path.exists());

        cfg.output_mode = OutputMode::LayeredFolder;
        let res_lyr = process_batch(&[task], &cfg, Some(&mut pred), false, cancel, |_| {})
            .expect("layered batch");
        assert!(res_lyr[0].output_path.join("base.png").exists());
        assert!(res_lyr[0].output_path.join("top.png").exists());
        assert!(res_lyr[0].output_path.join("preview.png").exists());
        assert!(res_lyr[0].output_path.join("manifest.json").exists());
        assert_eq!(
            crate::adapters::resolve_layered_dir_base_image(&res_lyr[0].output_path),
            Some(res_lyr[0].output_path.join("base.png"))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_process_batch_blocks_direct_image_in_no_mask_mode() {
        let dir = temp_dir("nomask_block");
        let raw_path = dir.join("raw_01.png");
        let matched_path = dir.join("matched_01.png");
        RgbImage::from_pixel(16, 16, Rgb([100, 100, 100]))
            .save(&raw_path)
            .expect("save raw");
        RgbImage::from_pixel(16, 16, Rgb([200, 200, 200]))
            .save(&matched_path)
            .expect("save matched");

        let task = PageTask {
            raw: PageRef {
                path: raw_path.clone(),
                region: CropRegion::Full,
                display_name: "p01".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw_01.png"),
                content_fingerprint: None,
            },
            matched: PageRef {
                path: matched_path.clone(),
                region: CropRegion::Full,
                display_name: "p01".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("matched_01.png"),
                content_fingerprint: None,
            },
        };

        let mut cfg = RemakeConfig::default();
        cfg.align_mode = AlignMode::DirectResize;
        cfg.output_mode = OutputMode::DirectImage;
        let cancel = Arc::new(AtomicBool::new(false));
        let err = process_batch(&[task], &cfg, None, true, cancel, |_| {})
            .expect_err("no_mask with DirectImage must fail");
        assert!(err.to_string().contains("DirectImage"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_process_batch_does_not_silently_downgrade_homography() {
        let dir = temp_dir("homography_block");
        let raw_path = dir.join("raw_01.png");
        let matched_path = dir.join("matched_01.png");
        RgbImage::from_pixel(16, 16, Rgb([100, 100, 100]))
            .save(&raw_path)
            .expect("save raw");
        RgbImage::from_pixel(16, 16, Rgb([200, 200, 200]))
            .save(&matched_path)
            .expect("save matched");

        let task = PageTask {
            raw: PageRef {
                path: raw_path,
                region: CropRegion::Full,
                display_name: "p01".to_string(),
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from("raw_01.png"),
                content_fingerprint: None,
            },
            matched: PageRef {
                path: matched_path,
                region: CropRegion::Full,
                display_name: "p01".to_string(),
                source_root_id: "cand".to_string(),
                relative_path: PathBuf::from("matched_01.png"),
                content_fingerprint: None,
            },
        };

        let mut cfg = RemakeConfig::default();
        cfg.align_mode = AlignMode::Homography;
        cfg.output_mode = OutputMode::DirectImage;
        let mut pred = StubMaskPredictor;
        let cancel = Arc::new(AtomicBool::new(false));
        let err = process_batch(&[task], &cfg, Some(&mut pred), false, cancel, |_| {})
            .expect_err("Homography without XFeat session must fail");
        assert!(err.to_string().contains("XFeat"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
