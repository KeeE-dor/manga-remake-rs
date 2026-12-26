use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatcherModel {
    Dinov2,
    ResNet50,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignMode {
    Homography,
    Tps,
    DirectResize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SegmentModel {
    #[serde(alias = "ResNetUNet", alias = "ComicTextDetector")]
    HybridTextBubble,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    #[serde(alias = "Poisson")]
    SoftAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputMode {
    DirectImage,
    #[serde(alias = "PhotoshopCompat")]
    NativePsd,
    LayeredFolder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputFormat {
    Png,
    Jpg,
    Webp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemakeConfig {
    pub match_to_dir: PathBuf,
    pub match_from_dir: PathBuf,
    pub match_from_son: bool,
    #[serde(default = "default_match_to_son")]
    pub match_to_son: bool,
    pub similar_threshold: f32,
    pub use_hungarian_matching: bool,
    pub matcher_model: MatcherModel,
    pub use_gpu_directml: bool,
    pub align_mode: AlignMode,
    pub segment_model: SegmentModel,
    pub tiled_inference: bool,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub roma_refine: bool,
    pub koharu_layout: bool,
    #[serde(default)]
    pub fill_anomaly_mask: bool,
    pub align_review_mae_threshold: f32,
    pub blend_mode: BlendMode,
    pub output_mode: OutputMode,
    pub output_format: OutputFormat,
    pub jpeg_quality: u8,
    pub rename_copy: bool,
    #[serde(default)]
    pub overwrite_existing_remake: bool,
}

fn default_match_to_son() -> bool {
    true
}

impl Default for RemakeConfig {
    fn default() -> Self {
        Self {
            match_to_dir: PathBuf::new(),
            match_from_dir: PathBuf::new(),
            match_from_son: true,
            match_to_son: true,
            similar_threshold: 0.75,
            use_hungarian_matching: true,
            matcher_model: MatcherModel::ResNet50,
            use_gpu_directml: cfg!(any(windows, target_os = "macos")),
            align_mode: AlignMode::DirectResize,
            segment_model: SegmentModel::HybridTextBubble,
            tiled_inference: false,
            tile_size: 1024,
            tile_overlap: 128,
            roma_refine: true,
            koharu_layout: true,
            fill_anomaly_mask: false,
            align_review_mae_threshold: 28.0,
            blend_mode: BlendMode::SoftAlpha,
            output_mode: OutputMode::DirectImage,
            output_format: OutputFormat::Png,
            jpeg_quality: 95,
            rename_copy: false,
            overwrite_existing_remake: false,
        }
    }
}
