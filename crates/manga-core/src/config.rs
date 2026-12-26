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
    ResNetUNet,
    ComicTextDetector,
    HybridTextBubble,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    SoftAlpha,
    Poisson,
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BlurFilterConfig {
    pub radius: u32,
    pub threshold: u8,
}

impl Default for BlurFilterConfig {
    fn default() -> Self {
        Self {
            radius: 3,
            threshold: 15,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorLevelConfig {
    pub black: u8,
    pub white: u8,
    pub gray: f32,
}

impl Default for ColorLevelConfig {
    fn default() -> Self {
        Self {
            black: 0,
            white: 255,
            gray: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UsmFilterConfig {
    pub quantity: f32,
    pub radius: f32,
    pub threshold: u8,
}

impl Default for UsmFilterConfig {
    fn default() -> Self {
        Self {
            quantity: 50.0,
            radius: 1.0,
            threshold: 0,
        }
    }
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
    pub extract_non_white_text_alpha: bool,
    pub preserve_bubble_border: bool,
    pub roma_refine: bool,
    pub koharu_layout: bool,
    #[serde(default)]
    pub fill_anomaly_mask: bool,
    pub enable_nonrigid_refine: bool,
    pub align_review_mae_threshold: f32,
    pub enable_bubble_upscale: bool,
    pub auto_gray: bool,
    pub auto_color: bool,
    pub blur_filter: BlurFilterConfig,
    pub color_level: ColorLevelConfig,
    pub usm_filter: UsmFilterConfig,
    pub selection_contract: u32,
    pub selection_feather: f32,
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
            segment_model: SegmentModel::ResNetUNet,
            tiled_inference: false,
            tile_size: 1024,
            tile_overlap: 128,
            extract_non_white_text_alpha: true,
            preserve_bubble_border: true,
            roma_refine: false,
            koharu_layout: false,
            fill_anomaly_mask: false,
            enable_nonrigid_refine: false,
            align_review_mae_threshold: 28.0,
            enable_bubble_upscale: false,
            auto_gray: true,
            auto_color: true,
            blur_filter: BlurFilterConfig::default(),
            color_level: ColorLevelConfig::default(),
            usm_filter: UsmFilterConfig::default(),
            selection_contract: 0,
            selection_feather: 0.0,
            blend_mode: BlendMode::SoftAlpha,
            output_mode: OutputMode::DirectImage,
            output_format: OutputFormat::Png,
            jpeg_quality: 95,
            rename_copy: false,
            overwrite_existing_remake: false,
        }
    }
}
