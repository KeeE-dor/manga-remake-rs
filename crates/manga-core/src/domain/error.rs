use crate::domain::types::PageId;
use crate::ort_session::CoreError;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PipelineStage {
    Scan,
    Match,
    Align,
    Segment,
    Enhance,
    Blend,
    Export,
    Rename,
    Config,
}

impl fmt::Display for PipelineStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Scan => "scan",
            Self::Match => "match",
            Self::Align => "align",
            Self::Segment => "segment",
            Self::Enhance => "enhance",
            Self::Blend => "blend",
            Self::Export => "export",
            Self::Rename => "rename",
            Self::Config => "config",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ErrorCode {
    MissingModel,
    InvalidShape,
    InputChanged,
    AlignmentFailed,
    OutputConflict,
    Cancelled,
    ExternalToolFailed,
    InvalidConfig,
    Io,
    Other,
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::MissingModel => "missing_model",
            Self::InvalidShape => "invalid_shape",
            Self::InputChanged => "input_changed",
            Self::AlignmentFailed => "alignment_failed",
            Self::OutputConflict => "output_conflict",
            Self::Cancelled => "cancelled",
            Self::ExternalToolFailed => "external_tool_failed",
            Self::InvalidConfig => "invalid_config",
            Self::Io => "io",
            Self::Other => "other",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineError {
    pub stage: PipelineStage,
    pub page_id: Option<PageId>,
    pub code: ErrorCode,
    pub message: String,
    pub source_chain: Vec<String>,
}

impl EngineError {
    pub fn new(stage: PipelineStage, code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            stage,
            page_id: None,
            code,
            message: message.into(),
            source_chain: Vec::new(),
        }
    }

    pub fn with_page_id(mut self, page_id: PageId) -> Self {
        self.page_id = Some(page_id);
        self
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source_chain.push(source.into());
        self
    }

    pub fn with_source_chain(mut self, chain: Vec<String>) -> Self {
        self.source_chain = chain;
        self
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}:{}] {}", self.stage, self.code, self.message)?;
        if let Some(ref pid) = self.page_id {
            write!(
                f,
                " (page={}:{})",
                pid.source_root_id,
                pid.relative_path.display()
            )?;
        }
        if !self.source_chain.is_empty() {
            write!(f, " | caused by: {}", self.source_chain.join(" -> "))?;
        }
        Ok(())
    }
}

impl std::error::Error for EngineError {}

impl From<CoreError> for EngineError {
    fn from(err: CoreError) -> Self {
        let raw = err.to_string();
        match err {
            CoreError::Io(io_err) => EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                io_err.to_string(),
            )
            .with_source(raw),
            CoreError::Image(img_err) => EngineError::new(
                PipelineStage::Enhance,
                ErrorCode::Other,
                img_err.to_string(),
            )
            .with_source(raw),
            CoreError::Ort(msg) => {
                let code = if msg.to_ascii_lowercase().contains("not found")
                    || msg.contains("缺少")
                    || msg.contains("不存在")
                {
                    ErrorCode::MissingModel
                } else if msg.to_ascii_lowercase().contains("shape") || msg.contains("维度") {
                    ErrorCode::InvalidShape
                } else {
                    ErrorCode::Other
                };
                EngineError::new(PipelineStage::Segment, code, msg).with_source(raw)
            }
            CoreError::InvalidInput(msg) => {
                let code = if msg.contains("not found") || msg.contains("缺少") {
                    ErrorCode::MissingModel
                } else {
                    ErrorCode::InvalidConfig
                };
                EngineError::new(PipelineStage::Config, code, msg).with_source(raw)
            }
        }
    }
}

impl From<EngineError> for CoreError {
    fn from(err: EngineError) -> Self {
        let msg = err.to_string();
        match err.code {
            ErrorCode::Io => CoreError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg)),
            ErrorCode::InvalidConfig
            | ErrorCode::MissingModel
            | ErrorCode::InputChanged
            | ErrorCode::OutputConflict
            | ErrorCode::Cancelled => CoreError::InvalidInput(msg),
            ErrorCode::InvalidShape
            | ErrorCode::AlignmentFailed
            | ErrorCode::ExternalToolFailed
            | ErrorCode::Other => CoreError::Ort(msg),
        }
    }
}
