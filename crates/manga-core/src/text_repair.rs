use crate::{domain::{EngineError,ErrorCode,PipelineStage},ort_session::{CoreError,build_session},adapters::onnx::resolve_model_path};

use ort::session::Session;

use std::path::Path;

pub(crate) fn session(file:&str,dir:Option<&Path>,gpu:bool)->Result<Session,EngineError>{
 let path=resolve_model_path(file,dir).ok_or_else(||EngineError::new(PipelineStage::Enhance,ErrorCode::MissingModel,format!("模型文件缺失 {file}")))?;
 crate::adapters::onnx::verify_weight(&path).map_err(|e|EngineError::new(PipelineStage::Enhance,ErrorCode::InvalidShape,e))?;
 build_session(&path,gpu).map_err(enhance_error)
}
pub(crate) fn enhance_error(e:CoreError)->EngineError{
 EngineError::new(PipelineStage::Enhance,ErrorCode::Other,e.to_string())
}
