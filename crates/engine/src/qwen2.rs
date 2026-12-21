use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen2::{Config as Qwen2Config, ModelForCausalLM};
use hf_hub::api::sync::ApiBuilder;
use serde::Deserialize;
use tokenizers::Tokenizer;
use tracing::info;

use crate::generate::{run_generation, CausalLm, GenerateParams, QWEN2_STOP_TOKEN_IDS};
use crate::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};

/// Select the compute dtype for a target device.
///
/// CPU defaults to `F32` because `candle`'s CPU matmul rejects `BF16` (and `accelerate` rejects
/// `F16`). Metal and CUDA use `BF16`, matching `Qwen/Qwen2.5-0.5B-Instruct`'s native precision.
pub fn select_dtype(device: &Device) -> DType {
    match device {
        Device::Cpu => DType::F32,
        Device::Metal(_) | Device::Cuda(_) => DType::BF16,
    }
}

impl CausalLm for ModelForCausalLM {
    fn clear_kv_cache(&mut self) {
        ModelForCausalLM::clear_kv_cache(self);
    }

    fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor, EngineError> {
        ModelForCausalLM::forward(self, input_ids, seqlen_offset)
            .map_err(|e| EngineError::Inference(format!("qwen2 forward pass failed: {e}")))
    }
}

struct ModelFiles {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: Vec<PathBuf>,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

fn parse_shard_filenames(index_path: &Path) -> Result<Vec<String>, EngineError> {
    let bytes = std::fs::read(index_path).map_err(|e| {
        EngineError::Inference(format!(
            "failed to read safetensors index {}: {e}",
            index_path.display()
        ))
    })?;
    let index: SafetensorsIndex = serde_json::from_slice(&bytes).map_err(|e| {
        EngineError::Inference(format!(
            "failed to parse safetensors index {}: {e}",
            index_path.display()
        ))
    })?;

    let unique: BTreeSet<String> = index.weight_map.into_values().collect();
    if unique.is_empty() {
        return Err(EngineError::Inference(format!(
            "safetensors index {} contains no weight shards",
            index_path.display()
        )));
    }
    Ok(unique.into_iter().collect())
}

fn resolve_local_files(dir: &Path) -> Result<ModelFiles, EngineError> {
    if !dir.is_dir() {
        return Err(EngineError::ModelNotFound(format!(
            "model directory does not exist: {}",
            dir.display()
        )));
    }

    let config = dir.join("config.json");
    if !config.is_file() {
        return Err(EngineError::ModelNotFound(format!(
            "missing config.json in {}",
            dir.display()
        )));
    }

    let tokenizer = dir.join("tokenizer.json");
    if !tokenizer.is_file() {
        return Err(EngineError::ModelNotFound(format!(
            "missing tokenizer.json in {}",
            dir.display()
        )));
    }

    let single_weights = dir.join("model.safetensors");
    let weights = if single_weights.is_file() {
        vec![single_weights]
    } else {
        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.is_file() {
            return Err(EngineError::ModelNotFound(format!(
                "missing model.safetensors (or model.safetensors.index.json) in {}",
                dir.display()
            )));
        }
        let shard_names = parse_shard_filenames(&index_path)?;
        let mut paths = Vec::with_capacity(shard_names.len());
        for shard in shard_names {
            let shard_path = dir.join(&shard);
            if !shard_path.is_file() {
                return Err(EngineError::ModelNotFound(format!(
                    "missing weight shard {}",
                    shard_path.display()
                )));
            }
            paths.push(shard_path);
        }
        paths
    };

    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
    })
}

fn download_hf_files(model_id: &str) -> Result<ModelFiles, EngineError> {
    let api = ApiBuilder::from_env()
        .with_progress(true)
        .build()
        .map_err(|e| EngineError::Inference(format!("failed to initialize HF Hub client: {e}")))?;
    let repo = api.model(model_id.to_string());

    let config = repo.get("config.json").map_err(|e| {
        EngineError::ModelNotFound(format!("failed to fetch config.json for {model_id}: {e}"))
    })?;
    let tokenizer = repo.get("tokenizer.json").map_err(|e| {
        EngineError::ModelNotFound(format!(
            "failed to fetch tokenizer.json for {model_id}: {e}"
        ))
    })?;

    let weights = match repo.get("model.safetensors") {
        Ok(path) => vec![path],
        Err(_) => {
            let index_path = repo.get("model.safetensors.index.json").map_err(|e| {
                EngineError::ModelNotFound(format!(
                    "failed to fetch model.safetensors or index for {model_id}: {e}"
                ))
            })?;
            let shard_names = parse_shard_filenames(&index_path)?;
            let mut paths = Vec::with_capacity(shard_names.len());
            for shard in shard_names {
                let path = repo.get(&shard).map_err(|e| {
                    EngineError::ModelNotFound(format!(
                        "failed to fetch shard {shard} for {model_id}: {e}"
                    ))
                })?;
                paths.push(path);
            }
            paths
        }
    };

    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
    })
}

/// Pure-Rust `candle` inference backend for Qwen2 / Qwen2.5 causal language models.
pub struct Qwen2Backend {
    model_name: String,
    device: Device,
    tokenizer: Tokenizer,
    model: Mutex<ModelForCausalLM>,
}

impl Qwen2Backend {
    /// Load a Qwen2.5 model from a local directory containing `config.json`, `tokenizer.json`,
    /// and `model.safetensors` (or `model.safetensors.index.json` shards).
    pub fn from_local_dir(
        model_name: impl Into<String>,
        dir: &Path,
        device: Device,
    ) -> Result<Self, EngineError> {
        let files = resolve_local_files(dir)?;
        Self::from_files(model_name.into(), files, device)
    }

    /// Download (or load from local cache) a Qwen2.5 model from Hugging Face Hub.
    pub fn from_hf(model_id: &str, device: Device) -> Result<Self, EngineError> {
        let files = download_hf_files(model_id)?;
        Self::from_files(model_id.to_string(), files, device)
    }

    fn from_files(
        model_name: String,
        files: ModelFiles,
        device: Device,
    ) -> Result<Self, EngineError> {
        let config_bytes = std::fs::read(&files.config).map_err(|e| {
            EngineError::Inference(format!(
                "failed to read config {}: {e}",
                files.config.display()
            ))
        })?;
        let config: Qwen2Config = serde_json::from_slice(&config_bytes).map_err(|e| {
            EngineError::Inference(format!(
                "failed to parse Qwen2 config {}: {e}",
                files.config.display()
            ))
        })?;

        let tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(|e| {
            EngineError::Tokenization(format!(
                "failed to load tokenizer {}: {e}",
                files.tokenizer.display()
            ))
        })?;

        let dtype = select_dtype(&device);
        // SAFETY: The safetensors weight files are read-only model artifacts that are not
        // mutated or truncated while mapped during model loading.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&files.weights, dtype, &device).map_err(|e| {
                EngineError::Inference(format!("failed to mmap safetensors weights: {e}"))
            })?
        };

        let model = ModelForCausalLM::new(&config, vb)
            .map_err(|e| EngineError::Inference(format!("failed to build Qwen2 model: {e}")))?;

        info!(
            model_name = %model_name,
            device = ?device,
            dtype = ?dtype,
            shards = files.weights.len(),
            "loaded Qwen2 model"
        );

        Ok(Self {
            model_name,
            device,
            tokenizer,
            model: Mutex::new(model),
        })
    }
}

impl InferenceBackend for Qwen2Backend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError> {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, token_ids: &[u32]) -> Result<String, EngineError> {
        self.tokenizer
            .decode(token_ids, true)
            .map_err(|e| EngineError::Tokenization(e.to_string()))
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        let prompt_tokens = self.encode(&request.prompt)?;
        let mut model = self
            .model
            .lock()
            .map_err(|_| EngineError::Inference("model mutex poisoned".to_string()))?;

        let mut decode_stream = self.tokenizer.decode_stream(true);
        let params = GenerateParams {
            prompt_tokens: &prompt_tokens,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            stop_token_ids: &QWEN2_STOP_TOKEN_IDS,
            device: &self.device,
        };

        run_generation(
            &mut *model,
            &params,
            is_cancelled,
            &mut |token_id| {
                decode_stream
                    .step(token_id)
                    .map_err(|e| EngineError::Tokenization(e.to_string()))
            },
            on_token,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_device_selects_f32_dtype() {
        assert_eq!(select_dtype(&Device::Cpu), DType::F32);
    }

    #[test]
    fn from_local_dir_errors_cleanly_when_files_are_missing() {
        let missing_dir = std::env::temp_dir().join("llm-inference-server-nonexistent-dir");
        let err = Qwen2Backend::from_local_dir("test-qwen", &missing_dir, Device::Cpu)
            .err()
            .expect("expected missing directory to fail");
        assert!(matches!(err, EngineError::ModelNotFound(_)));
    }
}
