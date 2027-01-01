use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen2::Config as Qwen2Config;
use hf_hub::api::sync::ApiBuilder;
use serde::Deserialize;
use tokenizers::Tokenizer;
use tracing::info;

use crate::continuous::{
    run_batch_on_session, DecodeStreamState, StepModel, StepSession, TokenCodec,
};
use crate::qwen2_model::{Qwen2Model, SequenceKvCache};
use crate::{
    BatchItem, ContinuousSession, EngineError, FinishReason, GenerationRequest, InferenceBackend,
    TokenEvent,
};

/// Stop token IDs for Qwen2.5 (`<|im_end|>` and `<|endoftext|>`).
pub const QWEN2_STOP_TOKEN_IDS: [u32; 2] = [151_645, 151_643];

/// Select the compute dtype for a target device.
///
/// - CPU uses `F32` because `candle`'s CPU matmul rejects `BF16` (and `accelerate` rejects `F16`).
/// - CUDA uses `F16` so it runs natively on Turing GPUs like NVIDIA T4 (`sm_75`, no native `BF16`)
///   as well as newer Ampere/Ada GPUs.
/// - Metal uses `BF16`, matching `Qwen/Qwen2.5-0.5B-Instruct`'s native checkpoint precision.
pub fn select_dtype(device: &Device) -> DType {
    match device {
        Device::Cpu => DType::F32,
        Device::Cuda(_) => DType::F16,
        Device::Metal(_) => DType::BF16,
    }
}

struct Qwen2StepModel {
    model: Arc<Qwen2Model>,
    device: Device,
}

impl StepModel for Qwen2StepModel {
    type KvCache = SequenceKvCache;

    fn new_kv_cache(&self) -> Self::KvCache {
        self.model.new_kv_cache()
    }

    fn prefill(
        &self,
        prompt_tokens: &[u32],
        cache: &mut Self::KvCache,
    ) -> Result<Tensor, EngineError> {
        let input = Tensor::new(prompt_tokens, &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| EngineError::Inference(format!("failed to build prefill tensor: {e}")))?;
        self.model
            .forward_prefill(&input, cache)
            .map_err(|e| EngineError::Inference(format!("qwen2 prefill failed: {e}")))
    }

    fn decode_batch(
        &self,
        token_ids: &[u32],
        caches: &mut [&mut Self::KvCache],
    ) -> Result<Tensor, EngineError> {
        let input = Tensor::from_vec(token_ids.to_vec(), (token_ids.len(), 1), &self.device)
            .map_err(|e| EngineError::Inference(format!("failed to build decode tensor: {e}")))?;
        self.model
            .forward_decode_batch(&input, caches)
            .map_err(|e| EngineError::Inference(format!("qwen2 batched decode failed: {e}")))
    }
}

struct TokenizerCodec {
    tokenizer: Arc<Tokenizer>,
}

impl TokenCodec for TokenizerCodec {
    fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError> {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| EngineError::Tokenization(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn step_decode(
        &self,
        token_id: u32,
        state: &mut DecodeStreamState,
    ) -> Result<Option<String>, EngineError> {
        tokenizers::tokenizer::step_decode_stream(
            &self.tokenizer,
            token_id,
            true,
            &mut state.ids,
            &mut state.prefix,
            &mut state.prefix_index,
        )
        .map_err(|e| EngineError::Tokenization(e.to_string()))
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

fn resolve_model_files(
    fetch: impl Fn(&str) -> Result<PathBuf, EngineError>,
) -> Result<ModelFiles, EngineError> {
    let config = fetch("config.json")?;
    let tokenizer = fetch("tokenizer.json")?;

    let weights = match fetch("model.safetensors") {
        Ok(path) => vec![path],
        Err(_) => {
            let index_path = fetch("model.safetensors.index.json")?;
            let shard_names = parse_shard_filenames(&index_path)?;
            let mut paths = Vec::with_capacity(shard_names.len());
            for shard in shard_names {
                paths.push(fetch(&shard)?);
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

fn resolve_local_files(dir: &Path) -> Result<ModelFiles, EngineError> {
    if !dir.is_dir() {
        return Err(EngineError::ModelNotFound(format!(
            "model directory does not exist: {}",
            dir.display()
        )));
    }

    resolve_model_files(|filename| {
        let path = dir.join(filename);
        if path.is_file() {
            Ok(path)
        } else {
            Err(EngineError::ModelNotFound(format!(
                "missing {filename} in {}",
                dir.display()
            )))
        }
    })
}

fn download_hf_files(model_id: &str) -> Result<ModelFiles, EngineError> {
    let api = ApiBuilder::from_env()
        .with_progress(true)
        .build()
        .map_err(|e| EngineError::Inference(format!("failed to initialize HF Hub client: {e}")))?;
    let repo = api.model(model_id.to_string());

    resolve_model_files(|filename| {
        repo.get(filename).map_err(|e| {
            EngineError::ModelNotFound(format!("failed to fetch {filename} for {model_id}: {e}"))
        })
    })
}

/// Pure-Rust `candle` inference backend for Qwen2 / Qwen2.5 causal language models.
pub struct Qwen2Backend {
    model_name: String,
    device: Device,
    tokenizer: Arc<Tokenizer>,
    model: Arc<Qwen2Model>,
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
        Self::from_hf_with_name(model_id, model_id, device)
    }

    /// Download (or load from local cache) a Qwen2.5 model from Hugging Face Hub and register
    /// it under an explicit `model_name` alias.
    pub fn from_hf_with_name(
        model_name: impl Into<String>,
        model_id: &str,
        device: Device,
    ) -> Result<Self, EngineError> {
        let files = download_hf_files(model_id)?;
        Self::from_files(model_name.into(), files, device)
    }

    /// Load a Qwen2.5 model from either a local directory path or a Hugging Face repo ID.
    pub fn from_source(
        model_name: impl Into<String>,
        source: &str,
        device: Device,
    ) -> Result<Self, EngineError> {
        let local_path = Path::new(source);
        if local_path.is_dir() {
            Self::from_local_dir(model_name, local_path, device)
        } else {
            Self::from_hf_with_name(model_name, source, device)
        }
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

        let model = Qwen2Model::new(&config, vb)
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
            tokenizer: Arc::new(tokenizer),
            model: Arc::new(model),
        })
    }

    fn new_step_session(&self) -> StepSession<Qwen2StepModel, TokenizerCodec> {
        StepSession::new(
            Qwen2StepModel {
                model: Arc::clone(&self.model),
                device: self.device.clone(),
            },
            TokenizerCodec {
                tokenizer: Arc::clone(&self.tokenizer),
            },
            QWEN2_STOP_TOKEN_IDS.to_vec(),
        )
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
        let mut session = self.new_step_session();
        let mut batch = [BatchItem {
            request,
            is_cancelled,
            on_token,
        }];
        run_batch_on_session(&mut session, &mut batch)
            .into_iter()
            .next()
            .expect("single-item batch returns one result")
    }

    fn generate_batch(
        &self,
        batch: &mut [BatchItem<'_>],
    ) -> Vec<Result<FinishReason, EngineError>> {
        if batch.is_empty() {
            return Vec::new();
        }
        let mut session = self.new_step_session();
        run_batch_on_session(&mut session, batch)
    }

    fn create_session(&self) -> Result<Option<Box<dyn ContinuousSession>>, EngineError> {
        Ok(Some(Box::new(self.new_step_session())))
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
