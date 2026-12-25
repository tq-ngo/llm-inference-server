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

use crate::generate::{
    run_batched_generation, run_generation, BatchedItemParams, CausalLm, GenerateParams,
};
use crate::{BatchItem, EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};

/// Stop token IDs for Qwen2.5 (`<|im_end|>` and `<|endoftext|>`).
pub const QWEN2_STOP_TOKEN_IDS: [u32; 2] = [151_645, 151_643];

/// Pad token ID for Qwen2.5 (`<|endoftext|>`), used to left-pad mixed-length prompts in a batch.
pub const QWEN2_PAD_TOKEN_ID: u32 = 151_643;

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
        if is_cancelled() {
            return Ok(FinishReason::Cancelled);
        }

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

    fn generate_batch(&self, batch: &mut [BatchItem<'_>]) -> Vec<Result<FinishReason, EngineError>> {
        if batch.is_empty() {
            return Vec::new();
        }
        if batch.len() == 1 {
            let item = &mut batch[0];
            return vec![self.generate(item.request, item.is_cancelled, item.on_token)];
        }

        let mut results: Vec<Option<Result<FinishReason, EngineError>>> =
            (0..batch.len()).map(|_| None).collect();
        let mut encoded_prompts: Vec<Vec<u32>> = Vec::with_capacity(batch.len());

        for (idx, item) in batch.iter().enumerate() {
            if (item.is_cancelled)() {
                results[idx] = Some(Ok(FinishReason::Cancelled));
                encoded_prompts.push(Vec::new());
                continue;
            }
            match self.encode(&item.request.prompt) {
                Ok(tokens) => encoded_prompts.push(tokens),
                Err(err) => {
                    results[idx] = Some(Err(err));
                    encoded_prompts.push(Vec::new());
                }
            }
        }

        let valid_indices: Vec<usize> = results
            .iter()
            .enumerate()
            .filter_map(|(idx, res)| res.is_none().then_some(idx))
            .collect();

        if valid_indices.is_empty() {
            return results
                .into_iter()
                .map(|r| r.expect("all items already resolved"))
                .collect();
        }

        let mut model = match self.model.lock() {
            Ok(guard) => guard,
            Err(_) => {
                for idx in valid_indices {
                    results[idx] = Some(Err(EngineError::Inference(
                        "model mutex poisoned".to_string(),
                    )));
                }
                return results
                    .into_iter()
                    .map(|r| r.expect("all items resolved"))
                    .collect();
            }
        };

        type DecodeFn<'a> = Box<dyn FnMut(u32) -> Result<Option<String>, EngineError> + 'a>;
        let mut decode_closures: Vec<DecodeFn<'_>> = valid_indices
            .iter()
            .map(|_| {
                let mut stream = self.tokenizer.decode_stream(true);
                Box::new(move |token_id: u32| {
                    stream
                        .step(token_id)
                        .map_err(|e| EngineError::Tokenization(e.to_string()))
                }) as DecodeFn<'_>
            })
            .collect();

        let mut valid_set = vec![false; batch.len()];
        for &idx in &valid_indices {
            valid_set[idx] = true;
        }

        let mut batched_items = Vec::with_capacity(valid_indices.len());
        let mut decode_iter = decode_closures.iter_mut();
        for (idx, item) in batch.iter_mut().enumerate() {
            if !valid_set[idx] {
                continue;
            }
            let decode_fn = decode_iter.next().expect("aligned decode closure");
            batched_items.push(BatchedItemParams {
                prompt_tokens: &encoded_prompts[idx],
                max_tokens: item.request.max_tokens,
                temperature: item.request.temperature,
                is_cancelled: item.is_cancelled,
                decode_next: decode_fn.as_mut(),
                on_token: item.on_token,
            });
        }

        let batch_results = run_batched_generation(
            &mut *model,
            &mut batched_items,
            &QWEN2_STOP_TOKEN_IDS,
            QWEN2_PAD_TOKEN_ID,
            &self.device,
        );

        for (idx, res) in valid_indices.into_iter().zip(batch_results) {
            results[idx] = Some(res);
        }

        results
            .into_iter()
            .map(|r| r.expect("all batch items have results"))
            .collect()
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
