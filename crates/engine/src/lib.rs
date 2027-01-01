mod continuous;
mod qwen2;
mod qwen2_model;

pub use candle_core::Device;
pub use qwen2::{select_dtype, Qwen2Backend, QWEN2_STOP_TOKEN_IDS};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Parameters for a single text generation request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub request_id: String,
    pub model_name: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
}

/// A single streamed token event emitted by an inference backend.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenEvent {
    pub token_id: u32,
    pub text: String,
    pub is_final: bool,
    pub finish_reason: Option<FinishReason>,
}

impl TokenEvent {
    /// Returns `true` for zero-text EOS sentinel events emitted when generation stops
    /// on a stop token without producing user-visible text.
    pub fn is_stop_sentinel(&self) -> bool {
        self.is_final && self.text.is_empty() && self.finish_reason == Some(FinishReason::Stop)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("tokenization failed: {0}")]
    Tokenization(String),

    #[error("inference failed: {0}")]
    Inference(String),
}

/// A single request participating in a batched generation call.
pub struct BatchItem<'a> {
    pub request: &'a GenerationRequest,
    pub is_cancelled: &'a (dyn Fn() -> bool + Sync),
    pub on_token: &'a mut dyn FnMut(TokenEvent),
}

/// Opaque identifier for a sequence managed inside a [`ContinuousSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SequenceId(pub u64);

/// Outcome of a single iteration step for one active sequence in a [`ContinuousSession`].
#[derive(Debug)]
pub enum StepOutput {
    /// Emitted a token (which may also be final if `event.is_final` is true).
    Token(TokenEvent),
    /// Finished without emitting an additional token (e.g. `max_tokens == 0`).
    Finished(FinishReason),
    /// Sequence failed with an engine error and has been evicted from the session.
    Error(EngineError),
}

/// Stateful, iteration-level inference session owning per-sequence KV caches,
/// samplers, and UTF-8 decode streams.
///
/// Callers (`crates/scheduler`) admit requests, evict cancelled/completed sequences,
/// and drive one iteration at a time via [`Self::step`] without touching tensors,
/// KV caches, or tokenizers.
pub trait ContinuousSession: Send {
    /// Admit a new request into the session. Validates and prepares the sequence
    /// so it will be prefilled on the next [`Self::step`] call.
    fn add_request(&mut self, request: GenerationRequest) -> Result<SequenceId, EngineError>;

    /// Immediately evict a sequence and free its KV cache (e.g. on client disconnect).
    fn remove_sequence(&mut self, id: SequenceId);

    /// Number of sequences currently active in this session.
    fn active_count(&self) -> usize;

    /// Advance all active sequences by one iteration:
    /// - Already-prefilled sequences run a single batched decode forward pass.
    /// - Newly admitted sequences are prefilled to produce their first token.
    /// - Any sequence that finishes (EOS, `max_tokens`, or error) is evicted and
    ///   its KV cache freed before returning.
    fn step(&mut self) -> Vec<(SequenceId, StepOutput)>;
}

/// Core abstraction implemented by the `candle` Qwen2.5 backend (and test doubles).
pub trait InferenceBackend: Send + Sync {
    fn model_name(&self) -> &str;

    /// Tokenize a prompt into input token IDs.
    fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError>;

    /// Decode token IDs back into UTF-8 text.
    fn decode(&self, token_ids: &[u32]) -> Result<String, EngineError>;

    /// Run prefill + decode for a single request, streaming each generated token via `on_token`.
    /// Checks `is_cancelled()` before each step and stops immediately if true.
    fn generate(
        &self,
        request: &GenerationRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError>;

    /// Run prefill + decode for a batch of requests together, streaming tokens per request.
    ///
    /// Defaults to sequential execution via [`Self::generate`] so simple backends and test
    /// doubles work without extra boilerplate. Backends that support batched forward passes
    /// override this to share matrix multiplications across the batch.
    fn generate_batch(
        &self,
        batch: &mut [BatchItem<'_>],
    ) -> Vec<Result<FinishReason, EngineError>> {
        batch
            .iter_mut()
            .map(|item| self.generate(item.request, item.is_cancelled, item.on_token))
            .collect()
    }

    /// Create a stateful session for continuous (iteration-level) batching, if supported.
    ///
    /// Returns `Ok(None)` by default so simple backends and test doubles do not need to
    /// implement continuous batching.
    fn create_session(&self) -> Result<Option<Box<dyn ContinuousSession>>, EngineError> {
        Ok(None)
    }
}

/// Select the compute device based on enabled Cargo features (`cuda`, `metal`, or `cpu`).
pub fn select_device() -> Result<candle_core::Device, EngineError> {
    #[cfg(feature = "cuda")]
    {
        return candle_core::Device::new_cuda(0)
            .map_err(|e| EngineError::Inference(format!("failed to initialize CUDA: {e}")));
    }

    #[cfg(all(not(feature = "cuda"), feature = "metal"))]
    {
        return candle_core::Device::new_metal(0)
            .map_err(|e| EngineError::Inference(format!("failed to initialize Metal: {e}")));
    }

    #[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
    {
        Ok(candle_core::Device::Cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestBackend;

    impl InferenceBackend for TestBackend {
        fn model_name(&self) -> &str {
            "test-model"
        }

        fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError> {
            Ok(prompt.bytes().map(u32::from).collect())
        }

        fn decode(&self, token_ids: &[u32]) -> Result<String, EngineError> {
            let bytes: Vec<u8> = token_ids.iter().map(|&id| id as u8).collect();
            String::from_utf8(bytes).map_err(|e| EngineError::Tokenization(e.to_string()))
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
            let ids = self.encode(&request.prompt)?;
            let count = ids.len().min(request.max_tokens);
            for (idx, &id) in ids.iter().take(count).enumerate() {
                if is_cancelled() {
                    return Ok(FinishReason::Cancelled);
                }
                let is_final = idx + 1 == count;
                on_token(TokenEvent {
                    token_id: id,
                    text: self.decode(&[id])?,
                    is_final,
                    finish_reason: if is_final {
                        Some(FinishReason::Length)
                    } else {
                        None
                    },
                });
            }
            Ok(FinishReason::Length)
        }
    }

    #[test]
    fn round_trip_test_backend() {
        let backend = TestBackend;
        let ids = backend.encode("hello").unwrap();
        assert_eq!(backend.decode(&ids).unwrap(), "hello");
    }
}
