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

/// Core abstraction implemented by the `candle` Qwen2.5 backend (and test doubles).
pub trait InferenceBackend: Send + Sync {
    fn model_name(&self) -> &str;

    /// Tokenize a prompt into input token IDs.
    fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError>;

    /// Decode token IDs back into UTF-8 text.
    fn decode(&self, token_ids: &[u32]) -> Result<String, EngineError>;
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
    }

    #[test]
    fn round_trip_test_backend() {
        let backend = TestBackend;
        let ids = backend.encode("hello").unwrap();
        assert_eq!(backend.decode(&ids).unwrap(), "hello");
    }
}
