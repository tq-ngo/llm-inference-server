# Candle + Qwen2.5-0.5B-Instruct Primary-Source Technical Research

This document captures verified primary-source APIs, type signatures, backend constraints, and model specifications for implementing the `Qwen/Qwen2.5-0.5B-Instruct` inference engine in `crates/engine`.

**Pinned crate versions** (from `Cargo.lock`):
- `candle-core` `0.8.4`
- `candle-nn` `0.8.4`
- `candle-transformers` `0.8.4`
- `hf-hub` `0.4.3`
- `tokenizers` `0.21.4`

Local registry path prefix for all crate citations below:
`~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`

---

## 1. `candle-transformers` 0.8.4 — Qwen2 Model & Generation APIs

### 1.1 Module Path & `Config`
- **Module path**: `candle_transformers::models::qwen2` (`candle-transformers-0.8.4/src/models/mod.rs:96`), exporting `Config`, `Model`, and `ModelForCausalLM`.
- **`Config` struct** (`candle-transformers-0.8.4/src/models/qwen2.rs:22-38`):
  ```rust
  #[derive(Debug, Clone, PartialEq, serde::Deserialize)]
  pub struct Config {
      pub vocab_size: usize,
      pub hidden_size: usize,
      pub intermediate_size: usize,
      pub num_hidden_layers: usize,
      pub num_attention_heads: usize,
      pub num_key_value_heads: usize,
      pub max_position_embeddings: usize,
      pub sliding_window: usize,
      pub max_window_layers: usize,
      pub tie_word_embeddings: bool,
      pub rope_theta: f64,
      pub rms_norm_eps: f64,
      pub use_sliding_window: bool,
      pub hidden_act: Activation,
  }
  ```
  `Config` deserializes directly from Hugging Face's `config.json` via `serde_json::from_slice`; unknown fields in `config.json` (e.g., `bos_token_id`, `eos_token_id`, `torch_dtype`, `architectures`) are ignored.

### 1.2 `ModelForCausalLM` Signatures & Behavior
Source: `candle-transformers-0.8.4/src/models/qwen2.rs:371-402`.

```rust
impl ModelForCausalLM {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self>
    pub fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor>
    pub fn clear_kv_cache(&mut self)
}
```

Key implementation details verified in source:
- **Tied word embeddings** (`qwen2.rs:380-384`): `ModelForCausalLM::new` checks `vb.contains_tensor("lm_head.weight")`. If absent, it automatically reuses `base_model.embed_tokens.embeddings().clone()`. This matches `Qwen2.5-0.5B-Instruct`, which sets `"tie_word_embeddings": true` and omits `lm_head.weight`.
- **Input/output shapes** (`qwen2.rs:391-397`):
  - `input_ids` must be 2D with shape `(batch_size, seq_len)` (`let (_b_size, seq_len) = input_ids.dims2()?;`), typically `DType::U32`.
  - `forward` runs `self.base_model.forward(input_ids, seqlen_offset, None)?`, narrows to **only the final token position** via `.narrow(1, seq_len - 1, 1)?`, and projects through `lm_head`.
  - Return shape is `(batch_size, 1, vocab_size)`. For single-sequence generation (`batch_size == 1`), squeeze to 1D `(vocab_size,)` (e.g., `logits.squeeze(0)?.squeeze(0)?`) before passing to `LogitsProcessor::sample`.
- **Prefill vs. decode `seqlen_offset`**:
  - Prefill pass: pass all prompt token IDs as shape `(1, prompt_len)` with `seqlen_offset = 0`.
  - Decode step `i` (`0, 1, 2, ...`): pass the single newly sampled token as shape `(1, 1)` with `seqlen_offset = prompt_len + i`.

### 1.3 KV Cache Storage, Mutability & Batching Constraints
Source: `candle-transformers-0.8.4/src/models/qwen2.rs:115-215`, `297-369`.

- Each `Attention` layer owns `kv_cache: Option<(Tensor, Tensor)>` (`qwen2.rs:126`), storing `(K, V)` tensors of shape `(b_sz, num_kv_heads, cached_seq_len, head_dim)`.
- On every `forward` call, new K/V tensors are concatenated along dimension 2 (`Tensor::cat(&[prev_k, &key_states], 2)?`, `qwen2.rs:181-189`) and stored back into `self.kv_cache`.
- `clear_kv_cache(&mut self)` (`qwen2.rs:212-214`, `364-368`, `399-401`) resets `self.kv_cache = None` across all layers.
- **Mutability**: `forward` requires `&mut self` because it mutates `kv_cache` in place. Concurrent requests cannot share a `ModelForCausalLM` without external synchronization (e.g., a dedicated inference worker owning the model or a `Mutex`).
- **Batching limitations (critical for future dynamic/continuous batching)**:
  - **Static equal-length batching** (`b_sz > 1`, all sequences at the same `seqlen_offset`) works out of the box with `ModelForCausalLM::forward`.
  - **Continuous / iteration-level batching** (mixing prefill and decode, or batching sequences with different `seqlen_offset` values and evicting finished sequences mid-batch) is **not supported** by stock `candle_transformers::models::qwen2::ModelForCausalLM`:
    1. `kv_cache` is a single dense `(b_sz, num_kv_heads, seq_len, head_dim)` tensor per layer with no per-sequence slot indexing or paging.
    2. `seqlen_offset: usize` is a single scalar applied uniformly to the entire batch in both `RotaryEmbedding::apply_rotary_emb_qkv` (`qwen2.rs:66-78`) and `prepare_causal_attention_mask` (`qwen2.rs:297-324`).
    3. `Model::prepare_attention_mask` (`qwen2.rs:326-338`) builds a square `(b_sz, 1, seq_len, seq_len)` mask and does not extend for `seqlen_offset > 0`.
    4. `clear_kv_cache()` wipes the entire cache rather than freeing an individual sequence slot.
  - Supporting continuous batching later will require either a custom Qwen2 forward implementation with external per-request (or paged) KV caches, or micro-batching synchronized decode steps with explicit cache slicing/padding.

### 1.4 `LogitsProcessor` & `Sampling` API
Source: `candle-transformers-0.8.4/src/generation/mod.rs:9-155`.

```rust
#[derive(Clone, PartialEq, Debug)]
pub enum Sampling {
    ArgMax,
    All { temperature: f64 },
    TopK { k: usize, temperature: f64 },
    TopP { p: f64, temperature: f64 },
    TopKThenTopP { k: usize, p: f64, temperature: f64 },
}

impl LogitsProcessor {
    pub fn from_sampling(seed: u64, sampling: Sampling) -> Self
    pub fn new(seed: u64, temperature: Option<f64>, top_p: Option<f64>) -> Self
    pub fn sample(&mut self, logits: &Tensor) -> Result<u32>
    pub fn sample_f(&mut self, logits: &Tensor, f: impl FnOnce(&mut [f32])) -> Result<u32>
}
```

Details:
- `LogitsProcessor::new` (`generation/mod.rs:29-39`) treats `temperature: None` or `temperature < 1e-7` as `Sampling::ArgMax` (greedy decoding). Use `from_sampling` to access `TopK` or `TopKThenTopP`.
- `sample` / `sample_f` (`generation/mod.rs:118-154`) casts `logits` to `DType::F32` and transfers to CPU via `to_vec1::<f32>()?`, so `logits` **must be 1D** `(vocab_size,)`.
- **Gotcha in `sample_f`**: the callback `f` is invoked on the post-softmax probability vector (`generation/mod.rs:122-124`) and is **skipped entirely** in `Sampling::ArgMax`. Apply logit-level transforms (such as repetition penalty via `candle_transformers::utils::apply_repeat_penalty`) to the `logits` tensor *before* calling `sample`.

---

## 2. `candle-core` 0.8.4 & `candle-nn` 0.8.4 — Weight Loading & DTypes

### 2.1 `VarBuilder::from_mmaped_safetensors`
Source: `candle-nn-0.8.4/src/var_builder.rs:390-414`, `515-522`.

```rust
pub unsafe fn from_mmaped_safetensors<P: AsRef<std::path::Path>>(
    paths: &[P],
    dtype: DType,
    dev: &Device,
) -> Result<VarBuilder<'static>>
```

- Marked `unsafe` because it delegates to `memmap2::MmapOptions` (the backing file must not be modified or truncated while mapped).
- Accepts a slice `&[P]`, supporting both a single `model.safetensors` file (`&[weights_path]`) and multi-shard checkpoints.
- On every tensor load, `MmapedSafetensors::get` executes:
  ```rust
  let tensor = self.load(name, dev)?.to_dtype(dtype)?;
  ```
  (`var_builder.rs:399`). That is, weights are loaded onto `dev` in their on-disk dtype (`BF16` for Qwen2.5-0.5B-Instruct) and then cast on `dev` to the requested `dtype`.

### 2.2 Device & `DType` Support Matrix (Apple Silicon Metal vs. CPU)

| Backend / Feature | `DType::F32` | `DType::F16` | `DType::BF16` | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **CPU (default `gemm`)** | Supported | Supported | **Unsupported** (`matmul` returns `UnsupportedDTypeForOp`) | `candle-core-0.8.4/src/cpu_backend/mod.rs:1259-1262` |
| **CPU (`accelerate` feature)** | Supported | **Unsupported** (bails in `matmul`) | **Unsupported** | `candle-core-0.8.4/src/cpu_backend/mod.rs:1363-1410` |
| **Metal (`metal` feature)** | Supported | Supported | Supported in `candle-core` (`call_mlx_gemm`, `rope_bf16`, casts), **requires Metal 3.1 / macOS 14+ deployment target** | `candle-core-0.8.4/src/metal_backend/mod.rs:455-459, 1506-1566`; `candle-nn-0.8.4/src/rotary_emb.rs:426-430`; `candle-core-0.8.4/src/device.rs:195-209` |

Key details:
- `Device::supports_bf16(&self)` (`candle-core-0.8.4/src/device.rs:195-200`) returns `true` for `Cuda` and `Metal`, and `false` for `Cpu`. `Device::bf16_default_to_f32(&self)` (`device.rs:203-209`) returns `DType::BF16` on Metal/CUDA and `DType::F32` on CPU.
- `Device::new_metal(0)` (`device.rs:154-156`) initializes the default Metal GPU when compiled with `--features metal` (already wired in `crates/engine/Cargo.toml:10`).
- **Apple Silicon M1 Metal `BF16` deployment-target gotcha**:
  - Metal Shading Language gates `bfloat` kernels behind `__HAVE_BFLOAT__` (Metal 3.1, macOS 14+). Because Rust on macOS often defaults to an older minimum deployment target (e.g., `11.0`), `candle-metal-kernels` can compile without bfloat kernels and fail at runtime with missing-kernel errors such as `Function 'cast_bf16_f16' does not exist` (see [huggingface/candle Metal BF16 discussions](https://github.com/huggingface/candle)).
  - Note that because `var_builder.rs:399` loads BF16 weights onto `dev` *before* calling `.to_dtype(dtype)`, even requesting `DType::F16` on Metal triggers `cast_bf16_f16` on the GPU. Building/running with `MACOSX_DEPLOYMENT_TARGET=14.0` on macOS 14+ resolves this and enables both `BF16` and `F16` on Metal.
  - On M1 (`Apple7`), `F16` executes natively at full GPU throughput; `BF16` matches the checkpoint's native precision with zero weight-cast precision loss when Metal 3.1 is active. On CPU, always use `DType::F32`.

---

## 3. `hf-hub` 0.4.3 & `tokenizers` 0.21.4

### 3.1 `hf-hub` 0.4.3 — Downloading & Caching Model Artifacts
Source: `hf-hub-0.4.3/src/api/sync.rs:229-350`, `439-443`, `623-636`, `709-715`; `hf-hub-0.4.3/src/lib.rs:197-244`.

```rust
use hf_hub::{api::sync::{Api, ApiBuilder}, Repo, RepoType};

// Respects HF_HOME and HF_ENDPOINT env vars (unlike Api::new() which uses default ~/.cache/huggingface/hub)
let api = ApiBuilder::from_env().with_progress(true).build()?;
let repo = api.model("Qwen/Qwen2.5-0.5B-Instruct".to_string());
// Or pin a revision:
// let repo = api.repo(Repo::with_revision(model_id, RepoType::Model, revision));

let config_path = repo.get("config.json")?;
let tokenizer_path = repo.get("tokenizer.json")?;
let weights_path = repo.get("model.safetensors")?;
```

Details:
- `Api::new()` (`sync.rs:441-443`) uses `ApiBuilder::new()` (default cache `~/.cache/huggingface/hub`, `lib.rs:197-205`). Prefer `ApiBuilder::from_env()` (`sync.rs:242-249`) so `HF_HOME` and `HF_ENDPOINT` work automatically.
- `ApiRepo::get(&self, filename: &str) -> Result<PathBuf, ApiError>` (`sync.rs:709-715`) checks the local cache first and downloads only on a cache miss.
- For future sharded models: fetch `model.safetensors.index.json`, deserialize its `weight_map: HashMap<String, String>`, deduplicate values into unique shard filenames, call `repo.get(&shard)?` for each, and pass the resulting `Vec<PathBuf>` to `VarBuilder::from_mmaped_safetensors`.
- `hf_hub::api::sync::Api` performs blocking HTTP I/O (`ureq`). Inside an async Tokio server, run model download and loading inside `tokio::task::spawn_blocking` (or during startup before accepting traffic).

### 3.2 `tokenizers` 0.21.4 — Loading, Encoding, Decoding & Streaming UTF-8
Source: `tokenizers-0.21.4/src/tokenizer/mod.rs:438`, `827-845`, `891-915`, `1017-1110`, `1491-1495`.

Core signatures:
```rust
Tokenizer::from_file<P: AsRef<Path>>(file: P) -> Result<Self>
tokenizer.encode<'s, E: Into<EncodeInput<'s>>>(&self, input: E, add_special_tokens: bool) -> Result<Encoding>
tokenizer.decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String>
tokenizer.decode_stream(&self, skip_special_tokens: bool) -> DecodeStream<'_, ...>
```

- Extract prompt token IDs via `encoding.get_ids()` (`&[u32]`).
- **Incremental UTF-8 streaming (byte-level BPE)**:
  - Byte-level BPE tokenizers (including Qwen2.5) split multi-byte UTF-8 characters (emojis, CJK, accented characters) across multiple token IDs. Decoding a single token ID in isolation produces the replacement character `U+FFFD` (``) or drops leading whitespace.
  - **`tokenizers` 0.21.4 provides a built-in `DecodeStream`** (`mod.rs:913-915`, `1017-1110`) as well as the free function `tokenizers::tokenizer::step_decode_stream` (`mod.rs:1080-1110`):
    - `decode_stream.step(id: u32) -> Result<Option<String>>` appends `id` to an internal buffer, decodes it, and checks `string.len() > prefix.len() && !string.ends_with('\u{FFFD}')` (`mod.rs:1097`).
    - When complete UTF-8 text is available, it slices off the previously emitted `prefix`, drains consumed IDs from the internal buffer (keeping per-step decode cost O(1)), and returns `Ok(Some(new_text))`. When waiting for trailing UTF-8 bytes, it returns `Ok(None)`.
  - **Comparison with Candle's `TokenOutputStream`**: Candle's `candle-examples/src/token_output_stream.rs` ([huggingface/candle](https://github.com/huggingface/candle)) is an example-only helper (not exported by `candle-transformers`) that keeps the full token history (`tokens: Vec<u32>`, `prev_index`, `current_index`) and exposes `next_token(u32)` + `decode_all()`. Using `tokenizers`' built-in `DecodeStream` (or calling `step_decode_stream` with owned per-request `(ids, prefix, prefix_index)` state so it can live across `'static` async tasks without borrowing `&'tok Tokenizer`) avoids duplicating `TokenOutputStream` and bounds buffer memory per stream.

---

## 4. `Qwen/Qwen2.5-0.5B-Instruct` Model Specifications

Primary sources:
- Model card & repo tree: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>
- `config.json`: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json>
- `generation_config.json`: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/generation_config.json>
- `tokenizer_config.json`: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json>

### 4.1 Architecture & Weights
- **Weights file**: Single unsharded `model.safetensors`, ~942 MiB (~988 MB), stored in `bfloat16` (`"torch_dtype": "bfloat16"`).
- **Parameters**: ~0.49B total (~0.36B non-embedding; `"tie_word_embeddings": true`).
- **Key `config.json` hyperparameters**:
  - `architectures`: `["Qwen2ForCausalLM"]`
  - `num_hidden_layers`: `24`
  - `hidden_size`: `896`
  - `intermediate_size`: `4864`
  - `num_attention_heads`: `14`
  - `num_key_value_heads`: `2` (GQA 7:1, `head_dim = 64`)
  - `vocab_size`: `151936`
  - `max_position_embeddings`: `32768`
  - `rope_theta`: `1000000.0`
  - `rms_norm_eps`: `1e-06`
  - `hidden_act`: `"silu"`
  - `use_sliding_window`: `false`

### 4.2 Approximate Memory Footprint on an 8 GB Apple Silicon M1
- **Model weights**:
  - `BF16` / `F16` (2 bytes/param): ~0.99 GB
  - `F32` (4 bytes/param): ~1.98 GB
- **KV cache per sequence**: `24 layers × 2 (K, V) × 2 kv_heads × 64 head_dim = 6,144 elements/token`:
  - `BF16` / `F16`: ~12 KB/token (~12 MB at 1K context, ~48 MB at 4K context)
  - `F32`: ~24 KB/token (~24 MB at 1K context, ~96 MB at 4K context)
- Total footprint (~1.1–2.2 GB including activations and runtime overhead) fits comfortably within 8 GB unified memory.

### 4.3 Special / Stop Tokens & Chat Template
- **Stop / EOS tokens**:
  - `151645`: `<|im_end|>` (ChatML end-of-turn token; `eos_token_id` in `config.json` and `tokenizer_config.json`).
  - `151643`: `<|endoftext|>` (`bos_token_id` / `pad_token_id`, and second stop token).
  - `generation_config.json` specifies `"eos_token_id": [151645, 151643]`. Generation should stop on **either** token ID.
- **Default `generation_config.json` sampling**: `do_sample: true`, `temperature: 0.7`, `top_p: 0.8`, `top_k: 20`, `repetition_penalty: 1.1`.
- **ChatML prompt format** (from `tokenizer_config.json`):
  ```text
  <|im_start|>system
  You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
  <|im_start|>user
  {user_message}<|im_end|>
  <|im_start|>assistant
  ```
  When tokenizing pre-formatted ChatML prompts containing `<|im_start|>` / `<|im_end|>`, pass `add_special_tokens = true` (or ensure the tokenizer recognizes added special tokens — `Tokenizer::encode` matches added tokens regardless, and `Qwen2.5` does not prepend a separate BOS token).

---

## 5. Implications for `crates/engine` Design

1. **Single-owner inference thread / lock around `ModelForCausalLM`**: Because `ModelForCausalLM::forward(&mut self, ...)` mutates the internal KV cache in place and blocks the CPU/GPU synchronously, wrap the loaded model in a dedicated blocking worker thread (or `tokio::task::spawn_blocking` + `Mutex`) and always call `model.clear_kv_cache()` before each new independent sequence.
2. **Plan ahead for continuous batching**: Stock `candle_transformers::models::qwen2::ModelForCausalLM` cannot interleave requests at different `seqlen_offset`s or evict individual sequences from a batched KV cache. Keep the `Engine` trait boundary clean (`prefill` / `decode` or sequence-level generation) so the model wrapper can later be swapped for a custom Qwen2 forward pass with external per-sequence/paged KV caches without changing `crates/scheduler` or `crates/server`.
3. **Device & DType selection**:
   - Default to `DType::F32` on `Device::Cpu` (since CPU `matmul` rejects `BF16`, and `accelerate` rejects `F16`).
   - On `Device::Metal`, use `DType::BF16` or `DType::F16` (~1 GB vs ~2 GB), and document `MACOSX_DEPLOYMENT_TARGET=14.0` when compiling with `--features metal` on macOS 14+ to ensure Metal 3.1 bfloat cast/compute kernels are compiled.
4. **Squeeze logits before sampling**: `ModelForCausalLM::forward` returns shape `(1, 1, vocab_size)` for single-sequence calls, whereas `LogitsProcessor::sample` requires a 1D `(vocab_size,)` tensor. Always squeeze dims `(0, 1)` before sampling, and stop generation on either `151645` (`<|im_end|>`) or `151643` (`<|endoftext|>`).
5. **Streaming UTF-8 decoding across async tasks**: Prefer `tokenizers` 0.21.4's built-in `DecodeStream` (or `step_decode_stream` with owned `(Vec<u32>, String, usize)` state alongside `Arc<Tokenizer>`) rather than re-implementing `TokenOutputStream`. Note that `DecodeStream<'tok, ...>` borrows `&Tokenizer`, so `step_decode_stream` is the ergonomic choice if stream state must be `'static` inside a Tokio task.
6. **Non-blocking model initialization**: Use `hf_hub::api::sync::ApiBuilder::from_env()` inside `spawn_blocking` (or before starting the HTTP/gRPC server) so initial checkpoint downloads do not stall the Tokio executor.
