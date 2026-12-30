use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear, linear_no_bias, rms_norm, Activation, Embedding, Linear, RmsNorm, VarBuilder,
};
use candle_transformers::models::qwen2::Config;
use candle_transformers::utils::repeat_kv;

/// Per-sequence KV cache holding `(key, value)` tensors for each transformer layer.
///
/// Each layer stores `(K, V)` of shape `(1, num_kv_heads, seq_len, head_dim)`.
#[derive(Debug)]
pub(crate) struct SequenceKvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    seq_len: usize,
}

impl SequenceKvCache {
    pub(crate) fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            seq_len: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn seq_len(&self) -> usize {
        self.seq_len
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(dtype: DType, cfg: &Config, dev: &Device) -> Result<Self> {
        let dim = cfg.hidden_size / cfg.num_attention_heads;
        let max_seq_len = cfg.max_position_embeddings;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.sin.narrow(0, seqlen_offset, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
struct MLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl MLP {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let intermediate_sz = cfg.intermediate_size;
        let gate_proj = linear_no_bias(hidden_sz, intermediate_sz, vb.pp("gate_proj"))?;
        let up_proj = linear_no_bias(hidden_sz, intermediate_sz, vb.pp("up_proj"))?;
        let down_proj = linear_no_bias(intermediate_sz, hidden_sz, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_act,
        })
    }
}

impl Module for MLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl Attention {
    fn new(rotary_emb: Arc<RotaryEmbedding>, cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let head_dim = hidden_sz / num_heads;
        let q_proj = linear(hidden_sz, num_heads * head_dim, vb.pp("q_proj"))?;
        let k_proj = linear(hidden_sz, num_kv_heads * head_dim, vb.pp("k_proj"))?;
        let v_proj = linear(hidden_sz, num_kv_heads * head_dim, vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(num_heads * head_dim, hidden_sz, vb.pp("o_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size: hidden_sz,
            rotary_emb,
        })
    }

    fn scaled_dot_product_attention(
        &self,
        q: &Tensor,
        k: Tensor,
        v: Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;
        let scale = 1f64 / f64::sqrt(self.head_dim as f64);
        let attn_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let attn_weights = match attention_mask {
            None => attn_weights,
            Some(mask) => attn_weights.broadcast_add(mask)?,
        };
        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        attn_weights.matmul(&v)
    }

    fn project_qkv(&self, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        Ok((q, k, v))
    }

    fn forward_prefill(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cache_slot: &mut Option<(Tensor, Tensor)>,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let (q, k, v) = self.project_qkv(xs)?;

        let (q, k) = self
            .rotary_emb
            .apply_rotary_emb_qkv(&q, &k, seqlen_offset)?;

        let (k, v) = match cache_slot {
            None => (k, v),
            Some((prev_k, prev_v)) => (
                Tensor::cat(&[prev_k, &k], 2)?,
                Tensor::cat(&[prev_v, &v], 2)?,
            ),
        };
        *cache_slot = Some((k.clone(), v.clone()));

        let attn_output = self.scaled_dot_product_attention(&q, k, v, attention_mask)?;
        attn_output
            .transpose(1, 2)?
            .reshape((b_sz, q_len, self.hidden_size))?
            .apply(&self.o_proj)
    }

    fn forward_decode_batch(
        &self,
        xs: &Tensor,
        caches: &mut [&mut SequenceKvCache],
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        debug_assert_eq!(q_len, 1);
        debug_assert_eq!(b_sz, caches.len());

        // Batched Q/K/V projections across all active sequences in a single GEMM each.
        let (q_all, k_all, v_all) = self.project_qkv(xs)?;

        let mut per_seq_outputs = Vec::with_capacity(b_sz);
        for (i, cache) in caches.iter_mut().enumerate() {
            let pos = cache.seq_len;
            let q_i = q_all.narrow(0, i, 1)?;
            let k_i = k_all.narrow(0, i, 1)?;
            let v_i = v_all.narrow(0, i, 1)?;

            let (q_i, k_i) = self.rotary_emb.apply_rotary_emb_qkv(&q_i, &k_i, pos)?;

            let (k_full, v_full) = match &cache.layers[layer_idx] {
                None => (k_i, v_i),
                Some((prev_k, prev_v)) => (
                    Tensor::cat(&[prev_k, &k_i], 2)?,
                    Tensor::cat(&[prev_v, &v_i], 2)?,
                ),
            };
            cache.layers[layer_idx] = Some((k_full.clone(), v_full.clone()));

            let attn_i = self
                .scaled_dot_product_attention(&q_i, k_full, v_full, None)?
                .transpose(1, 2)?
                .reshape((1, 1, self.hidden_size))?;
            per_seq_outputs.push(attn_i);
        }

        let batched_attn = if per_seq_outputs.len() == 1 {
            per_seq_outputs.pop().expect("non-empty batch")
        } else {
            Tensor::cat(&per_seq_outputs, 0)?
        };
        batched_attn.apply(&self.o_proj)
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl DecoderLayer {
    fn new(rotary_emb: Arc<RotaryEmbedding>, cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let self_attn = Attention::new(rotary_emb, cfg, vb.pp("self_attn"))?;
        let mlp = MLP::new(cfg, vb.pp("mlp"))?;
        let input_layernorm =
            rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn forward_prefill(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cache_slot: &mut Option<(Tensor, Tensor)>,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward_prefill(&xs, attention_mask, cache_slot, seqlen_offset)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = xs.apply(&self.post_attention_layernorm)?.apply(&self.mlp)?;
        residual + xs
    }

    fn forward_decode_batch(
        &self,
        xs: &Tensor,
        caches: &mut [&mut SequenceKvCache],
        layer_idx: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward_decode_batch(&xs, caches, layer_idx)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = xs.apply(&self.post_attention_layernorm)?.apply(&self.mlp)?;
        residual + xs
    }
}

/// Stateless Qwen2 / Qwen2.5 causal language model whose KV caches are owned per sequence
/// outside the model, enabling continuous (iteration-level) batching.
#[derive(Debug, Clone)]
pub(crate) struct Qwen2Model {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    use_sliding_window: bool,
    sliding_window: usize,
    device: Device,
    dtype: DType,
}

impl Qwen2Model {
    pub(crate) fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;
        let rotary_emb = Arc::new(RotaryEmbedding::new(vb.dtype(), cfg, vb_m.device())?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_m.pp("layers");
        for layer_idx in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new(
                rotary_emb.clone(),
                cfg,
                vb_l.pp(layer_idx),
            )?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed_tokens.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            use_sliding_window: cfg.use_sliding_window,
            sliding_window: cfg.sliding_window,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub(crate) fn new_kv_cache(&self) -> SequenceKvCache {
        SequenceKvCache::new(self.layers.len())
    }

    fn prepare_causal_attention_mask(
        &self,
        b_size: usize,
        tgt_len: usize,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| {
                (0..tgt_len).map(move |j| {
                    if i < j || (self.use_sliding_window && j + self.sliding_window < i) {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect();
        let mask =
            Tensor::from_slice(&mask, (tgt_len, tgt_len), &self.device)?.to_dtype(self.dtype)?;
        let mask = if seqlen_offset > 0 {
            let mask0 = Tensor::zeros((tgt_len, seqlen_offset), self.dtype, &self.device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_size, 1, tgt_len, tgt_len + seqlen_offset))
    }

    /// Run prefill for a single sequence of shape `(1, prompt_len)`.
    ///
    /// Populates `cache` and returns logits for the final prompt position with shape `(1, vocab_size)`.
    pub(crate) fn forward_prefill(
        &self,
        input_ids: &Tensor,
        cache: &mut SequenceKvCache,
    ) -> Result<Tensor> {
        let (b_size, seq_len) = input_ids.dims2()?;
        if b_size != 1 {
            candle_core::bail!("forward_prefill expects batch size 1, got {b_size}");
        }
        if seq_len == 0 {
            candle_core::bail!("forward_prefill expects non-empty sequence");
        }
        let seqlen_offset = cache.seq_len;
        let attention_mask = if seq_len <= 1 {
            None
        } else {
            Some(self.prepare_causal_attention_mask(1, seq_len, seqlen_offset)?)
        };

        let mut xs = self.embed_tokens.forward(input_ids)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            xs = layer.forward_prefill(
                &xs,
                attention_mask.as_ref(),
                &mut cache.layers[layer_idx],
                seqlen_offset,
            )?;
        }
        let logits = xs
            .apply(&self.norm)?
            .narrow(1, seq_len - 1, 1)?
            .apply(&self.lm_head)?
            .squeeze(1)?;
        cache.seq_len += seq_len;
        Ok(logits)
    }

    /// Run one batched decode step across `B` active sequences.
    ///
    /// `input_ids` has shape `(B, 1)` where `B == caches.len()`. Each sequence attends to its own
    /// KV cache at its own `seq_len` position while sharing all linear projections across the batch.
    /// Returns logits of shape `(B, vocab_size)`.
    pub(crate) fn forward_decode_batch(
        &self,
        input_ids: &Tensor,
        caches: &mut [&mut SequenceKvCache],
    ) -> Result<Tensor> {
        let (b_size, seq_len) = input_ids.dims2()?;
        if b_size == 0 || b_size != caches.len() || seq_len != 1 {
            candle_core::bail!(
                "forward_decode_batch expects input_ids of shape ({}, 1), got ({b_size}, {seq_len})",
                caches.len()
            );
        }

        let mut xs = self.embed_tokens.forward(input_ids)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            xs = layer.forward_decode_batch(&xs, caches, layer_idx)?;
        }
        let logits = xs.apply(&self.norm)?.apply(&self.lm_head)?.squeeze(1)?;
        for cache in caches.iter_mut() {
            cache.seq_len += 1;
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::IndexOp;
    use candle_nn::VarMap;
    use candle_transformers::models::qwen2::ModelForCausalLM;

    fn tiny_config(tie_word_embeddings: bool) -> Config {
        Config {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            max_position_embeddings: 64,
            sliding_window: 64,
            max_window_layers: 2,
            tie_word_embeddings,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            use_sliding_window: false,
            hidden_act: Activation::Silu,
        }
    }

    /// Build a VarMap with deterministic non-zero weights matching Candle's Qwen2 parameter names.
    fn build_deterministic_varmap(cfg: &Config, dev: &Device) -> VarMap {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, dev);
        // Initialize every weight by constructing the reference model once, then overwrite
        // with deterministic values so the test is reproducible across runs.
        let _ref = ModelForCausalLM::new(cfg, vb).expect("reference model init");

        let data = varmap.data().lock().expect("varmap lock");
        let mut names: Vec<String> = data.keys().cloned().collect();
        names.sort();
        for (idx, name) in names.iter().enumerate() {
            let var = &data[name];
            let elem_count = var.elem_count();
            let vals: Vec<f32> = (0..elem_count)
                .map(|i| {
                    if name.ends_with("norm.weight") {
                        1.0 + 0.01 * ((i % 7) as f32)
                    } else {
                        let raw = ((idx * 31 + i * 17 + 13) % 97) as f32 / 97.0 - 0.5;
                        raw * 0.2
                    }
                })
                .collect();
            let tensor = Tensor::from_vec(vals, var.shape(), dev).expect("deterministic tensor");
            var.set(&tensor).expect("set var");
        }
        drop(data);
        varmap
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, tol: f32, label: &str) {
        let a = actual.to_vec1::<f32>().expect("actual vec1");
        let e = expected.to_vec1::<f32>().expect("expected vec1");
        assert_eq!(a.len(), e.len(), "{label}: length mismatch");
        let max_diff = a
            .iter()
            .zip(e.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{label}: max abs diff {max_diff} exceeded tolerance {tol}"
        );
    }

    #[test]
    fn continuous_prefill_and_batched_decode_matches_candle_reference_across_admission_and_eviction(
    ) {
        let dev = Device::Cpu;
        let cfg = tiny_config(true);
        let varmap = build_deterministic_varmap(&cfg, &dev);

        let mut ref_model =
            ModelForCausalLM::new(&cfg, VarBuilder::from_varmap(&varmap, DType::F32, &dev))
                .expect("reference model");

        let seq_a_prompt: [u32; 3] = [1, 4, 7];
        let seq_a_decode: [u32; 3] = [9, 12, 15];
        let seq_b_prompt: [u32; 5] = [2, 5, 8, 11, 14];
        let seq_b_decode: [u32; 2] = [20, 23];

        // Reference logits for Sequence A
        ref_model.clear_kv_cache();
        let ref_a_prefill = ref_model
            .forward(
                &Tensor::new(&seq_a_prompt[..], &dev)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap(),
                0,
            )
            .unwrap()
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap();
        let mut ref_a_decodes = Vec::new();
        for (i, &tok) in seq_a_decode.iter().enumerate() {
            let logits = ref_model
                .forward(
                    &Tensor::new(&[tok], &dev).unwrap().unsqueeze(0).unwrap(),
                    seq_a_prompt.len() + i,
                )
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap();
            ref_a_decodes.push(logits);
        }

        // Reference logits for Sequence B
        ref_model.clear_kv_cache();
        let ref_b_prefill = ref_model
            .forward(
                &Tensor::new(&seq_b_prompt[..], &dev)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap(),
                0,
            )
            .unwrap()
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap();
        let mut ref_b_decodes = Vec::new();
        for (i, &tok) in seq_b_decode.iter().enumerate() {
            let logits = ref_model
                .forward(
                    &Tensor::new(&[tok], &dev).unwrap().unsqueeze(0).unwrap(),
                    seq_b_prompt.len() + i,
                )
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap();
            ref_b_decodes.push(logits);
        }

        // Custom stateless Qwen2Model:
        // Step 0: Prefill A (len 3)
        // Step 1: Decode A[0] alone (pos 3)
        // Step 2: Admit & Prefill B (len 5) while A is mid-decode
        // Step 3: Batched decode [A[1] at pos 4, B[0] at pos 5] simultaneously
        // Step 4: Batched decode [A[2] at pos 5, B[1] at pos 6] simultaneously
        // Step 5: Evict A, verify B continues decoding cleanly
        let model =
            Qwen2Model::new(&cfg, VarBuilder::from_varmap(&varmap, DType::F32, &dev)).unwrap();
        let mut cache_a = model.new_kv_cache();
        let mut cache_b = model.new_kv_cache();

        let a_prefill = model
            .forward_prefill(
                &Tensor::new(&seq_a_prompt[..], &dev)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap(),
                &mut cache_a,
            )
            .unwrap();
        assert_eq!(cache_a.seq_len(), 3);
        assert_close(&a_prefill.i(0).unwrap(), &ref_a_prefill, 1e-4, "A prefill");

        let a_d0 = model
            .forward_decode_batch(
                &Tensor::from_vec(vec![seq_a_decode[0]], (1, 1), &dev).unwrap(),
                &mut [&mut cache_a],
            )
            .unwrap();
        assert_eq!(cache_a.seq_len(), 4);
        assert_close(&a_d0.i(0).unwrap(), &ref_a_decodes[0], 1e-4, "A decode 0");

        let b_prefill = model
            .forward_prefill(
                &Tensor::new(&seq_b_prompt[..], &dev)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap(),
                &mut cache_b,
            )
            .unwrap();
        assert_eq!(cache_b.seq_len(), 5);
        assert_close(&b_prefill.i(0).unwrap(), &ref_b_prefill, 1e-4, "B prefill");

        let batch_d1 = model
            .forward_decode_batch(
                &Tensor::from_vec(vec![seq_a_decode[1], seq_b_decode[0]], (2, 1), &dev).unwrap(),
                &mut [&mut cache_a, &mut cache_b],
            )
            .unwrap();
        assert_eq!(cache_a.seq_len(), 5);
        assert_eq!(cache_b.seq_len(), 6);
        assert_close(
            &batch_d1.i(0).unwrap(),
            &ref_a_decodes[1],
            1e-4,
            "A decode 1",
        );
        assert_close(
            &batch_d1.i(1).unwrap(),
            &ref_b_decodes[0],
            1e-4,
            "B decode 0",
        );

        let batch_d2 = model
            .forward_decode_batch(
                &Tensor::from_vec(vec![seq_a_decode[2], seq_b_decode[1]], (2, 1), &dev).unwrap(),
                &mut [&mut cache_a, &mut cache_b],
            )
            .unwrap();
        assert_eq!(cache_a.seq_len(), 6);
        assert_eq!(cache_b.seq_len(), 7);
        assert_close(
            &batch_d2.i(0).unwrap(),
            &ref_a_decodes[2],
            1e-4,
            "A decode 2",
        );
        assert_close(
            &batch_d2.i(1).unwrap(),
            &ref_b_decodes[1],
            1e-4,
            "B decode 1",
        );

        drop(cache_a);
        let b_extra = model
            .forward_decode_batch(
                &Tensor::from_vec(vec![25u32], (1, 1), &dev).unwrap(),
                &mut [&mut cache_b],
            )
            .unwrap();
        assert_eq!(b_extra.dims2().unwrap(), (1, cfg.vocab_size));
        assert_eq!(cache_b.seq_len(), 8);
    }
}
