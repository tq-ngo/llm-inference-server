use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use engine::{
    ContinuousSession, EngineError, FinishReason, GenerationRequest, InferenceBackend, SequenceId,
    StepOutput, TokenEvent,
};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use scheduler::{ModelRegistry, SchedulerConfig, SchedulerHandle, SchedulerWorker};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn prometheus_handle() -> &'static PrometheusHandle {
    HANDLE.get_or_init(|| {
        PrometheusBuilder::new()
            .install_recorder()
            .expect("failed to install prometheus recorder")
    })
}

fn test_lock() -> &'static Mutex<()> {
    TEST_LOCK.get_or_init(|| Mutex::new(()))
}

/// Extract a scalar metric value (counter, gauge, or histogram `_count`/`_sum`) from Prometheus text.
fn metric_value(rendered: &str, metric_name: &str) -> Option<f64> {
    rendered.lines().find_map(|line| {
        if line.starts_with('#') {
            return None;
        }
        let mut parts = line.split_whitespace();
        let name = parts.next()?;
        let val = parts.next()?;
        if name == metric_name {
            val.parse::<f64>().ok()
        } else {
            None
        }
    })
}

struct ScriptedBackend {
    model_name: String,
    events: Vec<TokenEvent>,
}

impl InferenceBackend for ScriptedBackend {
    fn model_name(&self) -> &str {
        &self.model_name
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
        _request: &GenerationRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        for ev in &self.events {
            if is_cancelled() {
                return Ok(FinishReason::Cancelled);
            }
            on_token(ev.clone());
        }
        Ok(FinishReason::Stop)
    }
}

fn make_request(id: &str, model: &str) -> GenerationRequest {
    GenerationRequest {
        request_id: id.to_string(),
        model_name: model.to_string(),
        prompt: "hi".to_string(),
        max_tokens: 8,
        temperature: 0.0,
    }
}

#[tokio::test]
async fn records_tokens_ttft_itl_batch_size_and_queue_depth() {
    let _guard = test_lock().lock().await;
    let handle = prometheus_handle();

    let before = handle.render();
    let tokens_before = metric_value(&before, "llm_tokens_generated_total").unwrap_or(0.0);
    let ttft_count_before = metric_value(&before, "llm_ttft_seconds_count").unwrap_or(0.0);
    let itl_count_before = metric_value(&before, "llm_itl_seconds_count").unwrap_or(0.0);
    let batch_count_before = metric_value(&before, "llm_batch_size_count").unwrap_or(0.0);

    // Three emitted text tokens + one zero-text EOS stop sentinel (must not count as a generated token).
    let backend = Arc::new(ScriptedBackend {
        model_name: "qwen-metrics".into(),
        events: vec![
            TokenEvent {
                token_id: 1,
                text: "Hello".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 2,
                text: " ".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 3,
                text: "world".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 151_645,
                text: String::new(),
                is_final: true,
                finish_reason: Some(FinishReason::Stop),
            },
        ],
    });
    let (sched, rx) = SchedulerHandle::new(&SchedulerConfig::default());

    // Submit before spawning the worker so we can observe queued depth == 1.
    let mut token_rx = sched
        .submit(
            make_request("req-m1", "qwen-metrics"),
            CancellationToken::new(),
        )
        .unwrap();
    let queued = handle.render();
    assert_eq!(
        metric_value(&queued, "llm_queue_depth"),
        Some(1.0),
        "queue depth should be 1 while waiting in queue\n{queued}"
    );

    let worker = SchedulerWorker::spawn(rx, backend);
    while token_rx.recv().await.is_some() {}

    drop(sched);
    worker.await.unwrap();

    let after = handle.render();
    assert_eq!(
        metric_value(&after, "llm_queue_depth"),
        Some(0.0),
        "queue depth should return to 0\n{after}"
    );
    assert_eq!(
        metric_value(&after, "llm_active_requests"),
        Some(0.0),
        "active requests should return to 0\n{after}"
    );
    assert_eq!(
        metric_value(&after, "llm_tokens_generated_total").unwrap_or(0.0) - tokens_before,
        3.0,
        "expected 3 generated tokens (excluding EOS sentinel)\n{after}"
    );
    assert_eq!(
        metric_value(&after, "llm_ttft_seconds_count").unwrap_or(0.0) - ttft_count_before,
        1.0,
        "expected 1 TTFT observation\n{after}"
    );
    assert_eq!(
        metric_value(&after, "llm_itl_seconds_count").unwrap_or(0.0) - itl_count_before,
        2.0,
        "expected 2 ITL observations (between 3 tokens)\n{after}"
    );
    assert_eq!(
        metric_value(&after, "llm_batch_size_count").unwrap_or(0.0) - batch_count_before,
        1.0,
        "expected 1 batch_size observation\n{after}"
    );
}

#[tokio::test]
async fn cancelled_and_unknown_model_requests_do_not_leak_gauges() {
    let _guard = test_lock().lock().await;
    let handle = prometheus_handle();

    let backend = Arc::new(ScriptedBackend {
        model_name: "qwen-metrics".into(),
        events: vec![],
    });
    let (sched, rx) = SchedulerHandle::new(&SchedulerConfig::default());
    let worker = SchedulerWorker::spawn(rx, backend);

    let cancel = CancellationToken::new();
    cancel.cancel();
    let mut rx1 = sched
        .submit(make_request("req-cancel", "qwen-metrics"), cancel)
        .unwrap();
    let mut rx2 = sched
        .submit(
            make_request("req-missing", "missing-model"),
            CancellationToken::new(),
        )
        .unwrap();

    while rx1.recv().await.is_some() {}
    while rx2.recv().await.is_some() {}

    drop(sched);
    worker.await.unwrap();

    let after = handle.render();
    assert_eq!(metric_value(&after, "llm_queue_depth"), Some(0.0));
    assert_eq!(metric_value(&after, "llm_active_requests"), Some(0.0));
}

#[tokio::test]
async fn dropping_undrained_queue_receiver_does_not_leak_queue_depth() {
    let _guard = test_lock().lock().await;
    let handle = prometheus_handle();

    let (sched, rx) = SchedulerHandle::new(&SchedulerConfig {
        max_queue_size: 2,
        ..Default::default()
    });
    let _rx1 = sched
        .submit(
            make_request("req-u1", "qwen-metrics"),
            CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(metric_value(&handle.render(), "llm_queue_depth"), Some(1.0));

    // Dropping the receiver without spawning a worker must still decrement llm_queue_depth.
    drop(rx);
    assert_eq!(metric_value(&handle.render(), "llm_queue_depth"), Some(0.0));
}

struct ScriptedContinuousSession {
    next_id: u64,
    active: BTreeMap<SequenceId, (usize, usize)>,
}

impl ContinuousSession for ScriptedContinuousSession {
    fn add_request(&mut self, request: GenerationRequest) -> Result<SequenceId, EngineError> {
        let id = SequenceId(self.next_id);
        self.next_id += 1;
        self.active.insert(id, (0, request.max_tokens));
        Ok(id)
    }

    fn remove_sequence(&mut self, id: SequenceId) {
        self.active.remove(&id);
    }

    fn active_count(&self) -> usize {
        self.active.len()
    }

    fn step(&mut self) -> Vec<(SequenceId, StepOutput)> {
        let mut out = Vec::new();
        let mut done = Vec::new();
        for (&id, (emitted, max_tokens)) in &mut self.active {
            *emitted += 1;
            let is_final = *emitted >= *max_tokens;
            out.push((
                id,
                StepOutput::Token(TokenEvent {
                    token_id: *emitted as u32,
                    text: format!("t{emitted}"),
                    is_final,
                    finish_reason: if is_final {
                        Some(FinishReason::Length)
                    } else {
                        None
                    },
                }),
            ));
            if is_final {
                done.push(id);
            }
        }
        for id in done {
            self.active.remove(&id);
        }
        out
    }
}

struct ContinuousMetricsBackend;

impl InferenceBackend for ContinuousMetricsBackend {
    fn model_name(&self) -> &str {
        "qwen-cont-metrics"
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
        _request: &GenerationRequest,
        _is_cancelled: &(dyn Fn() -> bool + Sync),
        _on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        unreachable!()
    }

    fn create_session(&self) -> Result<Option<Box<dyn ContinuousSession>>, EngineError> {
        Ok(Some(Box::new(ScriptedContinuousSession {
            next_id: 1,
            active: BTreeMap::new(),
        })))
    }
}

#[tokio::test]
async fn continuous_mode_records_metrics_and_returns_gauges_to_zero() {
    let _guard = test_lock().lock().await;
    let handle = prometheus_handle();

    let before = handle.render();
    let tokens_before = metric_value(&before, "llm_tokens_generated_total").unwrap_or(0.0);
    let ttft_count_before = metric_value(&before, "llm_ttft_seconds_count").unwrap_or(0.0);
    let itl_count_before = metric_value(&before, "llm_itl_seconds_count").unwrap_or(0.0);
    let batch_count_before = metric_value(&before, "llm_batch_size_count").unwrap_or(0.0);

    let config = SchedulerConfig {
        max_queue_size: 8,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    };
    let (sched, rx) = SchedulerHandle::new(&config);

    // Req 1: 1 token, Req 2: 3 tokens -> 4 generated tokens, 2 TTFT, 2 ITL, 3 step batches.
    let mut r1 = make_request("cm1", "qwen-cont-metrics");
    r1.max_tokens = 1;
    let mut r2 = make_request("cm2", "qwen-cont-metrics");
    r2.max_tokens = 3;

    let mut rx1 = sched.submit(r1, CancellationToken::new()).unwrap();
    let mut rx2 = sched.submit(r2, CancellationToken::new()).unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, Arc::new(ContinuousMetricsBackend), config);
    while rx1.recv().await.is_some() {}
    while rx2.recv().await.is_some() {}

    drop(sched);
    worker.await.unwrap();

    let after = handle.render();
    assert_eq!(metric_value(&after, "llm_queue_depth"), Some(0.0));
    assert_eq!(metric_value(&after, "llm_active_requests"), Some(0.0));
    assert_eq!(
        metric_value(&after, "llm_tokens_generated_total").unwrap_or(0.0) - tokens_before,
        4.0
    );
    assert_eq!(
        metric_value(&after, "llm_ttft_seconds_count").unwrap_or(0.0) - ttft_count_before,
        2.0
    );
    assert_eq!(
        metric_value(&after, "llm_itl_seconds_count").unwrap_or(0.0) - itl_count_before,
        2.0
    );
    assert_eq!(
        metric_value(&after, "llm_batch_size_count").unwrap_or(0.0) - batch_count_before,
        3.0
    );
}

#[tokio::test]
async fn tracks_llm_loaded_models_gauge_across_register_unload_and_shutdown() {
    let _guard = test_lock().lock().await;
    let handle = prometheus_handle();

    let registry = ModelRegistry::new(SchedulerConfig::default());
    assert_eq!(
        metric_value(&handle.render(), "llm_loaded_models"),
        Some(0.0)
    );

    registry
        .register(Arc::new(ScriptedBackend {
            model_name: "m1".into(),
            events: vec![],
        }))
        .unwrap();
    registry
        .register(Arc::new(ScriptedBackend {
            model_name: "m2".into(),
            events: vec![],
        }))
        .unwrap();
    assert_eq!(
        metric_value(&handle.render(), "llm_loaded_models"),
        Some(2.0)
    );

    registry.unload_model("m1").await.unwrap();
    assert_eq!(
        metric_value(&handle.render(), "llm_loaded_models"),
        Some(1.0)
    );

    registry.shutdown().await;
    assert_eq!(
        metric_value(&handle.render(), "llm_loaded_models"),
        Some(0.0)
    );
}
