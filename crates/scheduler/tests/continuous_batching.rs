use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use engine::{
    ContinuousSession, EngineError, FinishReason, GenerationRequest, InferenceBackend, SequenceId,
    StepOutput, TokenEvent,
};
use scheduler::{ModelRegistry, SchedulerConfig, SchedulerError, SchedulerHandle, SchedulerWorker};
use tokio_util::sync::CancellationToken;

struct FakeContinuousSession {
    next_id: u64,
    active: BTreeMap<SequenceId, (String, usize, usize)>, // (req_id, emitted, max_tokens)
    observed_steps: Arc<Mutex<Vec<Vec<String>>>>,
    removed_ids: Arc<Mutex<Vec<String>>>,
    step_barrier: Option<Arc<Barrier>>,
    panic_once: Arc<AtomicBool>,
}

impl ContinuousSession for FakeContinuousSession {
    fn add_request(&mut self, request: GenerationRequest) -> Result<SequenceId, EngineError> {
        let id = SequenceId(self.next_id);
        self.next_id += 1;
        self.active
            .insert(id, (request.request_id, 0, request.max_tokens));
        Ok(id)
    }

    fn remove_sequence(&mut self, id: SequenceId) {
        if let Some((req_id, _, _)) = self.active.remove(&id) {
            self.removed_ids.lock().unwrap().push(req_id);
        }
    }

    fn active_count(&self) -> usize {
        self.active.len()
    }

    fn step(&mut self) -> Vec<(SequenceId, StepOutput)> {
        if self.panic_once.swap(false, Ordering::SeqCst) {
            panic!("simulated continuous step panic");
        }

        let step_members: Vec<String> = self
            .active
            .values()
            .map(|(req_id, _, _)| req_id.clone())
            .collect();
        self.observed_steps.lock().unwrap().push(step_members);

        let mut outputs = Vec::with_capacity(self.active.len());
        let mut finished = Vec::new();
        for (&id, (req_id, emitted, max_tokens)) in &mut self.active {
            *emitted += 1;
            let is_final = *emitted >= *max_tokens;
            outputs.push((
                id,
                StepOutput::Token(TokenEvent {
                    token_id: *emitted as u32,
                    text: format!("{req_id}:{emitted}"),
                    is_final,
                    finish_reason: if is_final {
                        Some(FinishReason::Length)
                    } else {
                        None
                    },
                }),
            ));
            if is_final {
                finished.push(id);
            }
        }
        for id in finished {
            self.active.remove(&id);
        }

        if let Some(barrier) = &self.step_barrier {
            barrier.wait();
        }

        outputs
    }
}

struct FakeContinuousBackend {
    model_name: String,
    observed_steps: Arc<Mutex<Vec<Vec<String>>>>,
    removed_ids: Arc<Mutex<Vec<String>>>,
    step_barrier: Option<Arc<Barrier>>,
    panic_once: Arc<AtomicBool>,
}

impl FakeContinuousBackend {
    fn new(model_name: &str) -> Self {
        Self {
            model_name: model_name.to_string(),
            observed_steps: Arc::new(Mutex::new(Vec::new())),
            removed_ids: Arc::new(Mutex::new(Vec::new())),
            step_barrier: None,
            panic_once: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl InferenceBackend for FakeContinuousBackend {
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
        _is_cancelled: &(dyn Fn() -> bool + Sync),
        _on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        unreachable!("continuous mode should use create_session")
    }

    fn create_session(&self) -> Result<Option<Box<dyn ContinuousSession>>, EngineError> {
        Ok(Some(Box::new(FakeContinuousSession {
            next_id: 1,
            active: BTreeMap::new(),
            observed_steps: Arc::clone(&self.observed_steps),
            removed_ids: Arc::clone(&self.removed_ids),
            step_barrier: self.step_barrier.clone(),
            panic_once: Arc::clone(&self.panic_once),
        })))
    }
}

fn make_request(id: &str, model: &str, max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        request_id: id.to_string(),
        model_name: model.to_string(),
        prompt: "hello".to_string(),
        max_tokens,
        temperature: 0.0,
    }
}

#[tokio::test]
async fn evicts_finished_request_and_admits_waiting_request_mid_batch() {
    let backend = Arc::new(FakeContinuousBackend::new("qwen-cont"));
    let steps = Arc::clone(&backend.observed_steps);
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    // Enqueue 3 requests before spawning:
    // - req-short (1 token) + req-long (4 tokens) fill max_batch_size=2 on step 1
    // - req-waiting (2 tokens) must be admitted immediately on step 2 after req-short exits!
    let mut rx_short = handle
        .submit(
            make_request("short", "qwen-cont", 1),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx_long = handle
        .submit(
            make_request("long", "qwen-cont", 4),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx_waiting = handle
        .submit(
            make_request("waiting", "qwen-cont", 2),
            CancellationToken::new(),
        )
        .unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    let mut short_tokens = Vec::new();
    while let Some(ev) = rx_short.recv().await {
        short_tokens.push(ev.unwrap().text);
    }
    let mut waiting_tokens = Vec::new();
    while let Some(ev) = rx_waiting.recv().await {
        waiting_tokens.push(ev.unwrap().text);
    }
    let mut long_tokens = Vec::new();
    while let Some(ev) = rx_long.recv().await {
        long_tokens.push(ev.unwrap().text);
    }

    drop(handle);
    worker.await.unwrap();

    assert_eq!(short_tokens, vec!["short:1"]);
    assert_eq!(waiting_tokens, vec!["waiting:1", "waiting:2"]);
    assert_eq!(long_tokens, vec!["long:1", "long:2", "long:3", "long:4"]);

    // Verify exact iteration-level batch composition across all 4 steps:
    // Step 1: [short, long] -> short finishes & evicted
    // Step 2: [long, waiting] -> waiting admitted mid-batch while long is still running!
    // Step 3: [long, waiting] -> waiting finishes & evicted
    // Step 4: [long] -> long finishes
    assert_eq!(
        *steps.lock().unwrap(),
        vec![
            vec!["short", "long"],
            vec!["long", "waiting"],
            vec!["long", "waiting"],
            vec!["long"],
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_mid_stream_evicts_sequence_from_session_immediately() {
    let barrier = Arc::new(Barrier::new(2));
    let mut backend = FakeContinuousBackend::new("qwen-cont");
    backend.step_barrier = Some(Arc::clone(&barrier));
    let removed = Arc::clone(&backend.removed_ids);
    let registry = Arc::new(ModelRegistry::new(Arc::new(backend)));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    let cancel = CancellationToken::new();
    let mut rx_cancel = handle
        .submit(make_request("cancel-me", "qwen-cont", 4), cancel.clone())
        .unwrap();
    let mut rx_keep = handle
        .submit(
            make_request("keep-me", "qwen-cont", 2),
            CancellationToken::new(),
        )
        .unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    // Release step 1 so both requests emit their first token.
    barrier.wait();
    assert_eq!(rx_cancel.recv().await.unwrap().unwrap().text, "cancel-me:1");
    assert_eq!(rx_keep.recv().await.unwrap().unwrap().text, "keep-me:1");

    // Cancel `cancel-me` before step 2 completes (or before step 2 starts).
    cancel.cancel();
    barrier.wait();

    // `keep-me` completes its second token; `cancel-me` stops and is evicted.
    assert_eq!(rx_keep.recv().await.unwrap().unwrap().text, "keep-me:2");
    assert!(rx_keep.recv().await.is_none());
    while let Some(Ok(_)) = rx_cancel.recv().await {}

    drop(handle);
    worker.await.unwrap();

    assert!(
        removed.lock().unwrap().iter().any(|id| id == "cancel-me"),
        "expected cancelled sequence to be evicted via remove_sequence"
    );
}

#[tokio::test]
async fn forwards_panic_to_all_active_requests_and_recovers_for_next_request() {
    let backend = Arc::new(FakeContinuousBackend::new("qwen-panic"));
    backend.panic_once.store(true, Ordering::SeqCst);
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    let mut rx1 = handle
        .submit(
            make_request("p1", "qwen-panic", 2),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx2 = handle
        .submit(
            make_request("p2", "qwen-panic", 2),
            CancellationToken::new(),
        )
        .unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    for rx in [&mut rx1, &mut rx2] {
        let err = rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(
            err,
            SchedulerError::Engine(EngineError::Inference(ref msg)) if msg.contains("panicked")
        ));
    }

    // Worker recovers with a fresh session for subsequent requests.
    let mut rx_ok = handle
        .submit(
            make_request("recovered", "qwen-panic", 1),
            CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(rx_ok.recv().await.unwrap().unwrap().text, "recovered:1");
    assert!(rx_ok.recv().await.is_none());

    drop(handle);
    worker.await.unwrap();
}

#[tokio::test]
async fn graceful_drain_completes_active_and_queued_requests_in_continuous_mode() {
    let backend = Arc::new(FakeContinuousBackend::new("qwen-drain"));
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    let mut rx1 = handle
        .submit(
            make_request("d1", "qwen-drain", 2),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx2 = handle
        .submit(
            make_request("d2", "qwen-drain", 3),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx3 = handle
        .submit(
            make_request("d3", "qwen-drain", 1),
            CancellationToken::new(),
        )
        .unwrap();

    // Initiate graceful drain immediately by dropping the only SchedulerHandle.
    drop(handle);

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    let mut out1 = Vec::new();
    while let Some(ev) = rx1.recv().await {
        out1.push(ev.unwrap().text);
    }
    let mut out2 = Vec::new();
    while let Some(ev) = rx2.recv().await {
        out2.push(ev.unwrap().text);
    }
    let mut out3 = Vec::new();
    while let Some(ev) = rx3.recv().await {
        out3.push(ev.unwrap().text);
    }

    worker.await.unwrap();

    assert_eq!(out1, vec!["d1:1", "d1:2"]);
    assert_eq!(out2, vec!["d2:1", "d2:2", "d2:3"]);
    assert_eq!(out3, vec!["d3:1"]);
}
