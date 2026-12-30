use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine::{
    BatchItem, EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent,
};
use scheduler::{ModelRegistry, SchedulerConfig, SchedulerError, SchedulerHandle, SchedulerWorker};
use tokio_util::sync::CancellationToken;

struct RecordingBatchBackend {
    model_name: String,
    observed_batches: Arc<Mutex<Vec<Vec<String>>>>,
    panic_on_batch: bool,
}

impl RecordingBatchBackend {
    fn new(model_name: &str) -> Self {
        Self {
            model_name: model_name.to_string(),
            observed_batches: Arc::new(Mutex::new(Vec::new())),
            panic_on_batch: false,
        }
    }
}

impl InferenceBackend for RecordingBatchBackend {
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
        unreachable!("scheduler should dispatch via generate_batch")
    }

    fn generate_batch(
        &self,
        batch: &mut [BatchItem<'_>],
    ) -> Vec<Result<FinishReason, EngineError>> {
        if self.panic_on_batch {
            panic!("simulated batch panic");
        }
        let ids: Vec<String> = batch
            .iter()
            .map(|item| item.request.request_id.clone())
            .collect();
        self.observed_batches.lock().unwrap().push(ids);

        batch
            .iter_mut()
            .map(|item| {
                if (item.is_cancelled)() {
                    return Ok(FinishReason::Cancelled);
                }
                (item.on_token)(TokenEvent {
                    token_id: 1,
                    text: format!("ok:{}", item.request.request_id),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                });
                Ok(FinishReason::Stop)
            })
            .collect()
    }
}

fn make_request(id: &str, model: &str) -> GenerationRequest {
    GenerationRequest {
        request_id: id.to_string(),
        model_name: model.to_string(),
        prompt: "hello".to_string(),
        max_tokens: 4,
        temperature: 0.0,
    }
}

#[tokio::test]
async fn batches_queued_requests_up_to_max_batch_size() {
    let backend = Arc::new(RecordingBatchBackend::new("qwen-dyn"));
    let batches = Arc::clone(&backend.observed_batches);
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 3,
        max_queue_delay_ms: 50,
        ..Default::default()
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    // Enqueue 5 requests before spawning the worker so batch 1 fills immediately (3) and batch 2 takes the remaining 2.
    let mut receivers = Vec::new();
    for i in 1..=5 {
        receivers.push(
            handle
                .submit(
                    make_request(&format!("req-{i}"), "qwen-dyn"),
                    CancellationToken::new(),
                )
                .unwrap(),
        );
    }

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    for (idx, mut token_rx) in receivers.into_iter().enumerate() {
        let ev = token_rx.recv().await.unwrap().unwrap();
        assert_eq!(ev.text, format!("ok:req-{}", idx + 1));
        assert!(token_rx.recv().await.is_none());
    }

    drop(handle);
    worker.await.unwrap();

    let observed = batches.lock().unwrap().clone();
    assert_eq!(
        observed,
        vec![vec!["req-1", "req-2", "req-3"], vec!["req-4", "req-5"],]
    );
}

#[tokio::test]
async fn flushes_partial_batch_after_max_queue_delay_ms() {
    let backend = Arc::new(RecordingBatchBackend::new("qwen-dyn"));
    let batches = Arc::clone(&backend.observed_batches);
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 4,
        max_queue_delay_ms: 25,
        ..Default::default()
    };
    let (handle, rx) = SchedulerHandle::new(&config);
    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    let start = Instant::now();
    let mut token_rx = handle
        .submit(make_request("solo", "qwen-dyn"), CancellationToken::new())
        .unwrap();

    let ev = token_rx.recv().await.unwrap().unwrap();
    let elapsed = start.elapsed();
    assert_eq!(ev.text, "ok:solo");
    assert!(
        elapsed >= Duration::from_millis(20),
        "expected partial batch to wait roughly max_queue_delay_ms, got {elapsed:?}"
    );

    drop(handle);
    worker.await.unwrap();

    assert_eq!(*batches.lock().unwrap(), vec![vec!["solo"]]);
}

#[tokio::test]
async fn filters_precancelled_and_unknown_model_before_forming_batch() {
    let backend = Arc::new(RecordingBatchBackend::new("qwen-dyn"));
    let batches = Arc::clone(&backend.observed_batches);
    let registry = Arc::new(ModelRegistry::new(backend));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 50,
        ..Default::default()
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    let cancel = CancellationToken::new();
    cancel.cancel();
    let mut rx_cancel = handle
        .submit(make_request("req-cancel", "qwen-dyn"), cancel)
        .unwrap();
    let mut rx_missing = handle
        .submit(
            make_request("req-missing", "no-such-model"),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx_ok1 = handle
        .submit(
            make_request("req-ok1", "qwen-dyn"),
            CancellationToken::new(),
        )
        .unwrap();
    let mut rx_ok2 = handle
        .submit(
            make_request("req-ok2", "qwen-dyn"),
            CancellationToken::new(),
        )
        .unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    assert!(rx_cancel.recv().await.is_none());
    let err = rx_missing.recv().await.unwrap().unwrap_err();
    assert!(matches!(
        err,
        SchedulerError::Engine(EngineError::ModelNotFound(ref name)) if name == "no-such-model"
    ));

    assert_eq!(rx_ok1.recv().await.unwrap().unwrap().text, "ok:req-ok1");
    assert_eq!(rx_ok2.recv().await.unwrap().unwrap().text, "ok:req-ok2");

    drop(handle);
    worker.await.unwrap();

    // The two valid requests must share a single full batch of 2.
    assert_eq!(*batches.lock().unwrap(), vec![vec!["req-ok1", "req-ok2"]]);
}

#[tokio::test]
async fn forwards_panic_to_all_requests_in_batch() {
    let mut backend = RecordingBatchBackend::new("qwen-panic");
    backend.panic_on_batch = true;
    let registry = Arc::new(ModelRegistry::new(Arc::new(backend)));

    let config = SchedulerConfig {
        max_queue_size: 16,
        max_batch_size: 2,
        max_queue_delay_ms: 50,
        ..Default::default()
    };
    let (handle, rx) = SchedulerHandle::new(&config);

    let rx1 = handle
        .submit(make_request("p1", "qwen-panic"), CancellationToken::new())
        .unwrap();
    let rx2 = handle
        .submit(make_request("p2", "qwen-panic"), CancellationToken::new())
        .unwrap();

    let worker = SchedulerWorker::spawn_with_config(rx, registry, config);

    for mut rx in [rx1, rx2] {
        let err = rx.recv().await.unwrap().unwrap_err();
        assert!(matches!(
            err,
            SchedulerError::Engine(EngineError::Inference(ref msg)) if msg.contains("panicked")
        ));
    }

    drop(handle);
    worker.await.unwrap();
}
