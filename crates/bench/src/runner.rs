use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context};
use clap::ValueEnum;
use futures::StreamExt;
use proto::inference::v1::inference_service_client::InferenceServiceClient;
use proto::inference::v1::InferRequest;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tonic::Code;

use crate::stats::{BenchSummary, RequestOutcome, RequestSample};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Protocol {
    Http,
    Grpc,
}

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub protocol: Protocol,
    pub endpoint: String,
    pub model: Option<String>,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub concurrency: usize,
    pub requests: usize,
}

#[derive(Debug, Serialize)]
struct HttpCompletionRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    prompt: &'a str,
    max_tokens: usize,
    temperature: f32,
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct SseChunk {
    text: String,
    is_final: bool,
    finish_reason: Option<String>,
}

/// Execute `config.requests` streaming requests at `config.concurrency` against
/// the configured HTTP/SSE or gRPC endpoint and return aggregated latency/throughput stats.
pub async fn run_benchmark(config: BenchConfig) -> anyhow::Result<BenchSummary> {
    if config.concurrency == 0 {
        bail!("concurrency must be at least 1");
    }

    let config = Arc::new(config);
    let semaphore = Arc::new(Semaphore::new(config.concurrency));

    let http_client = match config.protocol {
        Protocol::Http => Some(
            reqwest::Client::builder()
                .build()
                .context("failed to build HTTP client")?,
        ),
        Protocol::Grpc => None,
    };

    let grpc_client = match config.protocol {
        Protocol::Grpc => Some(
            InferenceServiceClient::connect(config.endpoint.clone())
                .await
                .with_context(|| format!("failed to connect to gRPC endpoint {}", config.endpoint))?,
        ),
        Protocol::Http => None,
    };

    let bench_start = Instant::now();
    let mut join_set = JoinSet::new();

    for idx in 0..config.requests {
        let permit = Arc::clone(&semaphore)
            .acquire_owned()
            .await
            .context("concurrency semaphore closed unexpectedly")?;
        let cfg = Arc::clone(&config);
        let http = http_client.clone();
        let grpc = grpc_client.clone();

        join_set.spawn(async move {
            let _permit = permit;
            match cfg.protocol {
                Protocol::Http => {
                    run_http_request(http.expect("http client initialized"), &cfg).await
                }
                Protocol::Grpc => {
                    run_grpc_request(grpc.expect("grpc client initialized"), &cfg, idx).await
                }
            }
        });
    }

    let mut samples = Vec::with_capacity(config.requests);
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(sample) => samples.push(sample),
            Err(join_err) => samples.push(RequestSample {
                outcome: RequestOutcome::Error(format!("worker task panicked: {join_err}")),
                ttft: None,
                itl_samples: Vec::new(),
                total_latency: bench_start.elapsed(),
                completion_tokens: 0,
            }),
        }
    }

    let elapsed = bench_start.elapsed();
    Ok(BenchSummary::from_samples(&samples, elapsed))
}

async fn run_http_request(client: reqwest::Client, cfg: &BenchConfig) -> RequestSample {
    let url = format!("{}/v1/completions", cfg.endpoint.trim_end_matches('/'));
    let body = HttpCompletionRequest {
        model: cfg.model.as_deref(),
        prompt: &cfg.prompt,
        max_tokens: cfg.max_tokens,
        temperature: cfg.temperature,
        stream: true,
    };

    let start = Instant::now();
    let resp = match client.post(&url).json(&body).send().await {
        Ok(resp) => resp,
        Err(err) => {
            return RequestSample {
                outcome: RequestOutcome::Error(err.to_string()),
                ttft: None,
                itl_samples: Vec::new(),
                total_latency: start.elapsed(),
                completion_tokens: 0,
            };
        }
    };

    let status = resp.status();
    if status == StatusCode::TOO_MANY_REQUESTS {
        return RequestSample {
            outcome: RequestOutcome::RateLimited,
            ttft: None,
            itl_samples: Vec::new(),
            total_latency: start.elapsed(),
            completion_tokens: 0,
        };
    }
    if !status.is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        return RequestSample {
            outcome: RequestOutcome::Error(format!("HTTP {status}: {err_text}")),
            ttft: None,
            itl_samples: Vec::new(),
            total_latency: start.elapsed(),
            completion_tokens: 0,
        };
    }

    let mut ttft = None;
    let mut last_token_at: Option<Instant> = None;
    let mut itl_samples = Vec::new();
    let mut completion_tokens = 0usize;
    let mut buf: Vec<u8> = Vec::new();
    let mut current_event: Option<String> = None;
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let bytes = match chunk_res {
            Ok(b) => b,
            Err(err) => {
                return RequestSample {
                    outcome: RequestOutcome::Error(format!("stream read error: {err}")),
                    ttft,
                    itl_samples,
                    total_latency: start.elapsed(),
                    completion_tokens,
                };
            }
        };

        buf.extend_from_slice(&bytes);
        while let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes = buf.drain(..=nl_pos).collect::<Vec<u8>>();
            // Strip trailing '\n' and optional '\r'.
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }

            let line = String::from_utf8_lossy(&line_bytes);
            if line.is_empty() {
                current_event = None;
                continue;
            }
            if let Some(ev) = line.strip_prefix("event:") {
                current_event = Some(ev.trim().to_string());
                continue;
            }
            if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if current_event.as_deref() == Some("error") {
                    return RequestSample {
                        outcome: RequestOutcome::Error(format!("SSE error event: {payload}")),
                        ttft,
                        itl_samples,
                        total_latency: start.elapsed(),
                        completion_tokens,
                    };
                }

                match serde_json::from_str::<SseChunk>(payload) {
                    Ok(parsed) => {
                        let is_stop_sentinel = parsed.is_final
                            && parsed.text.is_empty()
                            && parsed.finish_reason.as_deref() == Some("stop");
                        if !is_stop_sentinel {
                            let now = Instant::now();
                            if ttft.is_none() {
                                ttft = Some(now.duration_since(start));
                            } else if let Some(prev) = last_token_at {
                                itl_samples.push(now.duration_since(prev));
                            }
                            last_token_at = Some(now);
                            completion_tokens += 1;
                        }
                    }
                    Err(err) => {
                        return RequestSample {
                            outcome: RequestOutcome::Error(format!(
                                "invalid SSE chunk JSON: {err}"
                            )),
                            ttft,
                            itl_samples,
                            total_latency: start.elapsed(),
                            completion_tokens,
                        };
                    }
                }
            }
        }
    }

    RequestSample {
        outcome: RequestOutcome::Ok,
        ttft,
        itl_samples,
        total_latency: start.elapsed(),
        completion_tokens,
    }
}

async fn run_grpc_request(
    mut client: InferenceServiceClient<tonic::transport::Channel>,
    cfg: &BenchConfig,
    idx: usize,
) -> RequestSample {
    let req = InferRequest {
        request_id: format!("bench-{idx}"),
        model_name: cfg.model.clone().unwrap_or_default(),
        prompt: cfg.prompt.clone(),
        max_tokens: u32::try_from(cfg.max_tokens).unwrap_or(u32::MAX),
        temperature: cfg.temperature,
    };

    let start = Instant::now();
    let mut stream = match client.stream_infer(req).await {
        Ok(resp) => resp.into_inner(),
        Err(status) => {
            let outcome = if status.code() == Code::ResourceExhausted {
                RequestOutcome::RateLimited
            } else {
                RequestOutcome::Error(format!("gRPC {}: {}", status.code(), status.message()))
            };
            return RequestSample {
                outcome,
                ttft: None,
                itl_samples: Vec::new(),
                total_latency: start.elapsed(),
                completion_tokens: 0,
            };
        }
    };

    let mut ttft = None;
    let mut last_token_at: Option<Instant> = None;
    let mut itl_samples = Vec::new();
    let mut completion_tokens = 0usize;

    loop {
        match stream.message().await {
            Ok(Some(chunk)) => {
                let is_stop_sentinel =
                    chunk.is_final && chunk.token_text.is_empty() && chunk.finish_reason == "stop";
                if !is_stop_sentinel {
                    let now = Instant::now();
                    if ttft.is_none() {
                        ttft = Some(now.duration_since(start));
                    } else if let Some(prev) = last_token_at {
                        itl_samples.push(now.duration_since(prev));
                    }
                    last_token_at = Some(now);
                    completion_tokens += 1;
                }
            }
            Ok(None) => break,
            Err(status) => {
                let outcome = if status.code() == Code::ResourceExhausted {
                    RequestOutcome::RateLimited
                } else {
                    RequestOutcome::Error(format!("gRPC {}: {}", status.code(), status.message()))
                };
                return RequestSample {
                    outcome,
                    ttft,
                    itl_samples,
                    total_latency: start.elapsed(),
                    completion_tokens,
                };
            }
        }
    }

    RequestSample {
        outcome: RequestOutcome::Ok,
        ttft,
        itl_samples,
        total_latency: start.elapsed(),
        completion_tokens,
    }
}
