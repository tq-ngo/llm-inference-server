use engine::{select_device, FinishReason, GenerationRequest, InferenceBackend, Qwen2Backend};

/// End-to-end smoke test against the real `Qwen/Qwen2.5-0.5B-Instruct` checkpoint.
///
/// Run manually with:
/// - CPU:   `cargo test -p engine --test qwen2_smoke -- --ignored --nocapture`
/// - Metal: `MACOSX_DEPLOYMENT_TARGET=14.0 cargo test -p engine --features metal --test qwen2_smoke -- --ignored --nocapture`
#[test]
#[ignore = "downloads ~942 MiB model weights from Hugging Face Hub"]
fn qwen2_5_0_5b_generates_tokens_end_to_end() {
    let device = select_device().expect("failed to initialize compute device");
    let backend = Qwen2Backend::from_hf("Qwen/Qwen2.5-0.5B-Instruct", device)
        .expect("failed to load Qwen/Qwen2.5-0.5B-Instruct");

    let request = GenerationRequest {
        request_id: "smoke-test-1".to_string(),
        model_name: backend.model_name().to_string(),
        prompt:
            "<|im_start|>user\nSay hello in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
                .to_string(),
        max_tokens: 16,
        temperature: 0.0,
    };

    let mut output = String::new();
    let mut token_count = 0usize;
    let finish_reason = backend
        .generate(&request, &|| false, &mut |event| {
            output.push_str(&event.text);
            token_count += 1;
        })
        .expect("generation failed");

    eprintln!("generated ({token_count} events, {finish_reason:?}): {output}");
    assert!(token_count > 0, "expected at least one token event");
    assert!(
        !output.trim().is_empty(),
        "expected non-empty generated text"
    );
    assert!(matches!(
        finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));
}
