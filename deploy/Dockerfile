# Multi-stage Dockerfile (completed in Milestone 5)
# Build CPU image locally:
#   docker build -f deploy/Dockerfile -t llm-inference-server:cpu .
# Build CUDA image for AWS GPU EC2:
#   docker build -f deploy/Dockerfile --build-arg FEATURES=cuda -t llm-inference-server:cuda .

FROM rust:1.85-slim AS builder
ARG FEATURES=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    protobuf-compiler \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Cargo.toml ./
COPY crates ./crates

RUN cargo build --release -p server --no-default-features --features "${FEATURES}"

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/server /usr/local/bin/llm-inference-server

EXPOSE 8080 8081
ENTRYPOINT ["/usr/local/bin/llm-inference-server"]
CMD ["--http-addr", "0.0.0.0:8080", "--grpc-addr", "0.0.0.0:8081"]
