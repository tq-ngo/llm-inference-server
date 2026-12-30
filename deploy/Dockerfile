# Multi-stage CPU Dockerfile (for CUDA on GCP NVIDIA T4, use deploy/Dockerfile.cuda)
# Build CPU image:
#   docker build -f deploy/Dockerfile -t llm-inference-server:cpu .

FROM rust:slim-bookworm AS builder
ARG FEATURES=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    protobuf-compiler \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked -p server --no-default-features --features "${FEATURES}"

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/server /usr/local/bin/llm-inference-server

EXPOSE 8080 8081
ENTRYPOINT ["/usr/local/bin/llm-inference-server"]
CMD ["--http-addr", "0.0.0.0:8080", "--grpc-addr", "0.0.0.0:8081"]
