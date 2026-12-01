# syntax=docker/dockerfile:1.7
FROM debian:bookworm-slim

ARG TARGETARCH
RUN test "${TARGETARCH}" = "arm64"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libssl3 \
        libstdc++6 \
        python3 \
        zlib1g \
        libzstd1 \
    && rm -rf /var/lib/apt/lists/*

# HailoRT runtime pinned to the version used by the model manifests.
COPY lib/libhailort.so.5.1.1 /usr/lib/libhailort.so.5.1.1
RUN ln -sf /usr/lib/libhailort.so.5.1.1 /usr/lib/libhailort.so \
    && ldconfig

COPY bin/hailo-ollama /usr/local/bin/hailo-ollama
COPY manifests/ /usr/share/hailo-ollama/models/manifests/
COPY config/hailo-ollama.json /etc/xdg/hailo-ollama/hailo-ollama.json
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY chat_cli.py /usr/local/bin/chat_cli.py

RUN chmod 0755 /usr/local/bin/hailo-ollama /usr/local/bin/entrypoint.sh /usr/local/bin/chat_cli.py \
    && mkdir -p /usr/share/hailo-ollama/models/blob

ENV HAILO_OLLAMA_MODEL=deepseek_r1_distill_qwen:1.5b \
    HAILO_OLLAMA_PULL=1

EXPOSE 8000
VOLUME ["/usr/share/hailo-ollama/models/blob"]

CMD ["chat"]
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]