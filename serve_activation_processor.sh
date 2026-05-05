#!/usr/bin/env bash
set -euo pipefail

SOCKET_PATH="${ACTIVATION_PROCESSOR_SOCKET:-/tmp/vllm-activation-processor.sock}"

uv run --script activation_processor_sidecar.py --socket "${SOCKET_PATH}"
