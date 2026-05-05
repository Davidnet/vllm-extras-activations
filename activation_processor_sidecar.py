#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "fastapi>=0.136.1",
#   "uvicorn>=0.46.0",
# ]
# ///
from __future__ import annotations

import argparse
import os

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field


class ActivationExplanationRequest(BaseModel):
    request_id: str
    model: str
    choice_index: int | None = None
    activations: dict[int, list[float]] = Field(default_factory=dict)


class ActivationExplanationResponse(BaseModel):
    explanations: dict[int, dict[str, int]]


app = FastAPI()


@app.post("/v1/activation_explanations")
async def create_activation_explanations(
    request: ActivationExplanationRequest,
) -> ActivationExplanationResponse:
    explanations: dict[int, dict[str, int]] = {}
    for layer_idx, vector in request.activations.items():
        explanations[layer_idx] = {"length": len(vector)}
    return ActivationExplanationResponse(explanations=explanations)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Activation processor sidecar for vLLM activation outputs."
    )
    parser.add_argument(
        "--socket",
        default=os.environ.get(
            "ACTIVATION_PROCESSOR_SOCKET",
            "/tmp/vllm-activation-processor.sock",
        ),
        help="Unix domain socket path to bind.",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("ACTIVATION_PROCESSOR_LOG_LEVEL", "info"),
        help="Uvicorn log level.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    socket_dir = os.path.dirname(args.socket)
    if socket_dir:
        os.makedirs(socket_dir, exist_ok=True)
    if os.path.exists(args.socket):
        os.unlink(args.socket)

    uvicorn.run(
        "activation_processor_sidecar:app",
        uds=args.socket,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
