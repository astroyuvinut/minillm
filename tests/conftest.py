from pathlib import Path

import pytest
import torch

from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"
HAS_GPU = torch.cuda.is_available() and torch.cuda.device_count() > 0
DEVICE = "cuda" if HAS_GPU else "cpu"

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about GPUs.",
    "What is 17 * 23? Show your work.",
]


def pytest_collection_modifyitems(config, items):
    if not CKPT.exists():
        skip = pytest.mark.skip(reason=f"no checkpoint at {CKPT}")
        for item in items:
            if {"model", "hf_model", "tok"} & set(item.fixturenames):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def tok():
    return Tokenizer(CKPT)


@pytest.fixture(scope="session")
def model():
    return load_qwen2(CKPT, device=DEVICE, dtype=torch.float32)


@pytest.fixture(scope="session")
def hf_model():
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32, attn_implementation="sdpa")
    return m.to(DEVICE).eval()
