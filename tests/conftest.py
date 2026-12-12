from pathlib import Path

import pytest
import torch

from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about GPUs.",
    "What is 17 * 23? Show your work.",
]


def pytest_collection_modifyitems(config, items):
    if not CKPT.exists():
        skip = pytest.mark.skip(reason=f"no checkpoint at {CKPT}")
        for item in items:
            if "model" in item.fixturenames or "hf_model" in item.fixturenames:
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
