import re
from pathlib import Path

import torch
from safetensors import safe_open

from .config import Qwen2Config
from .qwen2 import Qwen2

LAYER_KEYS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "self_attn.q_proj.weight": "attn.q.weight",
    "self_attn.q_proj.bias": "attn.q.bias",
    "self_attn.k_proj.weight": "attn.k.weight",
    "self_attn.k_proj.bias": "attn.k.bias",
    "self_attn.v_proj.weight": "attn.v.weight",
    "self_attn.v_proj.bias": "attn.v.bias",
    "self_attn.o_proj.weight": "attn.o.weight",
    "mlp.gate_proj.weight": "mlp.gate.weight",
    "mlp.up_proj.weight": "mlp.up.weight",
    "mlp.down_proj.weight": "mlp.down.weight",
}

TOP_KEYS = {
    "model.embed_tokens.weight": "embed.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.(.+)")


def rename(hf_key):
    if hf_key in TOP_KEYS:
        return TOP_KEYS[hf_key]
    m = LAYER_RE.fullmatch(hf_key)
    if m and m.group(2) in LAYER_KEYS:
        return f"blocks.{m.group(1)}.{LAYER_KEYS[m.group(2)]}"
    raise KeyError(f"don't know where {hf_key} goes")


FUSED = {
    "attn.qkv": ("attn.q", "attn.k", "attn.v"),
    "mlp.gate_up": ("mlp.gate", "mlp.up"),
}


def fuse(state, num_layers):
    for i in range(num_layers):
        for fused, parts in FUSED.items():
            for kind in ("weight", "bias"):
                keys = [f"blocks.{i}.{p}.{kind}" for p in parts]
                if all(k in state for k in keys):
                    state[f"blocks.{i}.{fused}.{kind}"] = torch.cat([state.pop(k) for k in keys], dim=0)
                elif any(k in state for k in keys):
                    raise KeyError(f"layer {i}: only some of {keys} present")


def load_qwen2(path, device="cuda", dtype=torch.float16):
    path = Path(path)
    cfg = Qwen2Config.from_dir(path)

    state = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                state[rename(key)] = f.get_tensor(key).to(device=device, dtype=dtype)

    fuse(state, cfg.num_hidden_layers)
    if cfg.tie_word_embeddings:
        state["lm_head.weight"] = state["embed.weight"]

    with torch.device("meta"):
        model = Qwen2(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"bad checkpoint, missing={missing} unexpected={unexpected}")

    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed.weight

    return model.eval()
