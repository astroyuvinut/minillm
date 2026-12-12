import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("w8a16", "w8a8")
MIN_ROWS = 32

try:
    from minillm.kernels.int8_matmul import w8a16_matmul
except ImportError:
    w8a16_matmul = None


def quantize_per_channel(weight):
    w = weight.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


class Int8Linear(nn.Module):
    def __init__(self, qweight, scale, bias, mode, out_dtype):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.out_dtype = out_dtype
        self.in_features = qweight.shape[1]
        self.out_features = qweight.shape[0]
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.float())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.fused_kernel = w8a16_matmul is not None

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode):
        q, scale = quantize_per_channel(linear.weight.data)
        return cls(q, scale, linear.bias, mode, linear.weight.dtype)

    def dequantized(self):
        return (self.qweight.float() * self.scale[:, None]).to(self.out_dtype)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, self.in_features)
        if self.mode == "w8a16" and self.fused_kernel and x.is_cuda:
            out = w8a16_matmul(x, self.qweight, self.scale, self.bias)
            return out.reshape(*shape[:-1], self.out_features)
        out = F.linear(x, self.dequantized()) if self.mode == "w8a16" else self._w8a8(x)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape[:-1], self.out_features)

    def _w8a8(self, x):
        rows = x.shape[0]
        if rows < MIN_ROWS:
            x = F.pad(x, (0, 0, 0, MIN_ROWS - rows))
        xf = x.float()
        x_scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        xq = torch.round(xf / x_scale).clamp(-127, 127).to(torch.int8)
        acc = torch._int_mm(xq, self.qweight.t())
        out = (acc.float() * x_scale * self.scale).to(self.out_dtype)
        return out[:rows]

    def extra_repr(self):
        kernel = "triton" if self.mode == "w8a16" and self.fused_kernel else "torch"
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}, kernel={kernel}"


class Int8Embedding(nn.Module):
    def __init__(self, qweight, scale, out_dtype):
        super().__init__()
        self.out_dtype = out_dtype
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding):
        q, scale = quantize_per_channel(embedding.weight.data)
        return cls(q, scale.float(), embedding.weight.dtype)

    def forward(self, ids):
        return (self.qweight[ids].float() * self.scale[ids, None]).to(self.out_dtype)


def quantize_model(model, mode="w8a16", lm_head=True):
    targets = []
    for block in model.blocks:
        for parent in (block.attn, block.mlp):
            for name, child in parent.named_children():
                if isinstance(child, nn.Linear):
                    targets.append((parent, name, child))

    for parent, name, linear in targets:
        setattr(parent, name, Int8Linear.from_linear(linear, mode))

    if lm_head:
        tied = model.lm_head.weight is model.embed.weight
        head = Int8Linear.from_linear(model.lm_head, mode)
        model.lm_head = head
        if tied:
            model.embed = Int8Embedding(head.qweight, head.scale, head.out_dtype)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def weight_bytes(model):
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t is None or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
