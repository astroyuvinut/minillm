import torch


class KVCache:
    def __init__(self, cfg, batch_size, max_len, device, dtype):
        shape = (cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0

    def update(self, layer, k, v):
        end = self.length + k.shape[2]
        if end > self.max_len:
            raise RuntimeError(f"kv cache full ({end} > {self.max_len})")
        self.k[layer, :, :, self.length:end] = k
        self.v[layer, :, :, self.length:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n):
        self.length += n

    def reset(self):
        self.length = 0

    @property
    def nbytes(self):
        return self.k.nbytes + self.v.nbytes
