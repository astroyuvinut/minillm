import torch


class PagedKVCache:
    def __init__(self, cfg, num_blocks, block_size, device, dtype):
        shape = (cfg.num_hidden_layers, num_blocks * block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.offsets = torch.arange(block_size, device=device)

    @staticmethod
    def bytes_per_block(cfg, block_size, dtype):
        return cfg.kv_bytes_per_token(torch.finfo(dtype).bits // 8) * block_size

    @property
    def nbytes(self):
        return self.k.nbytes + self.v.nbytes

    def token_index(self, block_tables):
        b, n = block_tables.shape
        return (block_tables[:, :, None] * self.block_size + self.offsets).reshape(b, n * self.block_size)

    def view(self, slot_mapping, block_tables):
        return PagedView(self, slot_mapping, self.token_index(block_tables))

    def gather_view(self, slot_mapping, token_index):
        return PagedView(self, slot_mapping, token_index)


class PagedView:
    def __init__(self, cache, slot_mapping, token_index):
        self.cache = cache
        self.slot_mapping = slot_mapping
        self.token_index = token_index

    def update(self, layer, k, v):
        b, h, t, d = k.shape
        self.cache.k[layer].index_copy_(0, self.slot_mapping, k.transpose(1, 2).reshape(b * t, h, d))
        self.cache.v[layer].index_copy_(0, self.slot_mapping, v.transpose(1, 2).reshape(b * t, h, d))
        keys = self.cache.k[layer][self.token_index].transpose(1, 2)
        values = self.cache.v[layer][self.token_index].transpose(1, 2)
        return keys, values

    def advance(self, n):
        pass
