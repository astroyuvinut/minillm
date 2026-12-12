import torch

try:
    from minillm.kernels.paged_attention import paged_decode_attention
except ImportError:
    paged_decode_attention = None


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

    def decode_view(self, slot_mapping, block_tables, context_lens):
        return PagedView(self, slot_mapping, None, block_tables, context_lens)


class PagedView:
    def __init__(self, cache, slot_mapping, token_index, block_tables=None, context_lens=None):
        self.cache = cache
        self.slot_mapping = slot_mapping
        self.token_index = token_index
        self.block_tables = block_tables
        self.context_lens = context_lens
        self.fused = context_lens is not None

    def write(self, layer, k, v):
        b, h, t, d = k.shape
        self.cache.k[layer].index_copy_(0, self.slot_mapping, k.transpose(1, 2).reshape(b * t, h, d))
        self.cache.v[layer].index_copy_(0, self.slot_mapping, v.transpose(1, 2).reshape(b * t, h, d))

    def attend(self, layer, q, k, v):
        self.write(layer, k, v)
        out = paged_decode_attention(q[:, :, 0], self.cache.k[layer], self.cache.v[layer], self.block_tables,
                                     self.context_lens, self.cache.block_size)
        return out[:, :, None]

    def update(self, layer, k, v):
        self.write(layer, k, v)
        keys = self.cache.k[layer][self.token_index].transpose(1, 2)
        values = self.cache.v[layer][self.token_index].transpose(1, 2)
        return keys, values

    def advance(self, n):
        pass
