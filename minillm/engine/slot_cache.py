import torch


class SlotCache:
    def __init__(self, cfg, num_slots, max_len, device, dtype):
        padded = -(-max_len // 16) * 16
        shape = (cfg.num_hidden_layers, num_slots, cfg.num_key_value_heads, padded, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.num_slots = num_slots
        self.max_len = max_len
        self.capacity = shape[3]
        self.free = list(range(num_slots - 1, -1, -1))

    def allocate(self):
        if not self.free:
            raise RuntimeError("no free slots")
        return self.free.pop()

    def release(self, slot):
        self.free.append(slot)

    @property
    def used(self):
        return self.num_slots - len(self.free)

    def prefill_view(self, slot, start=0):
        return _PrefillView(self, slot, start)

    def decode_view(self, slots, write_pos, kv_len):
        return _DecodeView(self, slots, write_pos, kv_len)

    def full_view(self, write_pos):
        return _FullView(self, write_pos)

    @property
    def nbytes(self):
        return self.k.nbytes + self.v.nbytes


class _PrefillView:
    def __init__(self, cache, slot, start):
        self.cache, self.slot, self.length = cache, slot, start

    def update(self, layer, k, v):
        end = self.length + k.shape[2]
        self.cache.k[layer, self.slot, :, self.length:end] = k[0]
        self.cache.v[layer, self.slot, :, self.length:end] = v[0]
        return self.cache.k[layer, self.slot:self.slot + 1, :, :end], self.cache.v[layer, self.slot:self.slot + 1, :, :end]

    def advance(self, n):
        self.length += n


class _FullView:
    def __init__(self, cache, write_pos):
        self.cache = cache
        self.write_pos = write_pos
        self.rows = torch.arange(cache.num_slots, device=cache.k.device)

    def update(self, layer, k, v):
        self.cache.k[layer, self.rows, :, self.write_pos] = k[:, :, 0]
        self.cache.v[layer, self.rows, :, self.write_pos] = v[:, :, 0]
        return self.cache.k[layer], self.cache.v[layer]

    def advance(self, n):
        pass


class _DecodeView:
    def __init__(self, cache, slots, write_pos, kv_len):
        self.cache, self.slots, self.write_pos, self.kv_len = cache, slots, write_pos, kv_len

    def update(self, layer, k, v):
        self.cache.k[layer, self.slots, :, self.write_pos] = k[:, :, 0]
        self.cache.v[layer, self.slots, :, self.write_pos] = v[:, :, 0]
        return self.cache.k[layer, self.slots, :, :self.kv_len], self.cache.v[layer, self.slots, :, :self.kv_len]

    def advance(self, n):
        pass
