from collections import OrderedDict, deque


class NoFreeBlocks(RuntimeError):
    pass


NULL_BLOCK = 0


class BlockManager:
    def __init__(self, num_blocks, block_size, prefix_caching=True, reserve_full=False):
        if num_blocks < 2:
            raise ValueError("need at least one usable block besides the null block")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.reserve_full = reserve_full

        self.free = deque(range(1, num_blocks))
        self.ref = [0] * num_blocks
        self.tables: dict[int, list[int]] = {}

        self.cached: dict[int, int] = {}
        self.block_hash: dict[int, int] = {}
        self.evictable: OrderedDict[int, None] = OrderedDict()

        self.prefix_queried = 0
        self.prefix_hit = 0

    @property
    def usable_blocks(self):
        return self.num_blocks - 1

    @property
    def num_free(self):
        return len(self.free) + len(self.evictable)

    @property
    def num_used(self):
        return self.usable_blocks - self.num_free

    def blocks_for(self, n_tokens):
        return -(-n_tokens // self.block_size)

    def table(self, seq):
        return self.tables[seq.id]

    def block_hashes(self, tokens):
        hashes, prev = [], None
        bs = self.block_size
        for i in range(len(tokens) // bs):
            prev = hash((prev, tuple(tokens[i * bs:(i + 1) * bs])))
            hashes.append(prev)
        return hashes

    def match_prefix(self, tokens):
        if not self.prefix_caching:
            return []
        reusable = (len(tokens) - 1) // self.block_size
        hits = []
        for h in self.block_hashes(tokens)[:reusable]:
            block = self.cached.get(h)
            if block is None:
                break
            hits.append(block)
        return hits

    def _target_tokens(self, seq):
        return seq.max_length if self.reserve_full else len(seq.all_tokens)

    def can_allocate(self, seq, watermark=0):
        hits = self.match_prefix(seq.all_tokens)
        revived = sum(1 for b in hits if self.ref[b] == 0)
        need = self.blocks_for(self._target_tokens(seq)) - len(hits)
        return need + revived <= self.num_free - watermark

    def _take(self):
        if self.free:
            return self.free.popleft()
        if self.evictable:
            block, _ = self.evictable.popitem(last=False)
            del self.cached[self.block_hash.pop(block)]
            return block
        raise NoFreeBlocks("kv cache is out of blocks")

    def allocate(self, seq):
        if seq.id in self.tables:
            raise RuntimeError(f"sequence {seq.id} already has blocks")
        tokens = seq.all_tokens
        hits = self.match_prefix(tokens)
        table = []
        for block in hits:
            if self.ref[block] == 0:
                self.evictable.pop(block)
            self.ref[block] += 1
            table.append(block)

        for _ in range(len(hits), self.blocks_for(self._target_tokens(seq))):
            block = self._take()
            self.ref[block] = 1
            table.append(block)

        self.tables[seq.id] = table
        cached_tokens = len(hits) * self.block_size
        self.prefix_queried += len(tokens)
        self.prefix_hit += cached_tokens
        return cached_tokens

    def commit(self, seq):
        if not self.prefix_caching:
            return
        table = self.tables[seq.id]
        for i, h in enumerate(self.block_hashes(seq.prompt)):
            block = table[i]
            if h in self.cached or block in self.block_hash:
                continue
            self.cached[h] = block
            self.block_hash[block] = h

    def can_append(self, seq):
        return self._needs_block(seq) is False or self.num_free > 0

    def _needs_block(self, seq):
        return (seq.length - 1) // self.block_size >= len(self.tables[seq.id])

    def append(self, seq):
        if self._needs_block(seq):
            block = self._take()
            self.ref[block] = 1
            self.tables[seq.id].append(block)

    def free_seq(self, seq):
        table = self.tables.pop(seq.id, None)
        if table is None:
            return
        for block in reversed(table):
            self.ref[block] -= 1
            if self.ref[block] > 0:
                continue
            if block in self.block_hash:
                self.evictable[block] = None
            else:
                self.free.append(block)

    def slot(self, seq, pos):
        return self.tables[seq.id][pos // self.block_size] * self.block_size + pos % self.block_size

    @property
    def prefix_hit_rate(self):
        return self.prefix_hit / self.prefix_queried if self.prefix_queried else 0.0

    def check(self):
        live = [b for t in self.tables.values() for b in t]
        counts = {}
        for b in live:
            counts[b] = counts.get(b, 0) + 1
        assert NULL_BLOCK not in counts, "null block handed out"
        for b in range(1, self.num_blocks):
            assert self.ref[b] == counts.get(b, 0), f"block {b} ref {self.ref[b]} != {counts.get(b, 0)}"
        free = set(self.free)
        evict = set(self.evictable)
        assert not free & evict
        assert not (free | evict) & set(counts)
        assert len(free) + len(evict) + len(counts) == self.usable_blocks
        assert set(self.block_hash) == set(self.cached.values())
