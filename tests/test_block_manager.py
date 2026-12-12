import random
from dataclasses import dataclass, field
from itertools import count

import pytest

from minillm.engine.block_manager import NULL_BLOCK, BlockManager, NoFreeBlocks

_ids = count()


@dataclass(eq=False)
class FakeSeq:
    prompt: list
    max_tokens: int = 16
    output: list = field(default_factory=list)
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def all_tokens(self):
        return self.prompt + self.output

    @property
    def length(self):
        return len(self.prompt) + len(self.output)

    @property
    def max_length(self):
        return len(self.prompt) + self.max_tokens


def grow(bm, seq, n):
    for _ in range(n):
        seq.output.append(7)
        bm.append(seq)


def test_allocate_rounds_up_and_never_hands_out_null_block():
    bm = BlockManager(num_blocks=10, block_size=4, prefix_caching=False)
    seq = FakeSeq(list(range(9)))
    bm.allocate(seq)
    assert len(bm.table(seq)) == 3
    assert NULL_BLOCK not in bm.table(seq)
    assert bm.num_free == 6
    bm.check()


def test_append_adds_block_only_at_boundary():
    bm = BlockManager(num_blocks=10, block_size=4, prefix_caching=False)
    seq = FakeSeq(list(range(4)))
    bm.allocate(seq)
    assert len(bm.table(seq)) == 1
    grow(bm, seq, 1)
    assert len(bm.table(seq)) == 2
    grow(bm, seq, 3)
    assert len(bm.table(seq)) == 2
    grow(bm, seq, 1)
    assert len(bm.table(seq)) == 3
    bm.check()


def test_slot_mapping():
    bm = BlockManager(num_blocks=10, block_size=4, prefix_caching=False)
    seq = FakeSeq(list(range(6)))
    bm.allocate(seq)
    b0, b1 = bm.table(seq)
    assert bm.slot(seq, 0) == b0 * 4
    assert bm.slot(seq, 3) == b0 * 4 + 3
    assert bm.slot(seq, 5) == b1 * 4 + 1


def test_free_returns_everything():
    bm = BlockManager(num_blocks=10, block_size=4, prefix_caching=False)
    seqs = [FakeSeq(list(range(n))) for n in (3, 8, 5)]
    for s in seqs:
        bm.allocate(s)
    for s in seqs:
        bm.free_seq(s)
    assert bm.num_free == bm.usable_blocks
    bm.check()


def test_out_of_blocks():
    bm = BlockManager(num_blocks=3, block_size=4, prefix_caching=False)
    seq = FakeSeq(list(range(8)))
    assert bm.can_allocate(seq)
    bm.allocate(seq)
    assert not bm.can_allocate(FakeSeq([1]))
    seq.output.append(1)
    assert not bm.can_append(seq)
    with pytest.raises(NoFreeBlocks):
        bm.append(seq)


def test_reserve_full_takes_max_length_up_front():
    bm = BlockManager(num_blocks=20, block_size=4, prefix_caching=False, reserve_full=True)
    seq = FakeSeq(list(range(5)), max_tokens=11)
    bm.allocate(seq)
    assert len(bm.table(seq)) == 4
    grow(bm, seq, 11)
    assert len(bm.table(seq)) == 4


def test_prefix_hit_reuses_blocks_after_commit():
    bm = BlockManager(num_blocks=20, block_size=4)
    system = list(range(100, 112))
    a = FakeSeq(system + [1, 2])
    assert bm.allocate(a) == 0
    bm.commit(a)
    b = FakeSeq(system + [3, 4, 5])
    assert bm.allocate(b) == 12
    assert bm.table(b)[:3] == bm.table(a)[:3]
    assert bm.table(b)[3] != bm.table(a)[3]
    assert all(bm.ref[x] == 2 for x in bm.table(a)[:3])
    bm.check()


def test_prefix_never_covers_last_token():
    bm = BlockManager(num_blocks=20, block_size=4)
    prompt = list(range(8))
    a = FakeSeq(prompt)
    bm.allocate(a)
    bm.commit(a)
    b = FakeSeq(list(prompt))
    assert bm.allocate(b) == 4
    assert bm.table(b)[1] != bm.table(a)[1]
    bm.check()


def test_no_hit_before_commit():
    bm = BlockManager(num_blocks=20, block_size=4)
    a = FakeSeq(list(range(9)))
    bm.allocate(a)
    assert bm.allocate(FakeSeq(list(range(9)))) == 0


def test_freed_cached_blocks_are_evictable_and_revivable():
    bm = BlockManager(num_blocks=6, block_size=4)
    a = FakeSeq(list(range(9)))
    bm.allocate(a)
    bm.commit(a)
    bm.free_seq(a)
    assert len(bm.evictable) == 2 and bm.num_free == bm.usable_blocks
    b = FakeSeq(list(range(9)) + [50])
    assert bm.allocate(b) == 8
    assert len(bm.evictable) == 0
    bm.check()


def test_eviction_when_pool_is_full():
    bm = BlockManager(num_blocks=5, block_size=4)
    a = FakeSeq(list(range(13)))
    bm.allocate(a)
    bm.commit(a)
    bm.free_seq(a)
    other = FakeSeq(list(range(500, 516)))
    assert bm.can_allocate(other)
    bm.allocate(other)
    assert not bm.cached
    bm.check()


def test_different_prefix_same_block_content_does_not_hit():
    bm = BlockManager(num_blocks=20, block_size=4)
    a = FakeSeq([1, 1, 1, 1, 2, 2, 2, 2, 9])
    bm.allocate(a)
    bm.commit(a)
    b = FakeSeq([3, 3, 3, 3, 2, 2, 2, 2, 9])
    assert bm.allocate(b) == 0


def test_random_workload_keeps_invariants():
    rng = random.Random(0)
    bm = BlockManager(num_blocks=64, block_size=4)
    prefixes = [[rng.randrange(1000) for _ in range(rng.choice([4, 8, 12]))] for _ in range(4)]
    live = []
    for step in range(2000):
        op = rng.random()
        if op < 0.3:
            seq = FakeSeq(rng.choice(prefixes) + [rng.randrange(1000) for _ in range(rng.randrange(1, 9))],
                          max_tokens=rng.randrange(1, 20))
            if bm.can_allocate(seq):
                bm.allocate(seq)
                bm.commit(seq)
                live.append(seq)
        elif op < 0.8 and live:
            seq = rng.choice(live)
            seq.output.append(rng.randrange(1000))
            if bm.can_append(seq):
                bm.append(seq)
            else:
                seq.output.pop()
        elif live:
            bm.free_seq(live.pop(rng.randrange(len(live))))
        bm.check()
    for s in live:
        bm.free_seq(s)
    bm.check()
    assert bm.num_free == bm.usable_blocks
    assert bm.prefix_hit > 0
