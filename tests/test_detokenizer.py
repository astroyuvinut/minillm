import pytest

from minillm.server.detokenizer import IncrementalDetokenizer

TEXTS = [
    "Hello, world! This is a plain ASCII sentence.",
    "混合语言 text with 中文字符 and emoji 🚀🔥 plus accents: café, naïve.",
    "Code: def f(x):\n    return x ** 2  # done\n\n\tTabs and   spaces.",
]


@pytest.mark.parametrize("text", TEXTS)
def test_incremental_decode_matches_full_decode(tok, text):
    ids = tok.encode(text)
    detok = IncrementalDetokenizer(tok)
    pieces = [detok.add(t) for t in ids] + [detok.flush()]
    assert "".join(pieces) == tok.decode(ids)
    assert all("�" not in p for p in pieces)


@pytest.mark.parametrize("stop", ["world", "sentence.", "s a pl", ", w"])
def test_stop_string_is_never_emitted(tok, stop):
    text = TEXTS[0]
    detok = IncrementalDetokenizer(tok, [stop, "zzzz"])
    out = ""
    for t in tok.encode(text):
        out += detok.add(t)
        if detok.stopped:
            break
    out += detok.flush()
    assert detok.stopped
    assert out == text[:text.index(stop)]


def test_no_stop_emits_everything_after_flush(tok):
    detok = IncrementalDetokenizer(tok, ["not present at all"])
    ids = tok.encode(TEXTS[0])
    out = "".join(detok.add(t) for t in ids) + detok.flush()
    assert out == TEXTS[0] and not detok.stopped
