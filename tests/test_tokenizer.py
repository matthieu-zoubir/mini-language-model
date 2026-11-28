# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
import pytest

from config import CLS_ID, SEP_ID, SPECIAL_TOKENS, UNK_ID
from tokenizer.load_tokenizer import chunk_token_ids, verify_special_tokens
from tokenizer.test_tokenizer import PROBES


def test_special_token_ids(tiny_tokenizer):
    for i, token in enumerate(SPECIAL_TOKENS):
        assert tiny_tokenizer.tok.token_to_id(token) == i
    verify_special_tokens(tiny_tokenizer.tok)


def test_roundtrip_keeps_accents_emojis_scripts(tiny_tokenizer):
    # Byte-level BPE: even scripts never seen in training (Chinese) decode back exactly.
    for text in PROBES.values():
        ids = tiny_tokenizer.encode(text, add_special_tokens=False)
        assert UNK_ID not in ids
        assert tiny_tokenizer.decode(ids) == text


def test_special_tokens_added_and_literal_mask_is_text(tiny_tokenizer):
    ids = tiny_tokenizer.encode("Très bien !")
    assert ids[0] == CLS_ID and ids[-1] == SEP_ID
    assert 4 not in tiny_tokenizer.encode("a [MASK] b", add_special_tokens=False)


def test_vocab_size(tiny_tokenizer):
    assert 261 < tiny_tokenizer.vocab_size <= 400  # 256 bytes + 5 specials + merges


@pytest.mark.parametrize("n", [0, 1, 10, 254, 255, 300, 508, 600, 1000])
def test_chunking_covers_document(n):
    ids = list(range(5, 5 + n))
    chunks = chunk_token_ids(ids, max_len=256)
    assert all(len(c) <= 256 and c[0] == CLS_ID and c[-1] == SEP_ID for c in chunks)
    covered = {t for c in chunks for t in c[1:-1]}
    assert covered == set(ids)  # nothing truncated
    assert len(chunks) == max(1, -(-n // 254))  # ceil(n / 254): no extra chunk


def test_short_tail_is_slid_back():
    chunks = chunk_token_ids(list(range(5, 5 + 260)), max_len=256)  # 254 + 6
    assert len(chunks) == 2 and len(chunks[1]) == 256  # tail filled with a small overlap


def test_max_chunks_spreads_over_document():
    ids = list(range(5, 5 + 254 * 10))
    chunks = chunk_token_ids(ids, max_len=256, max_chunks=3)
    assert len(chunks) == 3
    assert chunks[0][1] == ids[0] and chunks[-1][-2] == ids[-1]
