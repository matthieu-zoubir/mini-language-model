# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Load the trained byte-level BPE tokenizer, check its special ids, encode / decode / chunk."""

import os

import numpy as np
from tokenizers import Tokenizer

from config import CLS_ID, SEP_ID, SPECIAL_TOKENS, PathsConfig


def verify_special_tokens(tok: Tokenizer) -> None:
    """The model hardcodes [PAD]=0 ... [MASK]=4 (config.py); a mismatch would silently corrupt training."""
    for expected_id, token in enumerate(SPECIAL_TOKENS):
        got = tok.token_to_id(token)
        if got != expected_id:
            raise ValueError(f"Special token {token} has id {got}, expected {expected_id} (config.SPECIAL_TOKENS).")


def chunk_token_ids(ids, max_len: int, max_chunks=None, min_last_fraction: float = 0.5):
    """Split a whole document into [CLS] ... [SEP] sequences of at most `max_len` tokens.

    No overlap, except for the last chunk: if the tail is shorter than half a chunk it is
    slid back so it ends the document with a full window (a small overlap, once).
    With `max_chunks`, keep evenly spaced chunks (beginning, middle and end of long speeches).
    """
    body = max_len - 2
    ids = list(ids)
    if len(ids) <= body:
        return [[CLS_ID] + ids + [SEP_ID]]
    starts = list(range(0, len(ids), body))
    if len(ids) - starts[-1] < min_last_fraction * body:
        starts[-1] = len(ids) - body
    if max_chunks is not None and len(starts) > max_chunks:
        picks = np.unique(np.linspace(0, len(starts) - 1, max_chunks).round().astype(int))
        starts = [starts[i] for i in picks]
    return [[CLS_ID] + ids[s : s + body] + [SEP_ID] for s in starts]


class TextTokenizer:
    def __init__(self, tok: Tokenizer, path=None):
        verify_special_tokens(tok)
        if hasattr(tok, "encode_special_tokens"):
            tok.encode_special_tokens = True  # a literal "[MASK]" in a speech stays plain text
        self.tok, self.path = tok, path
        self.vocab_size = tok.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

    def encode_batch(self, texts, add_special_tokens: bool = False):
        return [e.ids for e in self.tok.encode_batch(list(texts), add_special_tokens=add_special_tokens)]

    def tokens(self, text: str):
        return self.tok.encode(text, add_special_tokens=False).tokens

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        text = self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)
        return text[1:] if text.startswith(" ") else text  # undo the ByteLevel prefix space

    def encode_chunks(self, text: str, max_len: int, max_chunks=None):
        return chunk_token_ids(self.encode(text, add_special_tokens=False), max_len, max_chunks)


def load_tokenizer(path: str = PathsConfig.tokenizer_file) -> TextTokenizer:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No tokenizer at {path}. Train it first:\n"
            "  python -m tokenizer.train_tokenizer --input data/processed/corpus_clean.csv --text-column text"
        )
    return TextTokenizer(Tokenizer.from_file(path), path)
