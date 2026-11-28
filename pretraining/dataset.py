# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Pre-tokenised corpus on disk, document-level MLM dataset, length-grouped token-budget batches.

Storage (written by `scripts/prepare_data.py mlm`): `<split>.bin` = every document's
token ids back to back (uint16), `<split>.idx.npy` = start offsets (n_docs + 1).
The .bin is memory-mapped, so 1 M documents cost almost no RAM.

Sampling is per DOCUMENT: one sample = one document per epoch (or `chunks_per_long_doc`
random windows for long ones), so a few very long speeches cannot dominate training.
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from config import CLS_ID, PAD_ID, SEP_ID
from pretraining.masking import mask_tokens


class CorpusWriter:
    def __init__(self, data_dir: str, split: str):
        os.makedirs(data_dir, exist_ok=True)
        self.bin_path = os.path.join(data_dir, f"{split}.bin")
        self.idx_path = os.path.join(data_dir, f"{split}.idx.npy")
        self.fh = open(self.bin_path, "wb")
        self.offsets, self.total = [0], 0

    def add(self, ids) -> None:
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(self.fh)
        self.total += len(arr)
        self.offsets.append(self.total)

    def close(self) -> int:
        self.fh.close()
        np.save(self.idx_path, np.asarray(self.offsets, dtype=np.int64))
        return len(self.offsets) - 1


class TokenizedCorpus:
    def __init__(self, data_dir: str, split: str):
        self.bin_path = os.path.join(data_dir, f"{split}.bin")
        self.offsets = np.load(os.path.join(data_dir, f"{split}.idx.npy"))
        self._tokens = None  # opened lazily in each DataLoader worker (a memmap must not be pickled)

    def __getstate__(self):
        return {**self.__dict__, "_tokens": None}

    @property
    def tokens(self):
        if self._tokens is None:
            if os.path.getsize(self.bin_path) == 0:
                self._tokens = np.zeros(0, dtype=np.uint16)
            else:
                self._tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._tokens

    def __len__(self):
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def doc(self, i: int) -> np.ndarray:
        return np.asarray(self.tokens[self.offsets[i] : self.offsets[i + 1]], dtype=np.int64)


def read_meta(data_dir: str) -> dict:
    path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(path):
        raise SystemExit(f"No {path}. Run: python scripts/prepare_data.py mlm --input <corpus_clean.csv> ...")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class MLMDataset(Dataset):
    def __init__(
        self, corpus: TokenizedCorpus, max_seq_len: int, chunks_per_long_doc: int = 1, seed: int = 0, limit=None
    ):
        self.corpus, self.body, self.seed, self.epoch = corpus, max_seq_len - 2, seed, 0
        lengths = corpus.lengths()[:limit]
        reps = np.minimum(np.maximum(np.ceil(lengths / self.body), 1), chunks_per_long_doc).astype(np.int64)
        self.doc_ids = np.repeat(np.arange(len(lengths)), reps)
        self.sample_lengths = np.minimum(lengths[self.doc_ids], self.body) + 2  # incl. [CLS] [SEP]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch  # new random windows in long documents each epoch, reproducible

    def __len__(self):
        return len(self.doc_ids)

    def __getitem__(self, i: int) -> np.ndarray:
        doc = self.corpus.doc(self.doc_ids[i])
        if len(doc) > self.body:
            rng = np.random.default_rng((self.seed, self.epoch, int(i)))
            start = int(rng.integers(0, len(doc) - self.body + 1))
            doc = doc[start : start + self.body]
        return np.concatenate(([CLS_ID], doc, [SEP_ID])).astype(np.int64)


class LengthGroupedBatchSampler(Sampler):
    """Shuffled batches of similar-length samples.

    Indices are shuffled, cut into pools of `group_size` batches, sorted by length inside
    each pool, cut into batches, and the batch order is shuffled again. Batches hold
    either `batch_size` samples, or as many as fit in `max_tokens` padded tokens
    (short speeches -> big batches, long ones -> small batches, same memory).
    The batch list is a pure function of (seed, epoch): resuming = skipping `start_batch`.
    """

    def __init__(
        self, lengths, max_tokens=None, batch_size=None, max_batch_size=1024, group_size=64, shuffle=True, seed=0
    ):
        if (max_tokens is None) == (batch_size is None):
            raise ValueError("give exactly one of max_tokens / batch_size")
        self.lengths = np.asarray(lengths)
        self.max_tokens, self.batch_size, self.max_batch_size = max_tokens, batch_size, max_batch_size
        self.group_size, self.shuffle, self.seed = group_size, shuffle, seed
        self.epoch, self.start_batch, self._cache = 0, 0, (None, None)

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch, self.start_batch = epoch, start_batch

    def batches_for_epoch(self, epoch: int):
        if self._cache[0] == epoch:
            return self._cache[1]
        rng = np.random.default_rng((self.seed, epoch))
        n = len(self.lengths)
        order = rng.permutation(n) if self.shuffle else np.arange(n)
        pool = self.group_size * (self.batch_size or self.max_batch_size)
        batches = []
        for p in range(0, n, pool):
            idx = order[p : p + pool]
            idx = idx[np.argsort(-self.lengths[idx], kind="stable")]
            if self.batch_size:
                batches.extend(idx[i : i + self.batch_size] for i in range(0, len(idx), self.batch_size))
                continue
            current, longest = [], 0
            for j in idx:
                new_longest = max(longest, int(self.lengths[j]))
                if current and (
                    new_longest * (len(current) + 1) > self.max_tokens or len(current) >= self.max_batch_size
                ):
                    batches.append(np.asarray(current))
                    current, new_longest = [], int(self.lengths[j])
                current.append(j)
                longest = new_longest
            if current:
                batches.append(np.asarray(current))
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        self._cache = (epoch, batches)
        return batches

    def __iter__(self):
        for batch in self.batches_for_epoch(self.epoch)[self.start_batch :]:
            yield batch.tolist()

    def __len__(self):
        return len(self.batches_for_epoch(self.epoch)) - self.start_batch


def pad_batch(sequences, pad_id: int = PAD_ID):
    longest = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), longest), dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.as_tensor(seq, dtype=torch.long)
        mask[row, : len(seq)] = 1  # from lengths, not from ids == PAD
    return ids, mask


class MLMCollator:
    """Pads a batch and applies fresh random masking each time it is called (dynamic masking)."""

    def __init__(self, vocab_size: int, mask_prob=0.15, mask_token_ratio=0.8, random_token_ratio=0.1, seed=None):
        self.vocab_size, self.mask_prob = vocab_size, mask_prob
        self.mask_token_ratio, self.random_token_ratio = mask_token_ratio, random_token_ratio
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def __call__(self, samples):
        ids, mask = pad_batch(samples)
        inputs, labels = mask_tokens(
            ids, mask, self.vocab_size, self.mask_prob, self.mask_token_ratio, self.random_token_ratio, self.generator
        )
        return {"input_ids": inputs, "attention_mask": mask, "labels": labels, "n_tokens": int(mask.sum())}
