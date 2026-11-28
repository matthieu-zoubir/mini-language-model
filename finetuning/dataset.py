# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Labelled documents for valence / arousal: tokenised once, chunked, plus optional features.

Each document is tokenised whole and cut into <= `max_chunks` chunks of `max_seq_len`
tokens; the model averages the chunk vectors (finetuning never truncates to the first
256 tokens). Tokens are stored flat in numpy (uint16) to keep 1 M documents in RAM.
Feature standardisation is fitted on the TRAINING split only.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from common import check_columns
from pretraining.dataset import pad_batch
from tokenizer.load_tokenizer import chunk_token_ids


def resolve_feature_columns(header, explicit=(), prefixes=()) -> list:
    cols = [c for c in explicit]
    missing = [c for c in cols if c not in header]
    if missing:
        raise SystemExit(f"Feature columns not found: {missing}")
    for prefix in prefixes:
        found = [c for c in header if c.startswith(prefix) and c not in cols]
        if not found:
            raise SystemExit(f"No column starts with {prefix!r}")
        cols.extend(found)
    return cols


def read_labelled(path, text_column, target_columns, feature_columns=(), id_column=None, require_targets=True):
    """Read the columns we need. Text stays exactly as written; targets/features become floats."""
    needed = [text_column] + list(target_columns if require_targets else []) + list(feature_columns)
    needed += [id_column] if id_column else []
    check_columns(path, needed)
    df = pd.read_csv(path, usecols=needed, dtype=str, keep_default_na=False, encoding="utf-8")
    for col in list(target_columns if require_targets else []) + list(feature_columns):
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    if require_targets:
        bad = df[list(target_columns)].isna().any(axis=1)
        if bad.any():
            print(f"{path}: {int(bad.sum())} rows without a valid target dropped")
            df = df[~bad].reset_index(drop=True)
    return df


def describe_targets(df, target_columns) -> pd.DataFrame:
    return df[list(target_columns)].describe(percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]).T


class FeatureScaler:
    def fit(self, x: np.ndarray):
        self.mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        self.std = np.where(std > 1e-8, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.std
        return np.nan_to_num(z, nan=0.0).astype(np.float32)  # missing value -> training mean

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, state):
        obj = cls()
        obj.mean, obj.std = np.asarray(state["mean"]), np.asarray(state["std"])
        return obj


class TokenizedDocuments:
    def __init__(self, texts, tokenizer, max_seq_len: int, max_chunks: int, batch: int = 10_000):
        tokens, chunk_offsets, doc_offsets = [], [0], [0]
        for start in range(0, len(texts), batch):
            for ids in tokenizer.encode_batch(texts[start : start + batch]):
                chunks = chunk_token_ids(ids, max_seq_len, max_chunks)
                for c in chunks:
                    tokens.append(np.asarray(c, dtype=np.uint16))
                    chunk_offsets.append(chunk_offsets[-1] + len(c))
                doc_offsets.append(doc_offsets[-1] + len(chunks))
        self.tokens = np.concatenate(tokens) if tokens else np.zeros(0, dtype=np.uint16)
        self.chunk_offsets = np.asarray(chunk_offsets, dtype=np.int64)
        self.doc_offsets = np.asarray(doc_offsets, dtype=np.int64)
        chunk_lengths = np.diff(self.chunk_offsets)
        # padded cost of a document = its number of chunks x its longest chunk
        self.doc_cost = np.array(
            [
                (b - a) * chunk_lengths[a:b].max() if b > a else 0
                for a, b in zip(self.doc_offsets[:-1], self.doc_offsets[1:])
            ]
        )

    def __len__(self):
        return len(self.doc_offsets) - 1

    def chunks(self, i: int):
        a, b = self.doc_offsets[i], self.doc_offsets[i + 1]
        return [self.tokens[self.chunk_offsets[c] : self.chunk_offsets[c + 1]].astype(np.int64) for c in range(a, b)]


class RegressionDataset(Dataset):
    def __init__(self, docs=None, features=None, targets=None):
        self.docs, self.features, self.targets = docs, features, targets
        self.n = len(docs) if docs is not None else len(features)

    def lengths(self):
        return self.docs.doc_cost if self.docs is not None else np.ones(self.n, dtype=np.int64)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {
            "index": i,
            "chunks": self.docs.chunks(i) if self.docs is not None else None,
            "features": self.features[i] if self.features is not None else None,
            "targets": self.targets[i] if self.targets is not None else None,
        }


def collate_regression(samples):
    batch = {"index": torch.tensor([s["index"] for s in samples]), "num_docs": len(samples)}
    if samples[0]["chunks"] is not None:
        flat, doc_index = [], []
        for d, s in enumerate(samples):
            flat.extend(s["chunks"])
            doc_index.extend([d] * len(s["chunks"]))
        batch["input_ids"], batch["attention_mask"] = pad_batch(flat)
        batch["doc_index"] = torch.tensor(doc_index)
    if samples[0]["features"] is not None:
        batch["features"] = torch.from_numpy(np.stack([s["features"] for s in samples]))
    if samples[0]["targets"] is not None:
        batch["targets"] = torch.from_numpy(np.stack([s["targets"] for s in samples]).astype(np.float32))
    return batch
