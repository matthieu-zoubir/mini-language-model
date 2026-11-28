# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Shared helpers: config <-> CLI, device and precision, streaming CSV, hashing."""

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import random
import re
import types
import typing
import unicodedata

import numpy as np


# --------------------------------------------------------------------------- config / CLI
def _none_or(kind):
    def parse(value):
        return None if str(value).lower() in ("none", "null", "") else kind(value)

    return parse


def add_config_args(parser: argparse.ArgumentParser, cfg) -> None:
    """Expose every field of a config dataclass as `--field-name` (defaults from config.py)."""
    group = parser.add_argument_group(type(cfg).__name__)
    hints = typing.get_type_hints(type(cfg))
    for f in dataclasses.fields(cfg):
        default, kind, flag = getattr(cfg, f.name), hints[f.name], "--" + f.name.replace("_", "-")
        origin = typing.get_origin(kind)
        if origin in (typing.Union, types.UnionType):  # Optional[X]
            inner = next(a for a in typing.get_args(kind) if a is not type(None))
            group.add_argument(flag, dest=f.name, type=_none_or(inner), default=default)
        elif kind is bool:
            group.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=default)
        elif origin in (tuple, list):
            group.add_argument(flag, dest=f.name, nargs="*", default=list(default))
        else:
            group.add_argument(flag, dest=f.name, type=kind, default=default)


def config_from_args(cls, args):
    return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})


# --------------------------------------------------------------------------- device / precision
def get_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cuda_has_native_bf16(device) -> bool:
    import torch

    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # Ampere+


def hardware_report(device) -> dict:
    """What we actually run on. Never assume a given GPU."""
    import torch

    info = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=props.name,
            gpu_memory_gb=round(props.total_memory / 1e9, 2),
            compute_capability=f"{props.major}.{props.minor}",
            native_bf16=cuda_has_native_bf16(device),
        )
    return info


def autocast_config(device, mode: str):
    """Return (enabled, dtype, use_grad_scaler). Mixed precision on CUDA only: MPS/CPU stay fp32."""
    import torch

    if mode not in ("auto", "bf16", "fp16", "off"):
        raise ValueError(f"mixed_precision must be auto|bf16|fp16|off, got {mode!r}")
    if mode == "off" or device.type != "cuda":
        return False, torch.float32, False
    if mode == "auto":
        mode = "bf16" if cuda_has_native_bf16(device) else "fp16"
    if mode == "bf16":
        return True, torch.bfloat16, False
    return True, torch.float16, True


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- CSV streaming
def read_header(path: str) -> list:
    import pandas as pd

    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    return list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)


def check_columns(path: str, required) -> list:
    """Fail early, listing the real columns, instead of guessing column names."""
    header = read_header(path)
    missing = [c for c in required if c not in header]
    if missing:
        shown = ", ".join(header[:40]) + (" ..." if len(header) > 40 else "")
        raise SystemExit(f"Column(s) {missing} not in {path}.\nAvailable ({len(header)}): {shown}")
    return header


def iter_csv_chunks(path: str, usecols, chunk_rows: int, nrows=None, empty_as_nan: bool = False):
    """Yield DataFrame chunks with every column read as text, exactly as written.

    `keep_default_na=False` keeps strings such as "NA" or "None" as text. With
    `empty_as_nan=True`, empty fields become NaN so missing values can be counted.
    """
    import pandas as pd

    reader = pd.read_csv(
        path,
        usecols=list(usecols),
        dtype=str,
        keep_default_na=False,
        na_values=[""] if empty_as_nan else [],
        chunksize=chunk_rows,
        nrows=nrows,
        encoding="utf-8",
    )
    for chunk in reader:
        yield chunk if empty_as_nan else chunk.fillna("")


# --------------------------------------------------------------------------- hashing / splits
_SPACES = re.compile(r"\s+")


def normalize_for_hash(text: str) -> str:
    """Light normalisation used ONLY to detect duplicates; the training text is never changed."""
    return _SPACES.sub(" ", unicodedata.normalize("NFC", text)).strip().casefold()


def near_duplicate_key(text: str) -> str:
    """Letters only (no punctuation, digits, emojis, spacing): 'Bravo !' and 'bravo!!' share a key."""
    kept = [ch if unicodedata.category(ch)[0] in "LM" else " " for ch in normalize_for_hash(text)]
    return _SPACES.sub(" ", "".join(kept)).strip()


def stable_fraction(key: str, seed: int = 0) -> float:
    """Deterministic number in [0, 1) from a string: same key -> same side of every split."""
    digest = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / 16**12


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- small IO
def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
