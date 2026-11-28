# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Full training checkpoints (model, optimizer, scheduler, scaler, counters, RNG) and encoder export.

Writes go to `<file>.tmp` then `os.replace`, so a Colab disconnection in the middle of
a save never leaves a corrupt `last.pt`.
"""

import os
import random

import numpy as np
import torch

from config import ModelConfig
from model.transformer import TransformerEncoder


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:  # resumed on a machine with a different GPU count
            pass


def atomic_save(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, model, optimizer, scheduler, scaler, state: dict, extra: dict = None) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "state": dict(state),
        "rng": rng_state(),
    }
    payload.update(extra or {})
    atomic_save(payload, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    try:  # exported encoders / regressors hold tensors and plain values only
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        # Full training checkpoints hold RNG states (numpy objects). Only load files we wrote.
        return torch.load(path, map_location=map_location, weights_only=False)  # noqa: S614


def restore_training_state(payload, model, optimizer, scheduler, scaler) -> dict:
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    set_rng_state(payload["rng"])
    return dict(payload["state"])


def resolve_resume(resume: str, run_dir: str):
    """'auto' -> <run_dir>/last.pt if it exists; 'none' -> fresh start; anything else = a path."""
    if resume in (None, "", "none"):
        return None
    if resume == "auto":
        path = os.path.join(run_dir, "last.pt")
        return path if os.path.exists(path) else None
    if not os.path.exists(resume):
        raise SystemExit(f"--resume {resume}: file not found")
    return resume


def export_encoder(payload: dict, out_path: str) -> None:
    """Keep only what fine-tuning needs: encoder weights + model config + tokenizer hash."""
    encoder_state = {k[len("encoder.") :]: v for k, v in payload["model"].items() if k.startswith("encoder.")}
    atomic_save(
        {
            "encoder": encoder_state,
            "model_config": payload["model_config"],
            "tokenizer_sha256": payload["tokenizer_sha256"],
            "pretraining_state": payload["state"],
        },
        out_path,
    )


def load_encoder(path: str, map_location="cpu"):
    """Accepts an exported encoder.pt or a full MLM checkpoint. Returns (encoder, model_config dict, tokenizer sha)."""
    payload = load_checkpoint(path, map_location)
    cfg = ModelConfig(**payload["model_config"])
    encoder = TransformerEncoder(cfg)
    if "encoder" in payload:
        state = payload["encoder"]
    else:
        state = {k[len("encoder.") :]: v for k, v in payload["model"].items() if k.startswith("encoder.")}
    encoder.load_state_dict(state)
    return encoder, payload["model_config"], payload.get("tokenizer_sha256")
