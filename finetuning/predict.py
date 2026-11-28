# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Inference: raw CSV -> submission file (id + valence + arousal, clipped to [0, 1]).

    python -m finetuning.predict --checkpoint checkpoints/reg-fusion/regressor_best.pt \
        --input data/raw/x_test_final.csv --output submission.csv --nrows 10000

This is the script for the live check (pre-processing + inference on 10 000 rows):
it streams the CSV, so the same command works on the full test file.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from common import autocast_config, check_columns, file_sha256, get_device, iter_csv_chunks
from config import SUBMISSION_COLUMNS, SUBMISSION_ID_COLUMN, FinetuneConfig, ModelConfig
from finetuning.dataset import FeatureScaler, RegressionDataset, TokenizedDocuments, collate_regression
from finetuning.evaluate import predict_dataset
from model.regression_head import DocumentRegressor
from model.transformer import TransformerEncoder
from pretraining.checkpoint import load_checkpoint
from tokenizer.load_tokenizer import load_tokenizer


def load_regressor(checkpoint: str, tokenizer_path=None, device="auto") -> dict:
    payload = load_checkpoint(checkpoint)
    meta = payload["meta"]
    cfg = FinetuneConfig(**payload["finetune_config"])
    encoder = TransformerEncoder(ModelConfig(**meta["model_config"])) if meta["model_config"] else None
    model = DocumentRegressor(encoder, len(meta["feature_columns"]), len(meta["target_columns"]), cfg)
    model.load_state_dict(payload["model"])
    device = get_device(device)
    model.to(device).eval()
    tokenizer = None
    if encoder is not None:
        tokenizer_path = tokenizer_path or meta["tokenizer_path"]
        if file_sha256(tokenizer_path) != meta["tokenizer_sha256"]:
            raise SystemExit(f"{tokenizer_path} is not the tokenizer this model was trained with")
        tokenizer = load_tokenizer(tokenizer_path)
    scaler = FeatureScaler.from_state(payload["feature_scaler"]) if meta["feature_columns"] else None
    amp_enabled, amp_dtype, _ = autocast_config(device, cfg.mixed_precision)
    return {
        "model": model,
        "meta": meta,
        "cfg": cfg,
        "tokenizer": tokenizer,
        "scaler": scaler,
        "device": device,
        "amp": (amp_enabled, amp_dtype),
    }


def frame_to_dataset(bundle, df, with_targets: bool = False) -> RegressionDataset:
    meta, cfg = bundle["meta"], bundle["cfg"]
    docs = None
    if bundle["tokenizer"] is not None:
        max_len = meta["model_config"]["max_seq_len"]
        docs = TokenizedDocuments(df[meta["text_column"]].tolist(), bundle["tokenizer"], max_len, cfg.max_chunks)
    features = None
    if meta["feature_columns"]:
        raw = df[meta["feature_columns"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        features = bundle["scaler"].transform(raw)
    targets = df[meta["target_columns"]].to_numpy(dtype=np.float32) if with_targets else None
    return RegressionDataset(docs, features, targets)


def predict_frame(bundle, df, batch_size: int = 256, clip: bool = True) -> np.ndarray:
    dataset = frame_to_dataset(bundle, df)
    pred = predict_dataset(bundle["model"], dataset, collate_regression, bundle["device"], bundle["amp"], batch_size)
    return np.clip(pred, 0.0, 1.0) if clip else pred


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--nrows", type=int, default=None, help="first N rows only (live check: 10000)")
    p.add_argument("--id-column", default=SUBMISSION_ID_COLUMN)
    p.add_argument("--output-columns", nargs="+", default=list(SUBMISSION_COLUMNS))
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=50_000)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--no-clip", action="store_true", help="keep raw outputs (analysis only; the competition wants [0, 1])"
    )
    args = p.parse_args(argv)

    t0 = time.time()
    bundle = load_regressor(args.checkpoint, args.tokenizer, args.device)
    meta = bundle["meta"]
    if len(args.output_columns) != len(meta["target_columns"]):
        raise SystemExit(f"--output-columns needs {len(meta['target_columns'])} names ({meta['target_columns']})")
    usecols = [args.id_column, meta["text_column"]] + meta["feature_columns"]
    check_columns(args.input, usecols)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n = 0
    for k, chunk in enumerate(iter_csv_chunks(args.input, usecols, args.chunk_rows, nrows=args.nrows)):
        pred = predict_frame(bundle, chunk, args.batch_size, clip=not args.no_clip)
        out = pd.DataFrame(pred, columns=args.output_columns)
        out.insert(0, args.id_column, chunk[args.id_column].to_numpy())
        out.to_csv(args.output, mode="w" if k == 0 else "a", header=k == 0, index=False)
        n += len(out)
        print(f"{n:,} rows predicted ({time.time() - t0:.1f} s)")
    print(f"Wrote {args.output}: {n:,} rows, {time.time() - t0:.1f} s on {bundle['device']}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
