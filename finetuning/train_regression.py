# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Supervised valence / arousal regression on top of the pre-trained encoder.

Three comparable experiments, SAME validation split (scripts/prepare_data.py labelled):
  A  --mode features     engineered + GloVe features only (no text model)
  B  --mode transformer  our encoder only
  C  --mode fusion       encoder + features

    python -m finetuning.train_regression --mode transformer --encoder checkpoints/mlm/encoder.pt \
        --text-column clean_text --target-columns <valence_col> <arousal_col>

Validation CCC is computed on the WHOLE validation set after each epoch; the best epoch
is kept in checkpoints/<run>/regressor_best.pt and summarised in logs/experiments.tsv.
"""

import argparse
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import (
    add_config_args,
    append_jsonl,
    autocast_config,
    check_columns,
    config_from_args,
    file_sha256,
    get_device,
    set_seed,
    write_json,
)
from config import FinetuneConfig, PathsConfig
from finetuning.dataset import (
    FeatureScaler,
    RegressionDataset,
    TokenizedDocuments,
    collate_regression,
    describe_targets,
    read_labelled,
    resolve_feature_columns,
)
from finetuning.evaluate import move, predict_dataset, regression_metrics
from finetuning.losses import RegressionLoss
from model.regression_head import DocumentRegressor
from pretraining.checkpoint import atomic_save, load_encoder
from pretraining.dataset import LengthGroupedBatchSampler
from pretraining.train_mlm import build_scheduler, make_grad_scaler
from tokenizer.load_tokenizer import load_tokenizer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-csv", default=os.path.join(PathsConfig.labelled_dir, "train.csv"))
    p.add_argument("--val-csv", default=os.path.join(PathsConfig.labelled_dir, "val.csv"))
    p.add_argument("--text-column", required=True)
    p.add_argument("--target-columns", nargs="+", required=True, help="valence column, then arousal column")
    p.add_argument("--target-names", nargs="+", default=None, help="short names for logs (default: column names)")
    p.add_argument("--feature-columns", nargs="*", default=[])
    p.add_argument("--feature-prefixes", nargs="*", default=[], help="e.g. glove_ : every column starting with it")
    p.add_argument("--encoder", default=None, help="checkpoints/<mlm run>/encoder.pt (modes transformer, fusion)")
    p.add_argument("--tokenizer", default=PathsConfig.tokenizer_file)
    p.add_argument("--run-name", default=None)
    p.add_argument("--checkpoint-dir", default=PathsConfig.checkpoint_dir)
    p.add_argument("--log-dir", default=PathsConfig.log_dir)
    p.add_argument("--device", default="auto")
    add_config_args(p, FinetuneConfig())
    args = p.parse_args(argv)
    cfg = config_from_args(FinetuneConfig, args)
    targets = list(args.target_columns)
    names = args.target_names or targets
    run_name = args.run_name or f"reg-{cfg.mode}-{cfg.loss}" + ("-frozen" if cfg.freeze_encoder else "")
    run_dir, log_path = (
        os.path.join(args.checkpoint_dir, run_name),
        os.path.join(args.log_dir, run_name, "finetune_log.jsonl"),
    )

    header = check_columns(args.train_csv, [args.text_column] + targets)
    features = []
    if cfg.mode != "transformer":
        features = resolve_feature_columns(header, args.feature_columns, args.feature_prefixes)
    leaked = sorted(set(features) & set(targets))
    if leaked:
        raise SystemExit(f"Target column(s) {leaked} also used as features: that is label leakage")

    set_seed(cfg.seed)
    device = get_device(args.device)
    amp_enabled, amp_dtype, use_scaler = autocast_config(device, cfg.mixed_precision)
    print(f"Run {run_name} on {device}; {len(features)} feature columns")

    train_df = read_labelled(args.train_csv, args.text_column, targets, features)
    val_df = read_labelled(args.val_csv, args.text_column, targets, features)
    print(f"train {len(train_df):,} rows, val {len(val_df):,} rows")
    for split, df in (("train", train_df), ("val", val_df)):
        print(f"Targets ({split}):\n{describe_targets(df, targets).round(4)}")
    lo, hi = train_df[targets].min().min(), train_df[targets].max().max()
    if cfg.output_activation == "sigmoid" and (lo < 0 or hi > 1):
        raise SystemExit(f"Targets span [{lo:.3f}, {hi:.3f}]: sigmoid output cannot reach them")

    scaler_state, train_feat, val_feat = None, None, None
    if features:
        fs = FeatureScaler().fit(train_df[features].to_numpy(dtype=np.float64))  # training split only
        train_feat = fs.transform(train_df[features].to_numpy(dtype=np.float64))
        val_feat = fs.transform(val_df[features].to_numpy(dtype=np.float64))
        scaler_state = fs.state_dict()

    encoder, model_config, tok_sha = None, None, None
    train_docs = val_docs = None
    if cfg.mode != "features":
        if not args.encoder:
            raise SystemExit(f"--mode {cfg.mode} needs --encoder checkpoints/<mlm run>/encoder.pt")
        encoder, model_config, enc_tok_sha = load_encoder(args.encoder)
        tok_sha = file_sha256(args.tokenizer)
        if enc_tok_sha != tok_sha:
            raise SystemExit(f"{args.encoder} was pre-trained with another tokenizer than {args.tokenizer}")
        tokenizer = load_tokenizer(args.tokenizer)
        t0 = time.time()
        train_docs = TokenizedDocuments(
            train_df[args.text_column].tolist(), tokenizer, model_config["max_seq_len"], cfg.max_chunks
        )
        val_docs = TokenizedDocuments(
            val_df[args.text_column].tolist(), tokenizer, model_config["max_seq_len"], cfg.max_chunks
        )
        print(f"Tokenised in {time.time() - t0:.1f} s; chunks per doc (train) up to {cfg.max_chunks}")

    y_train = train_df[targets].to_numpy(dtype=np.float32)
    y_val = val_df[targets].to_numpy(dtype=np.float64)
    train_ds = RegressionDataset(train_docs, train_feat, y_train)
    val_ds = RegressionDataset(val_docs, val_feat, None)

    model = DocumentRegressor(encoder, len(features), len(targets), cfg).to(device)
    groups = [{"params": list(model.head.parameters()), "lr": cfg.head_lr}]
    if model.encoder is not None and not cfg.freeze_encoder:
        groups.append({"params": list(model.encoder.parameters()), "lr": cfg.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    sampler = LengthGroupedBatchSampler(train_ds.lengths(), batch_size=cfg.batch_size, seed=cfg.seed)
    total_steps = cfg.epochs * len(sampler.batches_for_epoch(0))
    scheduler = build_scheduler(optimizer, total_steps, cfg.warmup_ratio, "linear")
    grad_scaler = make_grad_scaler(use_scaler)
    loss_fn = RegressionLoss(cfg.loss, cfg.ccc_weight)

    meta = {
        "text_column": args.text_column,
        "target_columns": targets,
        "target_names": names,
        "feature_columns": features,
        "model_config": model_config,
        "tokenizer_path": os.path.abspath(args.tokenizer) if encoder is not None else None,
        "tokenizer_sha256": tok_sha,
        "encoder_path": os.path.abspath(args.encoder) if args.encoder else None,
        "train_csv": os.path.abspath(args.train_csv),
        "val_csv": os.path.abspath(args.val_csv),
    }
    best, best_epoch, best_metrics, waited = -float("inf"), None, {}, 0
    for epoch in range(cfg.epochs):
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_regression)
        model.train()
        t0, losses = time.time(), []
        for batch in loader:
            batch = move(batch, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                pred = model(
                    batch.get("input_ids"),
                    batch.get("attention_mask"),
                    batch.get("doc_index"),
                    batch.get("features"),
                    batch["num_docs"],
                )
            loss = loss_fn(pred, batch["targets"])
            optimizer.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            scheduler.step()
            losses.append(loss.item())

        val_pred = predict_dataset(
            model, val_ds, collate_regression, device, (amp_enabled, amp_dtype), cfg.eval_batch_size
        )
        metrics = regression_metrics(val_pred, y_val, names)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": time.time() - t0, **metrics}
        append_jsonl(log_path, record)
        cccs = "  ".join(f"{n} {metrics[f'ccc_{n}']:.4f}" for n in names)
        print(f"epoch {epoch}: train loss {record['train_loss']:.4f}  val CCC {cccs}  mean {metrics['ccc_mean']:.4f}")

        if metrics["ccc_mean"] > best:
            best, best_epoch, best_metrics, waited = metrics["ccc_mean"], epoch, metrics, 0
            atomic_save(
                {
                    "model": model.state_dict(),
                    "finetune_config": asdict(cfg),
                    "feature_scaler": scaler_state,
                    "meta": meta,
                    "val_metrics": metrics,
                    "epoch": epoch,
                },
                os.path.join(run_dir, "regressor_best.pt"),
            )
            out = pd.DataFrame(val_pred, columns=[f"pred_{n}" for n in names])
            for j, n in enumerate(names):
                out[f"true_{n}"] = y_val[:, j]
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            out.to_csv(os.path.join(os.path.dirname(log_path), "val_predictions.csv"), index=False)
        else:
            waited += 1
            if waited >= cfg.patience:
                print(f"No gain for {cfg.patience} epochs: stop")
                break

    summary = {
        "run": run_name,
        "mode": cfg.mode,
        "loss": cfg.loss,
        "frozen": cfg.freeze_encoder,
        "best_epoch": best_epoch,
    }
    summary.update({f"ccc_{n}": round(best_metrics[f"ccc_{n}"], 4) for n in names})
    summary["ccc_mean"] = round(best, 4)
    write_json(os.path.join(run_dir, "summary.json"), summary)
    table = os.path.join(args.log_dir, "experiments.tsv")
    pd.DataFrame([summary]).to_csv(table, sep="\t", mode="a", header=not os.path.exists(table), index=False)
    print(f"Best epoch {best_epoch}: mean val CCC {best:.4f} -> {table}")
    return summary


if __name__ == "__main__":
    main()
