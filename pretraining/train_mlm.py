# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Masked-language-model pre-training of the from-scratch encoder (CUDA, MPS or CPU).

    python -m pretraining.train_mlm --smoke-test            # tiny run: checks the whole pipeline
    python -m pretraining.train_mlm --epochs 1 --max-minutes 170 --resume auto

Resumable: `checkpoints/<run>/last.pt` holds model, optimizer, scheduler, grad scaler,
epoch / batch position, token counters and RNG states. Re-running the same command
continues exactly where it stopped (same batch order).
Logs: `logs/<run>/train_log.jsonl` (one JSON line per log / eval event).
"""

import argparse
import math
import os
import time
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader

from common import (
    add_config_args,
    append_jsonl,
    autocast_config,
    config_from_args,
    file_sha256,
    get_device,
    hardware_report,
    set_seed,
    write_json,
)
from config import NUM_SPECIAL, MLMConfig, ModelConfig, PathsConfig
from model.transformer import MaskedLanguageModel, count_parameters
from pretraining.checkpoint import (
    export_encoder,
    load_checkpoint,
    resolve_resume,
    restore_training_state,
    save_checkpoint,
)
from pretraining.dataset import LengthGroupedBatchSampler, MLMCollator, MLMDataset, TokenizedCorpus, read_meta
from pretraining.evaluate_mlm import evaluate


def build_optimizer(model, cfg: MLMConfig):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)  # no weight decay on biases / LayerNorm
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
    )


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float, schedule: str):
    warmup = max(1, int(total_steps * warmup_ratio))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        if schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def probe_max_tokens(model, model_cfg: ModelConfig, device, amp, max_batch_size: int) -> int:
    """Largest padded-token budget whose forward + backward fits in GPU memory, at full length
    (the worst case for attention). Probes with random ids; nothing is trained."""
    if device.type == "mps":
        return 8_192
    if device.type != "cuda":
        return 4_096
    amp_enabled, amp_dtype = amp
    seq = model_cfg.max_seq_len
    for budget in (262_144, 131_072, 65_536, 32_768, 16_384, 8_192, 4_096, 2_048):
        rows = min(max_batch_size, max(1, budget // seq))
        try:
            ids = torch.randint(NUM_SPECIAL, model_cfg.vocab_size, (rows, seq), device=device)
            mask = torch.ones_like(ids)
            labels = torch.where(torch.rand(ids.shape, device=device) < 0.15, ids, torch.full_like(ids, -100))
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = model(ids, mask, labels)["loss"]
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            return int(rows * seq * 0.9)  # 10 % head-room for fragmentation
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    raise RuntimeError("Even 2 048 tokens per batch do not fit in GPU memory")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=PathsConfig.mlm_data_dir)
    p.add_argument("--tokenizer", default=PathsConfig.tokenizer_file)
    p.add_argument("--checkpoint-dir", default=PathsConfig.checkpoint_dir)
    p.add_argument("--log-dir", default=PathsConfig.log_dir)
    p.add_argument("--run-name", default="mlm")
    p.add_argument("--resume", default="auto", help="auto (last.pt of the run if present) | none | <path>")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--smoke-test", action="store_true", help="512 documents, 20 steps, separate run dir")
    add_config_args(p, ModelConfig())
    add_config_args(p, MLMConfig())
    args = p.parse_args(argv)
    model_cfg, cfg = config_from_args(ModelConfig, args), config_from_args(MLMConfig, args)
    run_name = args.run_name
    if args.smoke_test:
        cfg.subset, cfg.max_steps = cfg.subset or 512, cfg.max_steps or 20
        cfg.eval_every, cfg.eval_batches, cfg.log_every, cfg.save_every = 10, 5, 5, 10
        run_name += "-smoke"

    # ---- data and tokenizer must match
    meta = read_meta(args.data_dir)
    tok_sha = file_sha256(args.tokenizer)
    if meta["tokenizer_sha256"] != tok_sha:
        raise SystemExit(
            f"{args.data_dir} was tokenised with another tokenizer than {args.tokenizer}: re-run prepare_data"
        )
    if model_cfg.vocab_size != meta["vocab_size"]:
        print(f"vocab_size set to the tokenizer's real size: {meta['vocab_size']} (config said {model_cfg.vocab_size})")
        model_cfg.vocab_size = meta["vocab_size"]

    device = get_device(args.device)
    hardware = hardware_report(device)
    print("Hardware:", hardware)
    amp_enabled, amp_dtype, use_scaler = autocast_config(device, cfg.mixed_precision)
    print(f"Mixed precision: {amp_dtype if amp_enabled else 'off (fp32)'}")
    run_dir = os.path.join(args.checkpoint_dir, run_name)
    log_path = os.path.join(args.log_dir, run_name, "train_log.jsonl")

    set_seed(cfg.seed)
    model = MaskedLanguageModel(model_cfg).to(device)
    print(f"Parameters: {count_parameters(model):,} (encoder {count_parameters(model.encoder):,})")

    resume_path = resolve_resume(args.resume, run_dir)
    payload = load_checkpoint(resume_path) if resume_path else None
    if payload is not None:
        if payload["model_config"] != asdict(model_cfg):
            raise SystemExit("Model config differs from the checkpoint's: use another --run-name or --resume none")
        max_tokens, grad_accum = payload["state"]["max_tokens_per_batch"], payload["state"]["grad_accum"]
    else:
        max_tokens = cfg.max_tokens_per_batch or probe_max_tokens(
            model, model_cfg, device, (amp_enabled, amp_dtype), cfg.max_batch_size
        )
        grad_accum = max(1, math.ceil(cfg.target_tokens_per_step / max_tokens))
    print(f"Micro-batch budget: {max_tokens:,} padded tokens; gradient accumulation: {grad_accum}")

    train_ds = MLMDataset(
        TokenizedCorpus(args.data_dir, "train"), model_cfg.max_seq_len, cfg.chunks_per_long_doc, cfg.seed, cfg.subset
    )
    val_ds = MLMDataset(
        TokenizedCorpus(args.data_dir, "val"),
        model_cfg.max_seq_len,
        1,
        cfg.seed + 1,
        cfg.subset if args.smoke_test else None,
    )
    sampler = LengthGroupedBatchSampler(
        train_ds.sample_lengths,
        max_tokens=max_tokens,
        max_batch_size=cfg.max_batch_size,
        group_size=cfg.length_group_size,
        seed=cfg.seed,
    )
    batches_per_epoch = [len(sampler.batches_for_epoch(e)) for e in range(cfg.epochs)]
    total_steps = sum(math.ceil(n / grad_accum) for n in batches_per_epoch)
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    print(
        f"{len(train_ds):,} training samples, {batches_per_epoch[0]:,} micro-batches per epoch, {total_steps:,} optimizer steps"
    )

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, total_steps, cfg.warmup_ratio, cfg.lr_schedule)
    scaler = make_grad_scaler(use_scaler)
    state = {
        "epoch": 0,
        "batch_in_epoch": 0,
        "global_step": 0,
        "tokens_seen": 0,
        "best_val_loss": float("inf"),
        "elapsed_sec": 0.0,
        "max_tokens_per_batch": max_tokens,
        "grad_accum": grad_accum,
        "total_steps": total_steps,
    }
    if payload is not None:
        state = restore_training_state(payload, model, optimizer, scheduler, scaler)
        if state["total_steps"] != total_steps:
            print(f"Note: schedule length {state['total_steps']} -> {total_steps} steps (epochs / max-steps changed)")
            state["total_steps"] = total_steps
        print(
            f"Resumed {resume_path}: epoch {state['epoch']}, batch {state['batch_in_epoch']}, step {state['global_step']}"
        )
        del payload

    extra = {
        "model_config": asdict(model_cfg),
        "mlm_config": asdict(cfg),
        "tokenizer_sha256": tok_sha,
        "data_meta": meta,
    }
    write_json(os.path.join(run_dir, "config.json"), {**extra, "hardware": hardware})

    def checkpoint(name):
        save_checkpoint(os.path.join(run_dir, name), model, optimizer, scheduler, scaler, state, extra)

    last_eval = {}

    def run_eval():
        if last_eval.get("step") == state["global_step"]:
            return last_eval["metrics"]  # this step was just evaluated
        metrics = evaluate(
            model, val_ds, model_cfg.vocab_size, cfg, device, (amp_enabled, amp_dtype), max_tokens, cfg.eval_batches
        )
        record = {"event": "eval", "step": state["global_step"], "epoch": state["epoch"], **metrics}
        append_jsonl(log_path, record)
        print(
            f"  eval step {state['global_step']}: loss {metrics['val_loss']:.4f}  ppl {metrics['val_ppl']:.1f}  acc {metrics['val_acc']:.3f}"
        )
        if metrics["val_loss"] < state["best_val_loss"]:
            state["best_val_loss"] = metrics["val_loss"]
            checkpoint("best.pt")
        last_eval.update(step=state["global_step"], metrics=metrics)
        return metrics

    collator = MLMCollator(model_cfg.vocab_size, cfg.mask_prob, cfg.mask_token_ratio, cfg.random_token_ratio)
    session_start = time.time()
    elapsed_before = state["elapsed_sec"]
    window = {"loss": 0.0, "n": 0, "tokens": 0, "t0": time.time()}
    stop_reason = None
    model.train()

    for epoch in range(state["epoch"], cfg.epochs):
        train_ds.set_epoch(epoch)
        sampler.set_epoch(epoch, start_batch=state["batch_in_epoch"])
        n_batches = len(sampler.batches_for_epoch(epoch))
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            collate_fn=collator,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        micro = 0
        optimizer.zero_grad(set_to_none=True)
        for batch in loader:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(
                    batch["input_ids"].to(device, non_blocking=True),
                    batch["attention_mask"].to(device, non_blocking=True),
                    batch["labels"].to(device, non_blocking=True),
                )
            scaler.scale(out["loss"] / grad_accum).backward()
            micro += 1
            state["batch_in_epoch"] += 1
            state["tokens_seen"] += batch["n_tokens"]
            window["loss"] += out["loss"].item()
            window["n"] += 1
            window["tokens"] += batch["n_tokens"]
            if micro < grad_accum and state["batch_in_epoch"] < n_batches:
                continue

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            state["global_step"] += 1
            state["elapsed_sec"] = elapsed_before + time.time() - session_start
            step = state["global_step"]

            if step % cfg.log_every == 0:
                dt = time.time() - window["t0"]
                record = {
                    "event": "train",
                    "step": step,
                    "epoch": epoch,
                    "batch": f"{state['batch_in_epoch']}/{n_batches}",
                    "loss": window["loss"] / window["n"],
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": float(grad_norm),
                    "tokens_seen": state["tokens_seen"],
                    "tokens_per_sec": window["tokens"] / max(dt, 1e-9),
                    "elapsed_min": state["elapsed_sec"] / 60,
                }
                if device.type == "cuda":
                    record["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    torch.cuda.reset_peak_memory_stats()
                append_jsonl(log_path, record)
                print(
                    f"step {step}/{state['total_steps']}  loss {record['loss']:.4f}  lr {record['lr']:.2e}  "
                    f"{record['tokens_per_sec']:,.0f} tok/s  {record['elapsed_min']:.1f} min"
                )
                window = {"loss": 0.0, "n": 0, "tokens": 0, "t0": time.time()}
            if step % cfg.eval_every == 0:
                run_eval()
            if step % cfg.save_every == 0:
                checkpoint("last.pt")
            if cfg.max_steps is not None and step >= cfg.max_steps:
                stop_reason = f"max_steps={cfg.max_steps}"
            elif cfg.max_minutes is not None and (time.time() - session_start) / 60 >= cfg.max_minutes:
                stop_reason = f"max_minutes={cfg.max_minutes}"
            if stop_reason:
                break
        if stop_reason:
            break
        state["epoch"], state["batch_in_epoch"] = epoch + 1, 0
        run_eval()
        checkpoint("last.pt")

    state["elapsed_sec"] = elapsed_before + time.time() - session_start
    metrics = run_eval()
    checkpoint("last.pt")
    export_encoder(load_checkpoint(os.path.join(run_dir, "last.pt")), os.path.join(run_dir, "encoder.pt"))
    summary = {"stop_reason": stop_reason or "epochs done", **state, **metrics}
    write_json(os.path.join(run_dir, "summary.json"), summary)
    print(f"Done ({summary['stop_reason']}). Encoder exported to {os.path.join(run_dir, 'encoder.pt')}")
    return summary


if __name__ == "__main__":
    main()
