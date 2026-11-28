# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""MLM validation: loss, perplexity and masked-token accuracy on the held-out split.

Masks and batch order use a fixed seed, so two evaluations of the same model give the
same number and successive evaluations during training are comparable.

    python -m pretraining.evaluate_mlm --checkpoint checkpoints/mlm/best.pt
"""

import argparse
import math

import torch

from common import autocast_config, get_device
from config import MLMConfig, ModelConfig, PathsConfig
from model.transformer import MaskedLanguageModel
from pretraining.checkpoint import load_checkpoint
from pretraining.dataset import LengthGroupedBatchSampler, MLMCollator, MLMDataset, TokenizedCorpus


@torch.no_grad()
def evaluate(model, dataset, vocab_size, mlm_cfg: MLMConfig, device, amp, max_tokens, max_batches=None, seed=1234):
    amp_enabled, amp_dtype = amp
    was_training = model.training
    model.eval()
    dataset.set_epoch(0)
    sampler = LengthGroupedBatchSampler(
        dataset.sample_lengths, max_tokens=max_tokens, max_batch_size=mlm_cfg.max_batch_size, seed=seed
    )
    collator = MLMCollator(
        vocab_size, mlm_cfg.mask_prob, mlm_cfg.mask_token_ratio, mlm_cfg.random_token_ratio, seed=seed
    )
    loss_sum, correct, n_masked = 0.0, 0, 0
    for i, idx in enumerate(sampler):
        if max_batches is not None and i >= max_batches:
            break
        batch = collator([dataset[j] for j in idx])
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device))
        k = out["n_masked"]
        loss_sum += out["loss"].item() * k
        correct += int((out["logits"].argmax(-1) == out["targets"]).sum())
        n_masked += k
    model.train(was_training)
    if n_masked == 0:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "val_acc": float("nan"), "val_masked_tokens": 0}
    loss = loss_sum / n_masked
    return {
        "val_loss": loss,
        "val_ppl": math.exp(min(loss, 50)),
        "val_acc": correct / n_masked,
        "val_masked_tokens": n_masked,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="last.pt / best.pt of a run")
    p.add_argument("--data-dir", default=PathsConfig.mlm_data_dir)
    p.add_argument("--split", default="val")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=16_384)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = get_device(args.device)
    payload = load_checkpoint(args.checkpoint)
    model_cfg = ModelConfig(**payload["model_config"])
    mlm_cfg = MLMConfig(**payload["mlm_config"])
    model = MaskedLanguageModel(model_cfg).to(device)
    model.load_state_dict(payload["model"])
    dataset = MLMDataset(TokenizedCorpus(args.data_dir, args.split), model_cfg.max_seq_len, 1, seed=mlm_cfg.seed + 1)
    amp_enabled, amp_dtype, _ = autocast_config(device, mlm_cfg.mixed_precision)
    metrics = evaluate(
        model,
        dataset,
        model_cfg.vocab_size,
        mlm_cfg,
        device,
        (amp_enabled, amp_dtype),
        args.max_tokens,
        args.max_batches,
    )
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()
