# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Predict a whole split and score it: CCC (competition metric), Pearson, RMSE, moments.

    python -m finetuning.evaluate --checkpoint checkpoints/reg-transformer/regressor_best.pt \
        --csv data/processed/labelled/val.csv
"""

import argparse

import numpy as np
import torch

from finetuning.losses import ccc_numpy
from pretraining.dataset import LengthGroupedBatchSampler


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def predict_dataset(model, dataset, collate, device, amp, batch_size: int) -> np.ndarray:
    """Predictions in the dataset's original row order (batches are length-sorted for speed)."""
    amp_enabled, amp_dtype = amp
    was_training = model.training
    model.eval()
    sampler = LengthGroupedBatchSampler(dataset.lengths(), batch_size=batch_size, shuffle=False)
    out = None
    for idx in sampler:
        batch = move(collate([dataset[i] for i in idx]), device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            pred = model(
                batch.get("input_ids"),
                batch.get("attention_mask"),
                batch.get("doc_index"),
                batch.get("features"),
                batch["num_docs"],
            )
        pred = pred.float().cpu().numpy()
        if out is None:
            out = np.zeros((len(dataset), pred.shape[1]), dtype=np.float32)
        out[batch["index"].cpu().numpy()] = pred
    model.train(was_training)
    return out


def regression_metrics(pred, target, names) -> dict:
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    cccs = ccc_numpy(pred, target)
    metrics = {}
    for j, name in enumerate(names):
        metrics[f"ccc_{name}"] = float(cccs[j])
        metrics[f"pearson_{name}"] = float(np.corrcoef(pred[:, j], target[:, j])[0, 1]) if pred[:, j].std() > 0 else 0.0
        metrics[f"rmse_{name}"] = float(np.sqrt(np.mean((pred[:, j] - target[:, j]) ** 2)))
        metrics[f"pred_mean_{name}"], metrics[f"true_mean_{name}"] = (
            float(pred[:, j].mean()),
            float(target[:, j].mean()),
        )
        metrics[f"pred_std_{name}"], metrics[f"true_std_{name}"] = float(pred[:, j].std()), float(target[:, j].std())
    metrics["ccc_mean"] = float(np.mean(cccs))
    return metrics


def main(argv=None):
    from finetuning.predict import load_regressor, predict_frame
    from finetuning.dataset import read_labelled

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--csv", required=True, help="labelled CSV (e.g. data/processed/labelled/val.csv)")
    p.add_argument("--tokenizer", default=None, help="default: the path stored in the checkpoint")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    bundle = load_regressor(args.checkpoint, args.tokenizer, args.device)
    meta = bundle["meta"]
    df = read_labelled(args.csv, meta["text_column"], meta["target_columns"], meta["feature_columns"])
    pred = predict_frame(bundle, df, args.batch_size, clip=False)
    metrics = regression_metrics(pred, df[meta["target_columns"]].to_numpy(), meta["target_names"])
    for k, v in metrics.items():
        print(f"{k:28} {v:.4f}")


if __name__ == "__main__":
    main()
