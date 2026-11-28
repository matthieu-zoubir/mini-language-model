# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""End-to-end run of every script on the tiny test corpus, CPU only:
audit -> tokenizer -> MLM data -> pre-training (+ resume) -> labelled split -> fine-tuning A/B/C -> predict."""

import json

import numpy as np
import pandas as pd

from finetuning import predict, train_regression
from pretraining import train_mlm
from pretraining.checkpoint import load_checkpoint
from pretraining.dataset import LengthGroupedBatchSampler
from scripts import audit_corpus, prepare_data
from tokenizer import train_tokenizer

TINY_MODEL = ["--hidden-dim", "24", "--num-layers", "1", "--num-heads", "3", "--ffn-dim", "48", "--max-seq-len", "32"]


def test_length_grouped_sampler_budget_and_determinism():
    lengths = np.random.default_rng(0).integers(3, 200, 1000)
    s = LengthGroupedBatchSampler(lengths, max_tokens=1000, max_batch_size=64, group_size=4, seed=1)
    batches = s.batches_for_epoch(0)
    assert sorted(np.concatenate(batches).tolist()) == list(range(1000))  # every sample once
    assert all(len(b) * lengths[b].max() <= 1000 or len(b) == 1 for b in batches)
    s2 = LengthGroupedBatchSampler(lengths, max_tokens=1000, max_batch_size=64, group_size=4, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(batches, s2.batches_for_epoch(0)))
    s2.set_epoch(0, start_batch=5)
    assert len(list(s2)) == len(batches) - 5


def test_full_pipeline(tmp_path, corpus_csv):
    clean, tok = tmp_path / "corpus_clean.csv", tmp_path / "tok" / "tokenizer.json"
    report = audit_corpus.main(
        [
            "--input",
            str(corpus_csv),
            "--text-column",
            "clean_text",
            "--id-column",
            "id",
            "--group-column",
            "source",
            "--output",
            str(clean),
            "--report",
            str(tmp_path / "audit.json"),
        ]
    )
    assert report["missing_texts"] == 1 and report["exact_duplicates"] >= 1
    assert report["retained"] == len(pd.read_csv(clean))
    raw = pd.read_csv(corpus_csv, keep_default_na=False)
    assert set(pd.read_csv(clean)["text"]) <= set(raw["clean_text"])  # original text kept verbatim

    train_tokenizer.main(
        [
            "--input",
            str(clean),
            "--text-column",
            "text",
            "--vocab-size",
            "400",
            "--min-frequency",
            "1",
            "--output",
            str(tok),
        ]
    )
    mlm_dir = tmp_path / "mlm"
    prepare_data.main(
        [
            "mlm",
            "--input",
            str(clean),
            "--text-column",
            "text",
            "--tokenizer",
            str(tok),
            "--out-dir",
            str(mlm_dir),
            "--val-fraction",
            "0.2",
        ]
    )
    meta = json.loads((mlm_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["train"]["documents"] > 0 and meta["val"]["documents"] > 0

    common = [
        "--data-dir",
        str(mlm_dir),
        "--tokenizer",
        str(tok),
        "--checkpoint-dir",
        str(tmp_path / "ck"),
        "--log-dir",
        str(tmp_path / "logs"),
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--epochs",
        "3",
        "--max-tokens-per-batch",
        "256",
        "--target-tokens-per-step",
        "512",
        "--eval-every",
        "3",
        "--eval-batches",
        "2",
        "--save-every",
        "3",
        "--log-every",
        "1",
        *TINY_MODEL,
    ]
    first = train_mlm.main(common + ["--max-steps", "6", "--resume", "none"])
    assert first["global_step"] == 6 and np.isfinite(first["val_loss"])
    second = train_mlm.main(common + ["--max-steps", "10", "--resume", "auto"])
    assert second["global_step"] == 10  # resumed from step 6, not restarted
    ckpt = load_checkpoint(str(tmp_path / "ck" / "mlm" / "last.pt"))
    assert {"model", "optimizer", "scheduler", "rng", "state"} <= set(ckpt)
    encoder = tmp_path / "ck" / "mlm" / "encoder.pt"
    assert encoder.exists()

    # Labelled split: the targets below are a deterministic function of the text, made up for this test only.
    texts = pd.read_csv(clean)["text"]
    lab = pd.DataFrame(
        {
            "id": range(len(texts)),
            "clean_text": texts,
            "valence": [0.3 + 0.4 * ("!" in t) for t in texts],
            "arousal": [min(1.0, len(t) / 400) for t in texts],
            "feat_len": texts.str.len(),
            "feat_excl": texts.str.count("!"),
        }
    )
    lab_csv, lab_dir = tmp_path / "labelled.csv", tmp_path / "labelled"
    lab.to_csv(lab_csv, index=False)
    prepare_data.main(
        [
            "labelled",
            "--input",
            str(lab_csv),
            "--text-column",
            "clean_text",
            "--target-columns",
            "valence",
            "arousal",
            "--out-dir",
            str(lab_dir),
            "--val-fraction",
            "0.3",
        ]
    )
    train_keys = set(pd.read_csv(lab_dir / "train.csv")["clean_text"].map(prepare_data.near_duplicate_key))
    val_keys = set(pd.read_csv(lab_dir / "val.csv")["clean_text"].map(prepare_data.near_duplicate_key))
    assert train_keys and val_keys and not (train_keys & val_keys)  # no near-duplicate across the split

    reg = [
        "--train-csv",
        str(lab_dir / "train.csv"),
        "--val-csv",
        str(lab_dir / "val.csv"),
        "--text-column",
        "clean_text",
        "--target-columns",
        "valence",
        "arousal",
        "--checkpoint-dir",
        str(tmp_path / "ck"),
        "--log-dir",
        str(tmp_path / "logs"),
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--batch-size",
        "16",
        "--tokenizer",
        str(tok),
    ]
    for mode in ("features", "transformer", "fusion"):
        extra = [] if mode == "features" else ["--encoder", str(encoder)]
        extra += [] if mode == "transformer" else ["--feature-prefixes", "feat_"]
        summary = train_regression.main(reg + ["--mode", mode, *extra])
        assert summary["best_epoch"] is not None and np.isfinite(summary["ccc_mean"])
    table = pd.read_csv(tmp_path / "logs" / "experiments.tsv", sep="\t")
    assert list(table["mode"]) == ["features", "transformer", "fusion"]

    out = tmp_path / "submission.csv"
    predict.main(
        [
            "--checkpoint",
            str(tmp_path / "ck" / "reg-fusion-mse_ccc" / "regressor_best.pt"),
            "--input",
            str(lab_csv),
            "--output",
            str(out),
            "--nrows",
            "50",
            "--device",
            "cpu",
            "--output-columns",
            "valence_chunks_weighted_mean",
            "arousal_chunks_weighted_mean",
        ]
    )
    sub = pd.read_csv(out)
    assert list(sub.columns) == ["id", "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
    assert len(sub) == 50 and sub.iloc[:, 1:].stack().between(0, 1).all()
