# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Data preparation, streamed (the CSV is never loaded whole).

  columns   list a CSV's columns grouped by prefix (to pick text / target / feature names)
            python scripts/prepare_data.py columns --input data/raw/x_train_final.csv

  mlm       tokenise the cleaned corpus once, split it train / val for MLM, write binary files
            python scripts/prepare_data.py mlm --input data/processed/corpus_clean.csv --text-column text

  labelled  split a labelled CSV into train.csv / val.csv for fine-tuning
            python scripts/prepare_data.py labelled --input <labelled.csv> --text-column clean_text \
                --target-columns <valence_col> <arousal_col>

Both splits are decided by a hash of the text's letters (`common.near_duplicate_key`):
identical or near-identical texts ("Bravo !" / "bravo!!") always land on the same side,
so validation never contains a copy of a training text. Same seed = same split for everyone.
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (  # noqa: E402
    check_columns,
    file_sha256,
    iter_csv_chunks,
    near_duplicate_key,
    read_header,
    stable_fraction,
    write_json,
)
from config import MLMConfig, ModelConfig, PathsConfig  # noqa: E402


def is_val(text: str, val_fraction: float, seed: int) -> bool:
    return stable_fraction(near_duplicate_key(text), seed) < val_fraction


def cmd_columns(args):
    header = read_header(args.input)
    groups = defaultdict(list)
    for col in header:
        groups[col.split("_")[0] if "_" in col else col].append(col)
    print(f"{args.input}: {len(header)} columns")
    for prefix, cols in groups.items():
        shown = ", ".join(cols[:6]) + (f" ... (+{len(cols) - 6})" if len(cols) > 6 else "")
        print(f"  {prefix + '_*' if len(cols) > 1 else prefix:24} {len(cols):4d}  {shown}")


def cmd_mlm(args):
    from pretraining.dataset import CorpusWriter
    from tokenizer.load_tokenizer import load_tokenizer

    check_columns(args.input, [args.text_column])
    tok = load_tokenizer(args.tokenizer)
    if tok.vocab_size > np.iinfo(np.uint16).max:
        raise SystemExit("vocab > 65535 does not fit the uint16 storage")
    if os.path.exists(os.path.join(args.out_dir, "meta.json")) and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already prepared: pass --overwrite to rebuild it")
    writers = {"train": CorpusWriter(args.out_dir, "train"), "val": CorpusWriter(args.out_dir, "val")}
    lengths = {"train": [], "val": []}
    n_seen = 0
    for chunk in iter_csv_chunks(args.input, [args.text_column], args.chunk_rows, args.max_texts):
        texts = [t for t in chunk[args.text_column] if t.strip()]
        for text, ids in zip(texts, tok.encode_batch(texts)):
            if not ids:
                continue
            split = "val" if is_val(text, args.val_fraction, args.seed) else "train"
            writers[split].add(ids)
            lengths[split].append(len(ids))
        n_seen += len(texts)
        print(f"\r{n_seen:,} texts tokenised", end="", flush=True)
    print()
    counts = {s: w.close() for s, w in writers.items()}
    body = ModelConfig().max_seq_len - 2
    meta = {
        "input": os.path.abspath(args.input),
        "text_column": args.text_column,
        "tokenizer": os.path.abspath(args.tokenizer),
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "vocab_size": tok.vocab_size,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "split_rule": "sha1(seed:near_duplicate_key(text)) < val_fraction",
    }
    for split in ("train", "val"):
        a = np.asarray(lengths[split] or [0])
        meta[split] = {
            "documents": counts[split],
            "tokens": int(a.sum()),
            "median_tokens": float(np.median(a)),
            "p90_tokens": float(np.percentile(a, 90)),
            "max_tokens": int(a.max()),
            f"share_over_{body}_tokens": round(float(np.mean(a > body)), 4),
        }
    write_json(os.path.join(args.out_dir, "meta.json"), meta)
    print(f"train: {meta['train']}\nval:   {meta['val']}\n-> {args.out_dir}")
    if counts["val"] == 0:
        print("WARNING: empty validation split; raise --val-fraction")


def cmd_labelled(args):
    header = check_columns(args.input, [args.text_column] + args.target_columns)
    cols = header if not args.columns else list(dict.fromkeys([args.text_column, *args.target_columns, *args.columns]))
    os.makedirs(args.out_dir, exist_ok=True)
    paths = {s: os.path.join(args.out_dir, f"{s}.csv") for s in ("train", "val")}
    if any(os.path.exists(p) for p in paths.values()) and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already has train/val files: pass --overwrite")
    counts, dropped, first = Counter(), 0, True
    for chunk in iter_csv_chunks(args.input, cols, args.chunk_rows):
        if args.min_words:
            ok = chunk[args.text_column].str.split().str.len().fillna(0) >= args.min_words
            dropped += int((~ok).sum())
            chunk = chunk[ok]
        val = np.array([is_val(t, args.val_fraction, args.seed) for t in chunk[args.text_column]], dtype=bool)
        for split, mask in (("train", ~val), ("val", val)):
            chunk[mask].to_csv(paths[split], mode="w" if first else "a", header=first, index=False, encoding="utf-8")
            counts[split] += int(mask.sum())
        first = False
        print(f"\r{sum(counts.values()):,} rows split", end="", flush=True)
    print()
    meta = {
        "input": os.path.abspath(args.input),
        "text_column": args.text_column,
        "target_columns": args.target_columns,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "min_words": args.min_words,
        "dropped_short": dropped,
        "rows": dict(counts),
        "split_rule": "sha1(seed:near_duplicate_key(text)) < val_fraction",
    }
    write_json(os.path.join(args.out_dir, "split_meta.json"), meta)
    print(f"train {counts['train']:,} / val {counts['val']:,} rows -> {args.out_dir}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("columns")
    c.add_argument("--input", required=True)

    m = sub.add_parser("mlm")
    m.add_argument("--input", default=PathsConfig.clean_corpus)
    m.add_argument("--text-column", default="text")
    m.add_argument("--tokenizer", default=PathsConfig.tokenizer_file)
    m.add_argument("--out-dir", default=PathsConfig.mlm_data_dir)
    m.add_argument("--val-fraction", type=float, default=MLMConfig.val_fraction)
    m.add_argument("--seed", type=int, default=MLMConfig.seed)
    m.add_argument("--chunk-rows", type=int, default=20_000)
    m.add_argument("--max-texts", type=int, default=None)
    m.add_argument("--overwrite", action="store_true")

    lab = sub.add_parser("labelled")
    lab.add_argument("--input", required=True)
    lab.add_argument("--text-column", required=True)
    lab.add_argument("--target-columns", nargs="+", required=True)
    lab.add_argument("--columns", nargs="*", default=[], help="keep only these extra columns (default: all)")
    lab.add_argument("--min-words", type=int, default=0, help="drop texts shorter than this")
    lab.add_argument("--out-dir", default=PathsConfig.labelled_dir)
    lab.add_argument("--val-fraction", type=float, default=0.2)
    lab.add_argument("--seed", type=int, default=42)
    lab.add_argument("--chunk-rows", type=int, default=50_000)
    lab.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    {"columns": cmd_columns, "mlm": cmd_mlm, "labelled": cmd_labelled}[args.cmd](args)


if __name__ == "__main__":
    main()
