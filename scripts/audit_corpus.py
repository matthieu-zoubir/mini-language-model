# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Streaming audit of a text corpus, and (optionally) the cleaned corpus for pre-training.

    python scripts/audit_corpus.py --input data/raw/x_train_final.csv --text-column clean_text \
        --id-column id --group-column source --output data/processed/corpus_clean.csv

Reports rows, missing / blank texts, exact duplicates (SHA-256 of a lightly normalised
text: NFC, casefold, collapsed spaces), retained texts, word / character statistics,
per-group figures and the writing systems seen. Memory: one 16-byte hash and two
integers per row, never the texts themselves.
With --output, retained rows are written with their ORIGINAL text (column `text`).
Give it only texts the rules allow for training (the training file, not the test file).
"""

import argparse
import hashlib
import os
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import check_columns, iter_csv_chunks, normalize_for_hash, write_json  # noqa: E402

SCRIPTS = {
    "latin": re.compile(r"[A-Za-zÀ-ɏ]"),
    "greek": re.compile(r"[Ͱ-Ͽ]"),
    "cyrillic": re.compile(r"[Ѐ-ӿ]"),
    "arabic": re.compile(r"[؀-ۿ]"),
    "cjk": re.compile(r"[぀-ヿ一-鿿가-힯]"),
}
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")


def dominant_script(text: str) -> str:
    counts = {name: len(rx.findall(text)) for name, rx in SCRIPTS.items()}
    name, n = max(counts.items(), key=lambda kv: kv[1])
    return name if n else "none"


def summary(values) -> dict:
    a = np.asarray(values)
    if a.size == 0:
        return {}
    return {
        "mean": round(float(a.mean()), 1),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": int(a.max()),
    }


def audit(args) -> dict:
    cols = [args.text_column] + [c for c in (args.id_column, args.group_column) if c] + list(args.keep_columns)
    cols = list(dict.fromkeys(cols))
    check_columns(args.input, cols)
    if args.output and os.path.abspath(args.output) == os.path.abspath(args.input):
        raise SystemExit("--output must differ from --input (never overwrite the raw data)")
    if args.output and os.path.exists(args.output) and not args.overwrite:
        raise SystemExit(f"{args.output} exists: pass --overwrite to replace it")

    seen = set()
    words, chars = [], []
    groups = defaultdict(Counter)
    group_words = defaultdict(list)
    scripts, emoji_texts = Counter(), 0
    lang_sample, rng = [], random.Random(0)
    n_rows = n_missing = n_blank = n_dup = n_kept = 0
    for k, chunk in enumerate(iter_csv_chunks(args.input, cols, args.chunk_rows, args.max_rows, empty_as_nan=True)):
        missing = chunk[args.text_column].isna()
        texts = chunk[args.text_column].fillna("")
        keep = np.zeros(len(chunk), dtype=bool)
        group_values = chunk[args.group_column].fillna("<missing>") if args.group_column else ["all"] * len(chunk)
        for i, (text, is_missing, group) in enumerate(zip(texts, missing, group_values)):
            n_rows += 1
            g = groups[group]
            g["rows"] += 1
            if is_missing:
                n_missing += 1
                g["missing"] += 1
                continue
            if not text.strip():
                n_blank += 1
                g["blank"] += 1
                continue
            digest = hashlib.sha256(normalize_for_hash(text).encode("utf-8")).digest()[:16]
            if digest in seen:
                n_dup += 1
                g["duplicates"] += 1
                if not args.keep_duplicates:
                    continue
            seen.add(digest)
            keep[i] = True
            n_kept += 1
            g["retained"] += 1
            nw = len(text.split())
            words.append(nw)
            chars.append(len(text))
            group_words[group].append(nw)
            if rng.random() < args.script_fraction:  # uniform sample: the file is sorted by source
                scripts[dominant_script(text)] += 1
                emoji_texts += bool(EMOJI.search(text))
            if args.detect_language:  # reservoir sample
                if len(lang_sample) < args.language_sample:
                    lang_sample.append(text)
                elif rng.random() < args.language_sample / n_kept:
                    lang_sample[rng.randrange(args.language_sample)] = text
        if args.output:
            out = chunk[keep].fillna("")
            out = out.rename(columns={args.text_column: args.output_text_column})
            order = (
                [c for c in (args.id_column,) if c]
                + [args.output_text_column]
                + [c for c in out.columns if c not in (args.id_column, args.output_text_column)]
            )
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            out[order].to_csv(args.output, mode="w" if k == 0 else "a", header=k == 0, index=False, encoding="utf-8")
        print(f"\r{n_rows:,} rows read, {n_kept:,} retained", end="", flush=True)
    print()

    report = {
        "input": os.path.abspath(args.input),
        "text_column": args.text_column,
        "rows": n_rows,
        "missing_texts": n_missing,
        "blank_texts": n_blank,
        "exact_duplicates": n_dup,
        "duplicates_kept": bool(args.keep_duplicates),
        "retained": n_kept,
        "words": summary(words),
        "characters": summary(chars),
        "dominant_script_share": {s: round(c / max(1, sum(scripts.values())), 4) for s, c in scripts.most_common()},
        "texts_with_emoji_share": round(emoji_texts / max(1, sum(scripts.values())), 4),
        "groups": {g: {**dict(c), "median_words": summary(group_words[g]).get("median")} for g, c in groups.items()},
        "output": os.path.abspath(args.output) if args.output else None,
    }
    if args.detect_language:
        try:
            import langid  # optional, audit only: never part of the model

            langs = Counter(langid.classify(t)[0] for t in lang_sample)
            report["language_sample"] = {
                "n": len(lang_sample),
                **{k: round(v / len(lang_sample), 4) for k, v in langs.most_common()},
            }
        except ImportError:
            report["language_sample"] = "langid not installed (pip install langid); use --group-column instead"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--text-column", required=True)
    p.add_argument("--id-column", default=None)
    p.add_argument("--group-column", default=None, help="e.g. source (parliament): stats per group")
    p.add_argument("--keep-columns", nargs="*", default=[], help="extra columns copied to --output")
    p.add_argument("--output", default=None, help="cleaned corpus CSV (original text, no empty rows / duplicates)")
    p.add_argument("--output-text-column", default="text")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--keep-duplicates", action="store_true")
    p.add_argument("--report", default=None, help="JSON report path (default logs/audit/<input name>.json)")
    p.add_argument("--chunk-rows", type=int, default=50_000)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--script-fraction", type=float, default=0.1, help="share of texts checked for writing system")
    p.add_argument("--detect-language", action="store_true", help="langid on a random sample (if installed)")
    p.add_argument("--language-sample", type=int, default=5_000)
    args = p.parse_args(argv)

    report = audit(args)
    path = args.report or os.path.join("logs", "audit", os.path.splitext(os.path.basename(args.input))[0] + ".json")
    write_json(path, report)
    print(
        f"rows {report['rows']:,} | missing {report['missing_texts']:,} | blank {report['blank_texts']:,} | "
        f"exact duplicates {report['exact_duplicates']:,} | retained {report['retained']:,}"
    )
    print(f"words: {report['words']}\ncharacters: {report['characters']}")
    print(f"scripts: {report['dominant_script_share']} | texts with emoji: {report['texts_with_emoji_share']}")
    for g, s in sorted(report["groups"].items()):
        print(f"  {g:20} {s}")
    if "language_sample" in report:
        print("languages:", report["language_sample"])
    print(f"Report: {path}" + (f" | cleaned corpus: {args.output}" if args.output else ""))
    return report


if __name__ == "__main__":
    main()
