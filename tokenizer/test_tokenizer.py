# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Inspect a trained tokenizer: vocabulary, multilingual examples, [UNK] rate, lengths.

    python -m tokenizer.test_tokenizer                      # built-in examples only
    python -m tokenizer.test_tokenizer --input data/processed/corpus_clean.csv \
        --text-column text --group-column source --sample 20000

The built-in sentences are hand-written probes (not data). With --input, statistics
are computed on the first `--sample` texts of the real corpus.
"""

import argparse
import unicodedata
from collections import defaultdict

import numpy as np

from common import check_columns, iter_csv_chunks
from config import SPECIAL_TOKENS, UNK_ID, ModelConfig, PathsConfig
from tokenizer.load_tokenizer import load_tokenizer

PROBES = {
    "fr": "Très bien ! C'est faux, et vous le savez… Je ne voterai pas ce texte.",
    "en": "I don't think this is acceptable — not at all. Order, order!",
    "de": "Das ist überhaupt nicht wahr! Wir müssen jetzt handeln.",
    "it": "Chiedo di parlare. Non è vero, onorevole collega!",
    "es": "¡No estamos de acuerdo! Señoría, eso es inaceptable.",
    "el": "Δεν συμφωνώ καθόλου με αυτή την πρόταση.",
    "ru": "Это неправда! Мы против.",
    "zh": "我们不同意这个提案。",
    "emoji": "Bravo 👏👏 ! Quelle honte 😡",
}


def report_probes(tok) -> bool:
    all_ok = True
    for lang, text in PROBES.items():
        ids = tok.encode(text, add_special_tokens=False)
        ok = tok.decode(ids) == unicodedata.normalize("NFC", text)
        all_ok &= ok
        print(f"[{lang:5}] {len(ids):3d} tokens  roundtrip={'OK ' if ok else 'BAD'}  {tok.tokens(text)[:12]}")
    return all_ok


def report_corpus(tok, path, text_column, group_column, sample, chunk_rows):
    cols = [text_column] + ([group_column] if group_column else [])
    check_columns(path, cols)
    body = ModelConfig().max_seq_len - 2
    stats = defaultdict(lambda: {"texts": 0, "words": 0, "tokens": 0, "unk": 0, "bad_roundtrip": 0, "lens": []})
    seen = 0
    for chunk in iter_csv_chunks(path, cols, chunk_rows):
        chunk = chunk[chunk[text_column].str.strip() != ""].head(sample - seen)
        texts = chunk[text_column].tolist()
        groups = chunk[group_column].tolist() if group_column else ["all"] * len(texts)
        for text, group, ids in zip(texts, groups, tok.encode_batch(texts)):
            for key in {"all", group}:
                s = stats[key]
                s["texts"] += 1
                s["words"] += len(text.split())
                s["tokens"] += len(ids)
                s["unk"] += ids.count(UNK_ID)
                s["lens"].append(len(ids))
                s["bad_roundtrip"] += tok.decode(ids) != unicodedata.normalize("NFC", text).lstrip(" ")
        seen += len(texts)
        if seen >= sample:
            break
    print(f"\nCorpus sample: {seen} texts from {path}")
    print(
        f"{'group':14} {'texts':>7} {'tok/word':>8} {'unk %':>7} {'median':>6} {'p90':>5} {'>1 chunk':>8} {'bad rt':>6}"
    )
    for key, s in sorted(stats.items(), key=lambda kv: (kv[0] != "all", kv[0])):
        lens = np.asarray(s["lens"])
        print(
            f"{key:14} {s['texts']:7d} {s['tokens'] / max(1, s['words']):8.2f} {100 * s['unk'] / max(1, s['tokens']):7.3f} "
            f"{np.median(lens):6.0f} {np.percentile(lens, 90):5.0f} {100 * np.mean(lens > body):7.1f}% {s['bad_roundtrip']:6d}"
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", default=PathsConfig.tokenizer_file)
    p.add_argument("--input", default=None, help="optional corpus CSV for statistics")
    p.add_argument("--text-column", default="text")
    p.add_argument("--group-column", default=None, help="e.g. source (one row of stats per group)")
    p.add_argument("--sample", type=int, default=20_000)
    p.add_argument("--chunk-rows", type=int, default=20_000)
    args = p.parse_args(argv)

    tok = load_tokenizer(args.tokenizer)
    print(f"Tokenizer {args.tokenizer}: vocab size {tok.vocab_size}")
    print("Special ids:", {t: tok.tok.token_to_id(t) for t in SPECIAL_TOKENS})
    ok = report_probes(tok)
    if args.input:
        report_corpus(tok, args.input, args.text_column, args.group_column, args.sample, args.chunk_rows)
    if not ok:
        raise SystemExit("Some probes do not decode back to the original text.")


if __name__ == "__main__":
    main()
