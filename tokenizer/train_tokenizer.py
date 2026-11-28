# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Train a multilingual byte-level BPE tokenizer from scratch on the unlabelled corpus.

    python -m tokenizer.train_tokenizer --input data/processed/corpus_clean.csv \
        --text-column text --vocab-size 16000

The CSV is streamed chunk by chunk (never loaded whole). Give it the TRAINING corpus
only: no validation or test text unless the competition rules allow it.
Output: tokenizer/tokenizer.json (+ tokenizer_meta.json next to it).
"""

import argparse
import os
import time

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from common import add_config_args, check_columns, config_from_args, file_sha256, iter_csv_chunks, write_json
from config import CLS_ID, SEP_ID, SPECIAL_TOKENS, PathsConfig, TokenizerConfig
from tokenizer.load_tokenizer import verify_special_tokens


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()  # canonical unicode only: accents, case, emojis untouched
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)  # any script, any byte
    tok.decoder = decoders.ByteLevel()
    return tok


def text_batches(path, text_column, chunk_rows, max_texts, counter):
    for chunk in iter_csv_chunks(path, [text_column], chunk_rows):
        texts = [t for t in chunk[text_column] if t.strip()]
        if max_texts is not None:
            texts = texts[: max_texts - counter["texts"]]
        counter["texts"] += len(texts)
        if texts:
            yield texts
        if max_texts is not None and counter["texts"] >= max_texts:
            return


def train_tokenizer(input_path: str, text_column: str, output: str, cfg: TokenizerConfig) -> Tokenizer:
    if not os.path.exists(input_path):
        raise SystemExit(
            f"Input corpus not found: {input_path}\n"
            "Build it first from the raw CSV (keeps original text, drops empty rows and exact duplicates):\n"
            "  python scripts/audit_corpus.py --input data/raw/<train>.csv --text-column clean_text "
            "--output data/processed/corpus_clean.csv"
        )
    check_columns(input_path, [text_column])
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=list(SPECIAL_TOKENS),  # inserted first, in order -> ids 0..4
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    counter, t0 = {"texts": 0}, time.time()
    tok.train_from_iterator(text_batches(input_path, text_column, cfg.chunk_rows, cfg.max_texts, counter), trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", CLS_ID), ("[SEP]", SEP_ID)],
    )
    verify_special_tokens(tok)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    tok.save(output)
    meta = {
        "input": os.path.abspath(input_path),
        "text_column": text_column,
        "texts_used": counter["texts"],
        "vocab_size_requested": cfg.vocab_size,
        "vocab_size": tok.get_vocab_size(),
        "min_frequency": cfg.min_frequency,
        "special_tokens": {t: i for i, t in enumerate(SPECIAL_TOKENS)},
        "seconds": round(time.time() - t0, 1),
        "tokenizer_sha256": file_sha256(output),
    }
    write_json(os.path.join(os.path.dirname(output) or ".", "tokenizer_meta.json"), meta)
    print(f"Tokenizer saved to {output}: vocab {meta['vocab_size']}, {meta['texts_used']} texts, {meta['seconds']} s")
    return tok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=PathsConfig.clean_corpus)
    p.add_argument("--text-column", default="text")
    p.add_argument("--output", default=PathsConfig.tokenizer_file)
    add_config_args(p, TokenizerConfig())
    args = p.parse_args(argv)
    train_tokenizer(args.input, args.text_column, args.output, config_from_args(TokenizerConfig, args))


if __name__ == "__main__":
    main()
