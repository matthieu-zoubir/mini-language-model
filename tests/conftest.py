# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Test fixtures. The sentences below are hand-written unit-test inputs that live only in
pytest's temporary folders: they are not a dataset and never reach data/ or a model."""

import pandas as pd
import pytest

SENTENCES = [
    "Très bien ! C'est faux, et vous le savez.",
    "Je ne voterai pas ce texte, monsieur le ministre.",
    "La parole est à Mme la rapporteure.",
    "I don't think this is acceptable, not at all.",
    "Order, order! The honourable member will resume his seat.",
    "We must act now on climate and on jobs.",
    "Das ist überhaupt nicht wahr! Wir müssen handeln.",
    "Chiedo di parlare. Non è vero, onorevole collega!",
    "¡No estamos de acuerdo! Señoría, eso es inaceptable.",
    "Bravo 👏👏 ! Quelle honte 😡",
    "Δεν συμφωνώ καθόλου με αυτή την πρόταση.",
    "Это неправда! Мы против.",
]


def make_texts(n: int = 240):
    texts = []
    for i in range(n):
        a, b = SENTENCES[i % len(SENTENCES)], SENTENCES[(i * 7 + 3) % len(SENTENCES)]
        texts.append(f"{a} {b} ({i})" if i % 5 else f"{a} " * (1 + i % 40))  # some long ones
    return texts


@pytest.fixture
def corpus_csv(tmp_path):
    texts = make_texts()
    df = pd.DataFrame(
        {"id": range(len(texts)), "clean_text": texts, "source": ["fr", "en", "de", "it"] * (len(texts) // 4)}
    )
    df.loc[len(df)] = [len(df), "", "fr"]  # one empty row
    df.loc[len(df)] = [len(df), texts[1], "en"]  # one exact duplicate
    path = tmp_path / "raw.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_tokenizer(tmp_path, corpus_csv):
    from config import TokenizerConfig
    from tokenizer.load_tokenizer import load_tokenizer
    from tokenizer.train_tokenizer import train_tokenizer

    out = tmp_path / "tok" / "tokenizer.json"
    train_tokenizer(str(corpus_csv), "clean_text", str(out), TokenizerConfig(vocab_size=400, min_frequency=1))
    return load_tokenizer(str(out))
