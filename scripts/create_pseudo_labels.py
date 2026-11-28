
import os
import pandas as pd

INPUT = "data/raw/x_train_final.csv"
OUTPUT = "data/processed/pseudo_labelled.csv"
CHUNK_SIZE = 50_000

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

columns = [
    "id",
    "clean_text",
    "nrc_word_coverage",
    "nrc_V_mean",
    "nrc_A_mean",
]

first = True
total = 0
no_coverage = 0

for chunk in pd.read_csv(
    INPUT,
    usecols=columns,
    chunksize=CHUNK_SIZE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8",
):
    coverage = pd.to_numeric(chunk["nrc_word_coverage"])
    valence = pd.to_numeric(chunk["nrc_V_mean"])
    arousal = pd.to_numeric(chunk["nrc_A_mean"])

    # No NRC matches: use neutral fallback scores.
    no_match = coverage == 0
    valence.loc[no_match] = 0.5
    arousal.loc[no_match] = 0.5

    output = pd.DataFrame({
        "id": chunk["id"],
        "clean_text": chunk["clean_text"],
        "pseudo_valence": valence,
        "pseudo_arousal": arousal,
    })

    output.to_csv(
        OUTPUT,
        mode="w" if first else "a",
        header=first,
        index=False,
        encoding="utf-8",
    )

    first = False
    total += len(chunk)
    no_coverage += int(no_match.sum())

    print(f"\rProcessed {total:,} rows", end="", flush=True)

print("\n\nFinished.")
print(f"Total rows: {total:,}")
print(f"No NRC coverage: {no_coverage:,}")
print(f"Output: {OUTPUT}")
