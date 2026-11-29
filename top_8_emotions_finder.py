# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.

# pip install transformers torch pandas numpy scipy pyarrow
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import pipeline

# ====================== PARAMÈTRES À ADAPTER ======================
FILES = [
    {"path": "x_train_final.csv", "text_col": "clean_text", "source_col": "source", "default_source": None},
    {"path": "x_test_final.csv",  "text_col": "clean_text", "source_col": "source", "default_source": None},
    {"path": "x_Italia.csv",        "text_col": "clean_text", "source_col": "source", "default_source": "italia"},
]
N_PER_CELL = 30          # DISCOURS PAR (parlement, année). 30 = test rapide ; passer à 250 pour le rendu final
MAX_CHARS = 1200         # tronque les discours très longs
BATCH_SIZE = 256         # nombre de paires (texte, émotion) par passage GPU ; baisser si "CUDA out of memory"
RUN_MULTI_TRUE = True    # False pour gagner la moitié du temps (supprime le contrôle de robustesse)
MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"   # à vérifier sur Hugging Face

NEUTRAL = "no particular emotion (neutral, factual)"
EMOTIONS = [
    "anger", "fear", "joy", "sadness", "disgust", "surprise", "trust",
    "anticipation", "pride", "hope", "gratitude", "contempt", "compassion",
    "shame", "disappointment", "frustration", "enthusiasm", "respect", "irony",
]
LABELS = EMOTIONS + [NEUTRAL]
LAB_TO_IDX = {lab: i for i, lab in enumerate(LABELS)}
META_COLS = ["id", "source", "date", "year", "n_chars"]
rng = np.random.default_rng(0)


def detect_sep(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    return "\t" if first.count("\t") > first.count(",") else ","


# ====================== 1. ÉCHANTILLON PAR (PARLEMENT, ANNÉE) ======================
keep = {}
for cfg in FILES:
    path = cfg["path"]
    if not os.path.exists(path):
        print(f"[ATTENTION] Fichier introuvable, ignoré : {path}")
        continue
    sep = detect_sep(path)
    header = pd.read_csv(path, sep=sep, nrows=0).columns.tolist()
    if "date" not in header:
        print(f"[ATTENTION] {path} n'a pas de colonne 'date' : exclu de l'analyse temporelle")
        continue
    text_col = cfg["text_col"] if cfg["text_col"] in header else header[0]
    has_source = cfg["source_col"] in header
    has_id = "id" in header
    usecols = [text_col, "date"] + ([cfg["source_col"]] if has_source else []) + (["id"] if has_id else [])
    print(f"Lecture de {path} (sep={sep!r}, colonnes: {usecols})")

    for ch in pd.read_csv(path, sep=sep, usecols=usecols, chunksize=100_000, dtype=str):
        ch = ch.rename(columns={text_col: "clean_text"})
        ch["source"] = ch[cfg["source_col"]] if has_source else cfg["default_source"]
        if not has_id:
            ch["id"] = None
        ch["year"] = pd.to_datetime(ch["date"], errors="coerce").dt.year
        ch = ch[ch["clean_text"].notna() & (ch["clean_text"].str.strip() != "")
                & ch["year"].notna() & ch["source"].notna()].copy()
        if ch.empty:
            continue
        ch["_k"] = rng.random(len(ch))
        for (src, yr), g in ch.groupby(["source", "year"]):
            prev = keep.get((src, yr), g.iloc[0:0])
            keep[(src, yr)] = pd.concat(
                [prev, g[["id", "clean_text", "source", "date", "year", "_k"]]]
            ).nsmallest(N_PER_CELL, "_k")

if not keep:
    raise SystemExit("Aucun discours retenu : vérifie les noms de fichiers et de colonnes.")

sample = pd.concat(keep.values(), ignore_index=True).drop(columns="_k")
sample["year"] = sample["year"].astype(int)
sample["n_chars"] = sample["clean_text"].str.len()
print("\nEffectifs retenus par (année x parlement) :")
print(sample.groupby(["year", "source"]).size().unstack("source").fillna(0).astype(int))
print(f"\nTotal : {len(sample)} discours")

# ====================== 2. CLASSIFICATION ZERO-SHOT ======================
use_cuda = torch.cuda.is_available()
print("\nGPU détecté :", torch.cuda.get_device_name(0) if use_cuda else "aucun (CPU, ce sera lent)")
clf = pipeline(
    "zero-shot-classification",
    model=MODEL,
    device=0 if use_cuda else -1,
    torch_dtype=torch.float16 if use_cuda else torch.float32,
)

# Tri par longueur : moins de remplissage inutile dans chaque lot
texts_all = sample["clean_text"].astype(str).str.slice(0, MAX_CHARS).tolist()
order = np.argsort([len(t) for t in texts_all])
texts_sorted = [texts_all[i] for i in order]


def run(multi: bool) -> pd.DataFrame:
    print(f"\n--- Inférence (multi_label={multi}) sur {len(texts_sorted)} discours ---")
    scores_sorted = np.zeros((len(texts_sorted), len(LABELS)), dtype=np.float32)
    step = 64
    for i in range(0, len(texts_sorted), step):
        out = clf(
            texts_sorted[i:i + step],
            candidate_labels=LABELS,
            multi_label=multi,
            hypothesis_template="This speech expresses {}.",
            truncation=True,
            batch_size=BATCH_SIZE,
        )
        out = out if isinstance(out, list) else [out]
        for j, o in enumerate(out):
            for lab, sc in zip(o["labels"], o["scores"]):
                scores_sorted[i + j, LAB_TO_IDX[lab]] = sc
        if (i // step) % 10 == 0:
            print(f"  {min(i + step, len(texts_sorted))}/{len(texts_sorted)}", flush=True)
    scores = np.zeros_like(scores_sorted)
    scores[order] = scores_sorted            # remise dans l'ordre d'origine
    df = pd.DataFrame(scores, columns=LABELS)
    for c in META_COLS:
        df[c] = sample[c].values
    return df


S_false = run(False)
S_false.to_parquet("emotion_scores_false.parquet", index=False)

if RUN_MULTI_TRUE:
    S_true = run(True)
    S_true.to_parquet("emotion_scores_true.parquet", index=False)

    rank_f = S_false[EMOTIONS].mean().sort_values(ascending=False)
    rank_t = S_true[EMOTIONS].mean().sort_values(ascending=False)
    rho = spearmanr(rank_f, rank_t.reindex(rank_f.index)).statistic
    print("\n=== Top 8 : multi_label=False vs True ===")
    print(pd.DataFrame({
        "False (principal)": rank_f.index[:8], "Score_F": rank_f.values[:8].round(4),
        "True (robustesse)": rank_t.index[:8], "Score_T": rank_t.values[:8].round(4),
    }))
    print(f"Corrélation de Spearman (False vs True) : {rho:.4f}")

# ====================== 3. RÉSULTATS (classement principal : multi_label=False) ======================
def summarize(df):
    mean_p = df[LABELS].mean()
    dominant = df[LABELS].idxmax(axis=1).value_counts(normalize=True).reindex(LABELS).fillna(0)
    return pd.DataFrame({"score_moyen": mean_p, "part_dominante": dominant})


overall = summarize(S_false).sort_values("score_moyen", ascending=False)
print("\nTop 8 émotions globales (hors neutre) :")
print(overall.drop(index=NEUTRAL).head(8).round(4))
print(f"Part du neutre : {overall.loc[NEUTRAL, 'score_moyen']:.2%}")
overall.to_csv("emotions_overall.csv")

rows = []
for src, g in S_false.groupby("source"):
    t = summarize(g).drop(index=NEUTRAL).sort_values("score_moyen", ascending=False).head(8)
    print(f"\n--- {src} (Top 8) ---")
    print(t.round(4))
    t = t.reset_index().rename(columns={"index": "emotion"})
    t.insert(0, "source", src)
    rows.append(t)
pd.concat(rows, ignore_index=True).to_csv("emotions_by_source.csv", index=False)
print("\nTerminé. Fichiers : emotion_scores_*.parquet, emotions_overall.csv, emotions_by_source.csv")