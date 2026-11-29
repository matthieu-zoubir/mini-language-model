# License: GNU LGPL v3
import os, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from transformers import pipeline

# ===================== PARAMÈTRES =====================
DATA_DIR = "/content"                                    # fichiers téléversés directement dans Colab
OUT_DIR = os.path.join(DATA_DIR, "out"); os.makedirs(OUT_DIR, exist_ok=True)
FILES = [
    {"path": "x_train_final.csv", "text_col": "clean_text", "source_col": "source", "default_source": None},
    {"path": "x_test_final.csv",  "text_col": "clean_text", "source_col": "source", "default_source": None},
    {"path": "x_Italia.csv",      "text_col": "clean_text", "source_col": "source", "default_source": "italia"},
]

COUNTRY_MAP = {"senat": "France", "assemblee": "France", "uk_commons": "Royaume-Uni", "italia": "Italie"}  # à adapter
N_PER_CELL = 300            # discours par (parlement, année)
MIN_N = 100                 # une cellule plus petite n'est pas tracée (garder MIN_N <= N_PER_CELL)
MAX_CHARS = 1200
BATCH_SIZE = 256            # baisser (128, 64) en cas de "CUDA out of memory"
RUN_MULTI_TRUE = True       # contrôle de robustesse (double le temps)
REQUIRE_ALL_CHAMBERS = True # niveau pays : années où toutes les chambres du pays sont présentes
SAVE_TEXTS = True           # textes échantillonnés, pour l'annotation manuelle (CONFIDENTIEL)
REUSE_SCORES = True         # recharge les scores existants s'ils sont compatibles
MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"   # à vérifier sur Hugging Face

TOP = ["trust", "respect", "hope", "disappointment", "gratitude", "surprise", "anticipation", "irony"]
FEATURE_COLS = ["nrc_V_mean", "nrc_A_mean", "nrc_word_coverage", "log_n_words",
                "native_address_density", "native_second_person_density", "en_polite_address_density",
                "en_thanks_density", "native_bracketed_stage_density", "native_applause_cue",
                "native_laughter_cue", "native_interruption_cue"]
EMOTIONS = ["anger", "fear", "joy", "sadness", "disgust", "surprise", "trust", "anticipation", "pride",
            "hope", "gratitude", "contempt", "compassion", "shame", "disappointment", "frustration",
            "enthusiasm", "respect", "irony"]
NEUTRALS = ["procedural or administrative content", "neutral factual information", "no particular emotion"]
LABELS = EMOTIONS + NEUTRALS
LAB_TO_IDX = {l: i for i, l in enumerate(LABELS)}
CHANCE = 1 / len(LABELS)    # score moyen attendu si le modèle ne discrimine pas du tout
rng = np.random.default_rng(0)
assert all(e in EMOTIONS for e in TOP), "TOP doit être inclus dans EMOTIONS"
if MIN_N > N_PER_CELL:
    print("[ATTENTION] MIN_N > N_PER_CELL : aucune cellule ne sera tracée.")

# ===================== 1. ÉCHANTILLON PAR (PARLEMENT, ANNÉE) =====================
def detect_sep(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    return "\t" if first.count("\t") > first.count(",") else ","

def build_sample():
    keep = {}
    for cfg in FILES:
        path = os.path.join(DATA_DIR, cfg["path"])
        if not os.path.exists(path):
            print(f"[ATTENTION] introuvable, ignoré : {path}"); continue
        sep = detect_sep(path)
        header = pd.read_csv(path, sep=sep, nrows=0).columns.tolist()
        if "date" not in header:
            print(f"[ATTENTION] {path} sans colonne 'date' : exclu"); continue
        stem = os.path.splitext(os.path.basename(path))[0]
        text_col = cfg["text_col"] if cfg["text_col"] in header else header[0]
        has_src, has_id = cfg["source_col"] in header, "id" in header
        feats = [c for c in FEATURE_COLS if c in header]
        usecols = list(dict.fromkeys([text_col, "date"] + ([cfg["source_col"]] if has_src else [])
                                     + (["id"] if has_id else []) + feats))
        print(f"Lecture de {path} (sep={sep!r})")
        for ch in pd.read_csv(path, sep=sep, usecols=usecols, chunksize=100_000, dtype=str):
            ch = ch.rename(columns={text_col: "clean_text"})
            ids = ch["id"] if has_id else pd.Series(ch.index.astype(str), index=ch.index)
            ch["uid"] = stem + ":" + ids
            ch["source"] = ch[cfg["source_col"]] if has_src else cfg["default_source"]
            ch["year"] = pd.to_datetime(ch["date"], errors="coerce").dt.year
            ch = ch[ch["clean_text"].notna() & (ch["clean_text"].str.strip() != "")
                    & ch["year"].notna() & ch["source"].notna()].copy()
            if ch.empty: continue
            ch["_k"] = rng.random(len(ch))
            cols = ["uid", "clean_text", "source", "date", "year", "_k"] + feats
            for (src, yr), g in ch.groupby(["source", "year"]):
                prev = keep.get((src, yr), g[cols].iloc[0:0])
                keep[(src, yr)] = pd.concat([prev, g[cols]]).nsmallest(N_PER_CELL, "_k")
    if not keep:
        raise SystemExit("Aucun discours retenu : vérifie DATA_DIR, les noms de fichiers et de colonnes.")
    s = pd.concat(keep.values(), ignore_index=True).drop(columns="_k")
    s["year"] = s["year"].astype(int)
    s["n_chars"] = s["clean_text"].str.len()
    for f in FEATURE_COLS:
        if f in s.columns:
            s[f] = pd.to_numeric(s[f].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return s

# ===================== 2. ZERO-SHOT =====================
SC_F = os.path.join(OUT_DIR, "emotion_scores_false.parquet")
SC_T = os.path.join(OUT_DIR, "emotion_scores_true.parquet")
S = None
if REUSE_SCORES and os.path.exists(SC_F):
    old = pd.read_parquet(SC_F)
    if all(l in old.columns for l in LABELS):
        S = old; print("Scores existants rechargés :", SC_F)
    else:
        print("Anciens scores incompatibles (étiquettes différentes) : recalcul complet")
if S is None:
    sample = build_sample()
    print("\nEffectifs retenus (année x parlement) :")
    print(sample.groupby(["year", "source"]).size().unstack("source").fillna(0).astype(int))
    if SAVE_TEXTS:
        sample[["uid", "clean_text"]].to_parquet(os.path.join(OUT_DIR, "sample_texts.parquet"), index=False)

    use_cuda = torch.cuda.is_available()
    clf = pipeline("zero-shot-classification", model=MODEL, device=0 if use_cuda else -1,
                   torch_dtype=torch.float16 if use_cuda else torch.float32)
    texts = sample["clean_text"].astype(str).str.slice(0, MAX_CHARS).tolist()
    order = np.argsort([len(t) for t in texts])
    texts_sorted = [texts[i] for i in order]
    META = ["uid", "source", "date", "year", "n_chars"] + [f for f in FEATURE_COLS if f in sample.columns]

    def run(multi):
        print(f"\n--- Inférence (multi_label={multi}) sur {len(texts)} discours ---")
        sc = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        step = 64
        for i in range(0, len(texts), step):
            out = clf(texts_sorted[i:i + step], candidate_labels=LABELS, multi_label=multi,
                      hypothesis_template="The speaker expresses {}.", truncation=True, batch_size=BATCH_SIZE)
            out = out if isinstance(out, list) else [out]
            for j, o in enumerate(out):
                for lab, s_ in zip(o["labels"], o["scores"]):
                    sc[i + j, LAB_TO_IDX[lab]] = s_
            if (i // step) % 10 == 0: print(f"  {min(i + step, len(texts))}/{len(texts)}", flush=True)
        res = np.zeros_like(sc); res[order] = sc
        df = pd.DataFrame(res, columns=LABELS)
        for c in META: df[c] = sample[c].values
        return df

    S = run(False); S.to_parquet(SC_F, index=False)
    if RUN_MULTI_TRUE: run(True).to_parquet(SC_T, index=False)

# ===================== 3. MÉTRIQUES =====================
S["country"] = S["source"].map(COUNTRY_MAP).fillna(S["source"])
S["p_neutral"] = S[NEUTRALS].sum(axis=1)                  # M1 : part de contenu neutre ou procédural
emo_sum = S[EMOTIONS].sum(axis=1)
for e in TOP:
    S[f"raw_{e}"] = S[e]                                  # M2 : score moyen brut (à comparer au niveau de hasard)
    S[f"share_{e}"] = S[e] / emo_sum                      # M3 : composition (part parmi les 19 émotions)
    S[f"z_{e}"] = (S[e] - S[e].mean()) / S[e].std()       # M4 : écart relatif à la moyenne globale
print("Score moyen global des 8 émotions (hasard =", round(CHANCE, 3), ") :")
print(S[TOP].mean().sort_values(ascending=False).round(4))

def complete_years(df):
    n_ch = df.groupby("country")["source"].nunique()
    n_y = df.groupby(["country", "year"])["source"].nunique().rename("n_y").reset_index()
    t = df.merge(n_y, on=["country", "year"])
    return t[t["n_y"] == t["country"].map(n_ch)].drop(columns="n_y")

def cell_stats(df, by, cols):
    g = df.groupby([by, "year"])
    mean, sd, n = g[cols].mean(), g[cols].std(), g.size()
    ok = n >= MIN_N
    return mean.loc[ok], sd.div(np.sqrt(n), axis=0).loc[ok], n.loc[ok]

def lines(ax, mean, se, col, groups):
    for gname in groups:
        d, e = mean.loc[gname, col], se.loc[gname, col]
        ax.plot(d.index, d.values, marker="o", ms=3, label=gname)
        ax.fill_between(d.index, d.values - 1.96 * e.values, d.values + 1.96 * e.values, alpha=0.15)

def grid8(mean, se, groups, prefix, ylab, fname, hline=None):
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for ax, e in zip(axes.ravel(), TOP):
        lines(ax, mean, se, f"{prefix}{e}", groups); ax.set_title(e)
        if hline is not None: ax.axhline(hline, color="k", ls="--", lw=0.8)
    axes[0, 0].legend(fontsize=8); fig.supylabel(ylab); fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=200); plt.show()

def make_figs(df, by, tag):
    cols = ["p_neutral"] + [f"{p}{e}" for p in ("raw_", "share_", "z_") for e in TOP]
    mean, se, n = cell_stats(df, by, cols)
    if mean.empty:
        print(f"[{tag}] aucune cellule >= MIN_N={MIN_N} : augmente N_PER_CELL ou baisse MIN_N"); return
    groups = sorted(mean.index.get_level_values(0).unique())
    print(f"\n[{tag}] années par groupe :", {g: (int(mean.loc[g].index.min()), int(mean.loc[g].index.max())) for g in groups})

    fig, ax = plt.subplots(figsize=(9, 4.5)); lines(ax, mean, se, "p_neutral", groups)
    ax.set(xlabel="Année", ylabel="p(neutre ou procédural)"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_fig1_neutre.png"), dpi=200); plt.show()

    grid8(mean, se, groups, "raw_", "Score moyen brut (pointillé = hasard)", f"{tag}_fig2_score_brut.png", hline=CHANCE)
    grid8(mean, se, groups, "share_", "Part dans les émotions (composition)", f"{tag}_fig3_composition.png")
    grid8(mean, se, groups, "z_", "Écart relatif à la moyenne globale (z)", f"{tag}_fig4_relatif.png", hline=0)

    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), sharey=True, squeeze=False)
    for ax, gname in zip(axes[0], groups):
        for e in TOP:
            d = mean.loc[gname, f"z_{e}"]; ax.plot(d.index, d.values, marker=".", label=e)
        ax.set_title(gname); ax.set_xlabel("Année")
    axes[0][0].set_ylabel("Écart relatif (z)"); axes[0][-1].legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_fig5_par_groupe.png"), dpi=200); plt.show()

    if len(groups) > 1:   # on compare les tendances, pas les niveaux
        P = mean["p_neutral"].unstack(by)
        ax = ((P - P.mean()) / P.std()).plot(marker="o", figsize=(9, 4.5))
        ax.set(xlabel="Année", ylabel="p(neutre) standardisé par groupe"); ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(OUT_DIR, f"{tag}_fig6_dynamiques.png"), dpi=200); plt.show()
        print(f"[{tag}] corrélation des variations annuelles (p_neutre) :\n", P.diff().corr().round(2))

    mean.join(se, rsuffix="_se").assign(n=n).to_csv(os.path.join(OUT_DIR, f"agg_{tag}.csv"))  # agrégats seulement

make_figs(S, "source", "chambre")
make_figs(complete_years(S) if REQUIRE_ALL_CHAMBERS else S, "country", "pays")
print("\nTerminé. Figures et agrégats dans :", OUT_DIR)