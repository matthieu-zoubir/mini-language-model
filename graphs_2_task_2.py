# License: GNU LGPL v3
import os, itertools, numpy as np, pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "/content/out"
COUNTRY_MAP = {"senat": "France", "assemblee": "France", "uk_commons": "Royaume-Uni", "italia": "Italie"}
TOP = ["trust", "respect", "hope", "disappointment", "gratitude", "surprise", "anticipation", "irony"]
EMOTIONS = ["anger", "fear", "joy", "sadness", "disgust", "surprise", "trust", "anticipation", "pride",
            "hope", "gratitude", "contempt", "compassion", "shame", "disappointment", "frustration",
            "enthusiasm", "respect", "irony"]
NEUTRALS = ["procedural or administrative content", "neutral factual information", "no particular emotion"]
LAB = EMOTIONS + NEUTRALS
CHANCE = 1 / len(LAB)
MIN_NB = 50
rng = np.random.default_rng(1)

S = pd.read_parquet(os.path.join(OUT_DIR, "emotion_scores_false.parquet"))
S["country"] = S["source"].map(COUNTRY_MAP).fillna(S["source"])
S["p_neutral"] = S[NEUTRALS].sum(axis=1)
P = S[LAB].values
S["max_score"] = P.max(axis=1)
S["entropy"] = -(P * np.log(P + 1e-12)).sum(axis=1) / np.log(P.shape[1])   # 1 = indécision totale
S["top_label"] = S[LAB].idxmax(axis=1)
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, name), dpi=200); plt.show()

# L1 : le modèle discrimine-t-il ?
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(S["max_score"], bins=50); ax[0].axvline(CHANCE, color="r", ls="--", label="hasard")
ax[0].set_title("Score de l'étiquette dominante"); ax[0].legend()
ax[1].hist(S["entropy"], bins=50); ax[1].set_title("Entropie normalisée (1 = indécis)")
ax[2].hist(S["p_neutral"], bins=50); ax[2].set_title("p(neutre ou procédural)")
save(fig, "limite1_discrimination.png")
print(f"Score dominant médian : {S['max_score'].median():.3f} (hasard : {CHANCE:.3f}) | neutre moyen : {S['p_neutral'].mean():.1%}")

# L2 : signal des 8 émotions au-dessus du hasard
rows = []
for e in TOP:
    m, se = S[e].mean(), S[e].std() / np.sqrt(len(S))
    rows.append({"emotion": e, "score": m, "ic": 1.96 * se, "top1": (S["top_label"] == e).mean()})
R = pd.DataFrame(rows).set_index("emotion")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].bar(R.index, R["score"], yerr=R["ic"]); ax[0].axhline(CHANCE, color="r", ls="--", label="hasard")
ax[0].set_title("Score moyen des 8 émotions"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=45)
ax[1].bar(R.index, R["top1"]); ax[1].axhline(CHANCE, color="r", ls="--", label="hasard")
ax[1].set_title("Part des discours où l'émotion est dominante"); ax[1].tick_params(axis="x", rotation=45)
save(fig, "limite2_signal_vs_hasard.png")
print(R.round(4))

# L3 : accord entre les deux modes (multi_label False vs True)
tp = os.path.join(OUT_DIR, "emotion_scores_true.parquet")
if os.path.exists(tp):
    T = pd.read_parquet(tp).set_index("uid").loc[S["uid"]].reset_index()
    rho = pd.Series({e: S[e].corr(T[e], method="spearman") for e in TOP}).sort_values()
    agree = (S[LAB].values.argmax(1) == T[LAB].values.argmax(1)).mean()
    fig, ax = plt.subplots(figsize=(7, 4)); rho.plot.barh(ax=ax)
    ax.set_title(f"Accord entre les 2 modes (Spearman)\nmême étiquette dominante : {agree:.0%}")
    save(fig, "limite3_accord_modes.png")

# L4 : confusion avec la politesse et validité convergente (lexique NRC)
vars_ = [v for v in ["nrc_V_mean", "nrc_A_mean", "native_address_density", "native_second_person_density",
                     "en_polite_address_density", "en_thanks_density"] if v in S.columns]
def corr(e, v):
    d = S[S["country"] == "Royaume-Uni"] if v.startswith("en_") else S   # les mesures en_* n'existent qu'en anglais
    return d[e].corr(d[v], method="spearman") if d[v].notna().sum() > 100 else np.nan
C = pd.DataFrame({v: [corr(e, v) for e in TOP] for v in vars_}, index=TOP)
fig, ax = plt.subplots(figsize=(1.4 * len(vars_) + 3, 5))
im = ax.imshow(C.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax.set_xticks(range(len(vars_))); ax.set_xticklabels(vars_, rotation=40, ha="right")
ax.set_yticks(range(len(TOP))); ax.set_yticklabels(TOP)
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        if not np.isnan(C.values[i, j]): ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax); ax.set_title("Émotions du modèle vs lexique NRC / formules de politesse")
save(fig, "limite4_validite_politesse.png")

# L5 : confusion avec la longueur du discours
S["len_bin"] = pd.qcut(S["n_chars"], 10, duplicates="drop")
g = S.groupby("len_bin", observed=True); x = g["n_chars"].median()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(x, g["p_neutral"].mean(), marker="o"); ax[0].set(xscale="log", xlabel="Longueur (caractères)", ylabel="p(neutre)")
for e in TOP: ax[1].plot(x, g[e].mean(), marker=".", label=e)
ax[1].set(xscale="log", xlabel="Longueur (caractères)", ylabel="Score moyen"); ax[1].legend(fontsize=7)
save(fig, "limite5_longueur.png")

# L6 : dérives de la longueur et des conventions de transcription dans le temps
feats = [f for f in ["n_chars", "native_bracketed_stage_density", "native_applause_cue",
                     "native_laughter_cue", "native_interruption_cue"] if f in S.columns]
gy = S.groupby(["country", "year"]); M = gy[feats].mean().loc[gy.size() >= MIN_NB]
fig, axes = plt.subplots(1, len(feats), figsize=(4.5 * len(feats), 3.8), squeeze=False)
for ax, f in zip(axes[0], feats):
    for c in M.index.get_level_values(0).unique():
        d = M.loc[c, f]; ax.plot(d.index, d.values, marker=".", label=c)
    ax.set_title(f, fontsize=9)
axes[0][0].legend(fontsize=8); save(fig, "limite6_derives_temporelles.png")

# L7 : bruit d'échantillonnage selon la taille des cellules
gc = S.groupby(["source", "year"])["p_neutral"].agg(["size", "std"]); gc["ci"] = 1.96 * gc["std"] / np.sqrt(gc["size"])
fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter(gc["size"], gc["ci"], s=12)
ax.set(xlabel="Discours par cellule (parlement, année)", ylabel="Demi-largeur IC95 de p(neutre)")
save(fig, "limite7_bruit.png")

# L8 : les écarts entre parlements dépassent-ils le bruit ? (test de permutation sur les 8 émotions)
share = S[TOP].div(S[TOP].sum(axis=1), axis=0); src = S["source"].values; X = share.values; rows = []
for a, b in itertools.combinations(sorted(set(src)), 2):
    Xa, Xb = X[src == a], X[src == b]
    d = np.linalg.norm(Xa.mean(0) - Xb.mean(0)); pool = np.vstack([Xa, Xb]); na = len(Xa); null = []
    for _ in range(300):
        idx = rng.permutation(len(pool)); null.append(np.linalg.norm(pool[idx[:na]].mean(0) - pool[idx[na:]].mean(0)))
    rows.append({"paire": f"{a} vs {b}", "distance": d, "seuil_bruit_p95": np.percentile(null, 95)})
D = pd.DataFrame(rows).set_index("paire"); print(D.round(4))
fig, ax = plt.subplots(figsize=(8, 4)); D.plot.bar(ax=ax)
ax.set_title("Distance entre profils d'émotions vs seuil de bruit (95e percentile sous H0)")
save(fig, "limite8_ecarts_vs_bruit.png")

# L9 : annotation manuelle (CONFIDENTIEL : to_annotate.csv contient des discours)
tpath = os.path.join(OUT_DIR, "sample_texts.parquet")
if os.path.exists(tpath):
    pick = pd.concat([g.sample(min(len(g), 40), random_state=0) for _, g in S.groupby("source")])
    ann = pick[["uid", "source"]].merge(pd.read_parquet(tpath), on="uid")
    top3 = pick.set_index("uid")[LAB].apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:3]), axis=1)
    ann["pred_top3"] = ann["uid"].map(top3); ann["human_emotion"] = ""
    ann.to_csv(os.path.join(OUT_DIR, "to_annotate.csv"), index=False)
    print("Écrit : to_annotate.csv. Remplis 'human_emotion' avec une étiquette de la liste, ou 'no particular emotion'.")