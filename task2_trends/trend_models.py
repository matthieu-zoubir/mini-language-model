# Copyright (C) 2026 Hi!ckathon 2026 team.
# This program is free software: you can redistribute it and/or modify it under the terms
# of the GNU Lesser General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""
MODÉLISER LE MIEUX LES TENDANCES ÉMOTIONNELLES — comparaison de modèles + tendance commune.

Entrée : series_intensite.csv produit par emotion_timeseries.py (rien n'est relu des discours).

1. Pour chaque parlement × émotion, 4 modèles de tendance sont COMPARÉS :
     M0  niveau constant                       (pas de tendance)
     M1  tendance linéaire                     (droite)
     M2  tendance linéaire par morceaux        (droite avec 1 à 2 ruptures)
     M3  MODÈLE STRUCTUREL (composantes inobservées, Harvey 1989) : niveau + pente qui
         évoluent dans le temps (« local linear trend »), + saisonnalité si trimestriel,
         estimé par filtre / lisseur de Kalman. Gère les trous, donne une bande d'incertitude.
   Choix du meilleur : (a) BIC (ajustement pénalisé par la complexité) et (b) validation
   temporelle : on cache les 20 % de périodes les plus récentes, on prévoit, on mesure l'erreur.
   On garde la tendance du modèle retenu, avec sa direction RÉCENTE (pente sur la fin de série).

2. MODÈLE À FACTEURS DYNAMIQUES (Stock & Watson) par émotion : les séries des pays sont
   modélisées ENSEMBLE = 1 tendance commune + une part propre à chaque pays.
   Part de l'évolution de chaque pays expliquée par la tendance commune (R²) :
   élevée = le pays suit la dynamique commune ; faible = dynamique nationale.

Sorties (dans --out)
  choix_modeles.csv            BIC, erreur de prévision, modèle retenu, pour chaque série
  tendances_modelisees.csv     tendance retenue + bande à 95 % (modèle structurel), période par période
  fig_tm1_tendances.png        tendance modélisée de chaque émotion, pays superposés, bandes 95 %
  fig_tm2_meilleur_modele.png  quel modèle décrit le mieux chaque série
  facteur_commun.csv / part_commune.csv / fig_tm3_part_commune.png / fig_tm4_facteurs.png
  resume_modeles_tendance.txt

Usage
-----
python tache2/trend_models.py --series out_series/series_intensite.csv --freq Q --out out_modeles
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
MODELS = ["M0 constant", "M1 linéaire", "M2 linéaire par morceaux", "M3 structurel (Kalman)"]


# ---------------------------------------------------------------------------
def ols_fit(t, y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid


def bic(resid, k):
    n = len(resid); s2 = max(np.mean(resid ** 2), 1e-12)
    return n * np.log(s2) + k * np.log(n)


def piecewise_design(t, knots):
    return np.column_stack([np.ones_like(t), t] + [np.clip(t - k, 0, None) for k in knots])


def best_knots(t, y, max_k=2, min_seg=6):
    """Ruptures de pente choisies par BIC (recherche gloutonne)."""
    knots, best_b = [], bic(ols_fit(t, y, piecewise_design(t, []))[1], 2)
    cand = t[min_seg:-min_seg] if len(t) > 2 * min_seg else []
    for _ in range(max_k):
        trial = None
        for c in cand:
            if any(abs(c - k) < (t[1] - t[0]) * min_seg for k in knots):
                continue
            ks = sorted(knots + [c])
            b = bic(ols_fit(t, y, piecewise_design(t, ks))[1], 2 + len(ks) + len(ks))
            if trial is None or b < trial[0]:
                trial = (b, ks)
        if trial is None or trial[0] >= best_b - 2:
            break
        best_b, knots = trial
    return knots


def fit_structural(y, seasonal):
    """Modèle à composantes inobservées : niveau + pente stochastiques (+ saisonnalité)."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    kw = dict(level="local linear trend")
    if seasonal and seasonal > 1 and np.isfinite(y).sum() >= 3 * seasonal:
        kw.update(freq_seasonal=[{"period": seasonal, "harmonics": 1}])
    mod = UnobservedComponents(y, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.fit(disp=False, maxiter=200)


def forecast_errors(t, y, seasonal, holdout=0.2):
    """Erreur (RMSE) de chaque modèle sur les dernières périodes cachées."""
    n = len(y); h = max(2, int(round(n * holdout)))
    tr, te = slice(0, n - h), slice(n - h, n)
    tt, yy = t[tr], y[tr]
    out = {}
    out[MODELS[0]] = np.sqrt(np.mean((y[te] - yy.mean()) ** 2))
    b1, _ = ols_fit(tt, yy, np.column_stack([np.ones_like(tt), tt]))
    out[MODELS[1]] = np.sqrt(np.mean((y[te] - (b1[0] + b1[1] * t[te])) ** 2))
    ks = best_knots(tt, yy)
    b2, _ = ols_fit(tt, yy, piecewise_design(tt, ks))
    # au-delà du dernier point : prolongement de la dernière pente
    out[MODELS[2]] = np.sqrt(np.mean((y[te] - piecewise_design(t[te], ks) @ b2) ** 2))
    try:
        r = fit_structural(yy, seasonal)
        out[MODELS[3]] = np.sqrt(np.mean((y[te] - r.forecast(h)) ** 2))
    except Exception:
        out[MODELS[3]] = np.nan
    return out


def model_one_series(t, y, seasonal):
    """Ajuste les 4 modèles, renvoie critères + tendance de chacun."""
    res, trends = {}, {}
    res[MODELS[0]] = bic(y - y.mean(), 1); trends[MODELS[0]] = np.full_like(y, y.mean())
    X1 = np.column_stack([np.ones_like(t), t]); b1, r1 = ols_fit(t, y, X1)
    res[MODELS[1]] = bic(r1, 2); trends[MODELS[1]] = X1 @ b1
    ks = best_knots(t, y); X2 = piecewise_design(t, ks); b2, r2 = ols_fit(t, y, X2)
    res[MODELS[2]] = bic(r2, 2 + 2 * len(ks)); trends[MODELS[2]] = X2 @ b2
    band = None
    try:
        r = fit_structural(y, seasonal)
        lvl = r.level["smoothed"]; sd = np.sqrt(np.maximum(r.level["smoothed_cov"], 0))
        trends[MODELS[3]] = lvl
        burn = max(4, 2 * (seasonal or 1) + 2)       # initialisation diffuse du filtre
        sd = sd.astype(float).copy(); sd[:burn] = np.nan
        band = (lvl - 1.96 * sd, lvl + 1.96 * sd)
        # BIC comparable : même base (erreur résiduelle sur la tendance + saison), k = nb paramètres
        fitted = r.fittedvalues if len(r.fittedvalues) == len(y) else lvl
        res[MODELS[3]] = bic(y - fitted, len(r.params) + 2)
    except Exception:
        res[MODELS[3]] = np.inf; trends[MODELS[3]] = trends[MODELS[1]]
    return res, trends, band, ks


def recent_direction(t, trend, frac=0.25):
    """Pente de la tendance sur le dernier quart de la série (par décennie)."""
    k = max(3, int(len(t) * frac))
    s = np.polyfit(t[-k:], trend[-k:], 1)[0] * 10
    return s


# ---------------------------------------------------------------------------
def dynamic_factor(ts, e, srcs):
    """1 facteur commun (AR(1)) pour les séries d'une émotion ; gère les trous (Kalman)."""
    from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
    W = ts.pivot_table(index="periode", columns="source", values=e).sort_index()
    W = W[[s for s in srcs if s in W.columns]]
    W = W[W.notna().sum(axis=1) >= 2]               # au moins 2 pays présents
    Z = (W - W.mean()) / W.std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = DynamicFactor(Z, k_factors=1, factor_order=1)
        try:
            r = mod.fit(disp=False, maxiter=300)
        except ValueError:
            # no period where ALL parliaments are observed (default PCA start fails):
            # start values from the gap-filled panel, then fit on the real panel with gaps
            sp = DynamicFactor(Z.fillna(0), k_factors=1, factor_order=1).start_params
            r = mod.fit(start_params=sp, disp=False, maxiter=300)
    f = pd.Series(r.factors.smoothed[0], index=Z.index)
    share = {}
    for s in Z.columns:
        m = Z[s].notna()
        share[s] = np.corrcoef(Z[s][m], f[m])[0, 1] ** 2 if m.sum() > 5 else np.nan
    # sens du facteur : orienté pour corréler positivement avec la moyenne des pays
    if np.nanmean([np.corrcoef(Z[s][Z[s].notna()], f[Z[s].notna()])[0, 1] for s in Z.columns]) < 0:
        f = -f
    return f, share


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, help="series_intensite.csv (emotion_timeseries.py)")
    ap.add_argument("--freq", default="Q", choices=["M", "Q", "Y"])
    ap.add_argument("--min-points", dest="min_points", type=int, default=16)
    ap.add_argument("--out", default="out_modeles")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seasonal = {"M": 12, "Q": 4, "Y": 0}[a.freq]

    ts = pd.read_csv(a.series, parse_dates=["periode"])
    emos = [c for c in ts.columns if " / " in c and not c.startswith("part_")] + \
           [c for c in ts.columns if c in ("Espoir", "Nostalgie")]
    emos = list(dict.fromkeys(emos))
    srcs = sorted(ts["source"].unique())
    print(f"{len(srcs)} parlements × {len(emos)} émotions ; {len(ts)} points")

    # 1. comparaison des modèles, série par série
    rows, trend_rows = [], []
    for src in srcs:
        g = ts[ts.source == src].sort_values("t")
        t = g["t"].to_numpy(float); per = g["periode"].to_numpy()
        for e in emos:
            y = g[e].to_numpy(float)
            if np.isfinite(y).sum() < a.min_points:
                continue
            crit, trends, band, ks = model_one_series(t, y, seasonal)
            err = forecast_errors(t, y, seasonal)
            best_bic = min(crit, key=crit.get)
            best_cv = min((m for m in err if np.isfinite(err[m])), key=err.get)
            chosen = MODELS[3] if MODELS[3] in (best_bic, best_cv) else best_cv
            tr = trends[chosen]
            rows.append(dict(source=src, emotion=e, n=len(y),
                             **{f"BIC {m}": crit[m] for m in MODELS},
                             **{f"erreur prévision {m}": err[m] for m in MODELS},
                             meilleur_BIC=best_bic, meilleur_prevision=best_cv, modele_retenu=chosen,
                             ruptures_de_pente=";".join(f"{k:.1f}" for k in ks),
                             variation_totale=tr[-1] - tr[0],
                             pente_recente_par_decennie=recent_direction(t, tr)))
            lo, hi = band if (band is not None and chosen == MODELS[3]) else (tr * np.nan, tr * np.nan)
            trend_rows += [dict(source=src, emotion=e, periode=p, t=ti, observe=yi, tendance=tri,
                                bande_basse=l, bande_haute=h)
                           for p, ti, yi, tri, l, h in zip(per, t, y, tr, lo, hi)]
    sel = pd.DataFrame(rows); trd = pd.DataFrame(trend_rows)
    sel.round(4).to_csv(out / "choix_modeles.csv", index=False)
    trd.round(5).to_csv(out / "tendances_modelisees.csv", index=False)

    # 2. facteur dynamique commun par émotion
    fac, shares = {}, []
    for e in emos:
        try:
            f, sh = dynamic_factor(ts, e, srcs)
            fac[e] = f; shares.append({"emotion": e, **sh})
        except Exception as ex:
            print(f"  facteur commun impossible pour {e} : {ex}")
    share = pd.DataFrame(shares).set_index("emotion") if shares else pd.DataFrame()
    if fac:
        fac = {e: (f - f.mean()) / f.std() for e, f in fac.items()}   # en écarts-types
        pd.DataFrame(fac).to_csv(out / "facteur_commun.csv")
    share.round(3).to_csv(out / "part_commune.csv")

    # ------------------------------------------------------------- figures
    cols = 3; nr = int(np.ceil(len(emos) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(13, 2.7 * nr), sharex=True, squeeze=False)
    for ax, e in zip(axes.flat, emos):
        for src in srcs:
            d = trd[(trd.source == src) & (trd.emotion == e)]
            if d.empty:
                continue
            ln, = ax.plot(d["t"], d["tendance"], lw=1.6, label=src)
            if d["bande_basse"].notna().any():
                ax.fill_between(d["t"], d["bande_basse"], d["bande_haute"], color=ln.get_color(), alpha=.15)
        ax.axhline(0, color="grey", lw=.5); ax.set_title(e, fontsize=9)
        dd = trd[trd.emotion == e]["tendance"].dropna()
        if len(dd):
            lo_, hi_ = np.percentile(dd, [1, 99]); pad = (hi_ - lo_) * 0.4 + 1e-3
            ax.set_ylim(lo_ - pad, hi_ + pad)
    for ax in list(axes.flat)[len(emos):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Tendance modélisée (meilleur modèle par série ; bandes = intervalle à 95 % du "
                 "modèle structurel)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_tm1_tendances.png", dpi=200); plt.close(fig)

    if not sel.empty:
        M = sel.pivot(index="emotion", columns="source", values="modele_retenu").reindex(emos)
        code = {m: i for i, m in enumerate(MODELS)}
        fig, ax = plt.subplots(figsize=(1.8 + 1.6 * M.shape[1], 0.8 + 0.45 * M.shape[0]))
        ax.imshow(M.map(lambda v: code.get(v, np.nan)).values.astype(float), cmap="Set2",
                  vmin=0, vmax=len(MODELS) - 1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, str(v).split(" ")[0] if isinstance(v, str) else "", ha="center",
                        va="center", fontsize=8)
        ax.set_xticks(range(M.shape[1]), M.columns, rotation=20, ha="right")
        ax.set_yticks(range(M.shape[0]), M.index, fontsize=8)
        ax.set_title("Modèle qui décrit le mieux chaque série\n" + " ; ".join(MODELS), fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_tm2_meilleur_modele.png", dpi=200); plt.close(fig)

    if not share.empty:
        fig, ax = plt.subplots(figsize=(1.8 + 1.4 * share.shape[1], 0.8 + 0.45 * share.shape[0]))
        ax.imshow(share.values.astype(float), cmap="Greens", vmin=0, vmax=1, aspect="auto")
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                v = share.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{100 * v:.0f} %", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(share.shape[1]), share.columns, rotation=20, ha="right")
        ax.set_yticks(range(share.shape[0]), share.index, fontsize=8)
        ax.set_title("Part de l'évolution de chaque pays expliquée par la tendance COMMUNE\n"
                     "(modèle à facteurs dynamiques ; élevé = suit la dynamique commune)", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_tm3_part_commune.png", dpi=200); plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        for e, f in fac.items():
            ax.plot(f.index, f.rolling(4, center=True, min_periods=1).mean(), lw=1.3, label=e)
        ax.axhline(0, color="grey", lw=.5)
        ax.set_ylabel("tendance commune (écarts-types)")
        ax.legend(fontsize=6, frameon=False, ncol=3)
        ax.set_title("Tendance commune aux parlements, par émotion (facteur dynamique)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "fig_tm4_facteurs.png", dpi=200); plt.close(fig)

    # ------------------------------------------------------------- résumé
    L = ["MODÉLISATION DES TENDANCES", ""]
    if not sel.empty:
        L.append("1. Modèle retenu (sur %d séries) :" % len(sel))
        for m, c in sel["modele_retenu"].value_counts().items():
            L.append(f"   - {m} : {c} séries")
        cv = sel[[f"erreur prévision {m}" for m in MODELS]].mean()
        L.append("   Erreur de prévision moyenne (plus bas = mieux) : "
                 + " ; ".join(f"{m.split(' ')[0]} {v:.4f}" for m, v in zip(MODELS, cv)))
        L += ["", "2. Direction récente de la tendance (pente du dernier quart, par décennie) :"]
        for e in emos:
            d = sel[sel.emotion == e].set_index("source")["pente_recente_par_decennie"]
            L.append(f"   - {e} : " + ", ".join(f"{s} {'↑' if v > 0.02 else '↓' if v < -0.02 else '→'}"
                                                 f"({v:+.3f})" for s, v in d.items()))
    if not share.empty:
        L += ["", "3. Part de l'évolution expliquée par la tendance COMMUNE aux pays :"]
        for e, r in share.iterrows():
            L.append(f"   - {e} : moyenne {np.nanmean(r.values):.0%} — "
                     + ", ".join(f"{s} {v:.0%}" for s, v in r.items() if np.isfinite(v)))
        L.append("   (proche de 100 % : les pays suivent la même tendance ; proche de 0 : tendances propres)")
    txt = "\n".join(L)
    (out / "resume_modeles_tendance.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt + f"\n\nRésultats dans {out}/")


if __name__ == "__main__":
    main()
