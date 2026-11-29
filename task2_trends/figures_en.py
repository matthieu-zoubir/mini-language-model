# Copyright (C) 2026 Hi!ckathon 2026 team.
# This program is free software: you can redistribute it and/or modify it under the terms
# of the GNU Lesser General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""
CLEAR VISUALISATIONS (ENGLISH) for the paper and the web page — one figure = one question.

Input: the folder produced by trend_models.py (tendances_modelisees.csv, part_commune.csv,
facteur_commun.csv). No heavy recomputation.

  fig_v1_dashboard.png          Q: which emotion rose / fell, in which parliament?
                                (change of the trend between start and end, in standard
                                deviations; ★ = clear change: 95 % bands do not overlap)
  fig_v2_common_vs_national.png Q: are emotional trends the same across countries?
                                (common share vs national share, per emotion)
  fig_v3_before_after.png       Q: how has the emotional landscape changed?
  fig_v4_common_trend.png       Q: does the shared dynamic react to major events?
  fig_v5_zoom_<emotion>.png     Q: readable focus on one emotion (countries + bands + events)
  fig_v6_by_parliament.png      Q: how do the emotions of EACH parliament evolve over time?
  fig_v7_country_<name>.png     same style as V4, one figure per parliament (+ fig_v7_all_countries.png)
  how_to_read_the_figures.txt   reading guide + automatic findings

Usage
-----
python tache2/figures_en.py --dir out_modeles --focus "Anger / indignation" --out out_figures_en
"""
import argparse
import re
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVENTS = {2008.7: "2008\ncrisis", 2015.0: "2015\nattacks", 2016.5: "Brexit",
          2020.2: "COVID", 2022.15: "Ukraine"}
PALETTE = {"assemblee": "#1f77b4", "senat": "#8c564b", "uk_commons": "#d62728",
           "us_congress": "#9467bd", "italia": "#ff7f0e"}
NAMES = {"assemblee": "French National Assembly", "senat": "French Senate",
         "uk_commons": "UK House of Commons", "us_congress": "US Congress", "italia": "Italian Parliament"}
EMO_EN = {"Colère / indignation": "Anger / indignation", "Peur / inquiétude": "Fear / worry",
          "Tristesse / déception": "Sadness / disappointment", "Enthousiasme / fierté": "Enthusiasm / pride",
          "Gratitude / apaisement": "Gratitude / calm", "Espoir": "Hope", "Nostalgie": "Nostalgia",
          "Confiance / assurance": "Confidence / assurance", "Doute / incertitude": "Doubt / uncertainty",
          "Solidarité / rassemblement": "Solidarity / unity", "Mépris / défiance": "Contempt / distrust",
          "Neutre / procédural": "Neutral / procedural"}


def nm(s):
    return NAMES.get(s, s)


def window_mean(d, col, years, first=True):
    """Mean of `col` over the first (or last) `years` years of the series."""
    d = d.sort_values("t")
    if first:
        m = d["t"] <= d["t"].min() + years
    else:
        m = d["t"] >= d["t"].max() - years
    return d.loc[m, col].mean(), d.loc[m]


def change_table(trd, years=3):
    """Trend change (end - start) in standard deviations of the observed series,
    and clear-change flag (non-overlapping 95 % bands)."""
    rows = []
    for (src, e), d in trd.groupby(["source", "emotion"]):
        sd = d["observe"].std() or 1.0
        a, da = window_mean(d, "tendance", years, True)
        b, db = window_mean(d, "tendance", years, False)
        net = False
        if d["bande_basse"].notna().any():
            lo_b, hi_b = db["bande_basse"].mean(), db["bande_haute"].mean()
            lo_a, hi_a = da["bande_basse"].mean(), da["bande_haute"].mean()
            if np.isfinite([lo_a, hi_a, lo_b, hi_b]).all():
                net = lo_b > hi_a or hi_b < lo_a
        else:   # simple model retained: require at least 0.5 standard deviation
            net = abs(b - a) / sd >= 0.5
        rows.append(dict(source=src, emotion=e, variation=(b - a) / sd, net=net,
                         debut=d["t"].min(), fin=d["t"].max()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out_modeles", help="dossier de sortie de trend_models.py")
    ap.add_argument("--focus", default="all", help='emotion for the zoom figure, or "all" (one zoom per emotion)')
    ap.add_argument("--years", type=int, default=3, help="number of start / end years compared")
    ap.add_argument("--out", default="out_figures_en")
    a = ap.parse_args()
    src_dir, out = Path(a.dir), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    trd = pd.read_csv(src_dir / "tendances_modelisees.csv")
    trd["emotion"] = trd["emotion"].map(lambda e: EMO_EN.get(e, e))
    emos = list(dict.fromkeys(trd["emotion"]))
    srcs = [s for s in PALETTE if s in set(trd["source"])] + \
           sorted(set(trd["source"]) - set(PALETTE))

    # ---------------- V1: trend dashboard
    ch = change_table(trd, a.years)
    V = ch.pivot(index="emotion", columns="source", values="variation").reindex(index=emos, columns=srcs)
    N = ch.pivot(index="emotion", columns="source", values="net").reindex(index=emos, columns=srcs)
    lim = max(0.5, np.nanpercentile(np.abs(V.values), 95))
    fig, ax = plt.subplots(figsize=(2 + 1.5 * len(srcs), 0.9 + 0.5 * len(emos)))
    ax.imshow(V.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V.values[i, j]
            if np.isfinite(v):
                arrow = "→" if abs(v) < 0.05 else ("↑" if v > 0 else "↓")
                star = " ★" if N.values[i, j] else ""
                ax.text(j, i, f"{arrow} {v:+.1f}{star}", ha="center", va="center", fontsize=8,
                        weight="bold" if N.values[i, j] else "normal",
                        color="white" if abs(v) > lim * .6 else "black")
    ax.set_xticks(range(len(srcs)), [nm(s) for s in srcs], rotation=20, ha="right")
    ax.set_yticks(range(len(emos)), emos, fontsize=8)
    ax.set_title("Dashboard: change of each emotion between the start and the end of the period\n"
                 "(in standard deviations; red = increase, blue = decrease; ★ = clear change, "
                 "beyond the uncertainty margin)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_v1_dashboard.png", dpi=200); plt.close(fig)
    ch.rename(columns={"variation": "change_sd", "net": "clear_change", "debut": "start",
                       "fin": "end"}).round(3).to_csv(out / "changes.csv", index=False)

    # ---------------- V2: common vs national
    pc_path = src_dir / "part_commune.csv"
    share = pd.read_csv(pc_path, index_col=0) if pc_path.exists() else pd.DataFrame()
    if not share.empty:
        share.index = [EMO_EN.get(e, e) for e in share.index]
        share = share.reindex(emos).dropna(how="all")
        mean = share.mean(axis=1).sort_values()
        fig, ax = plt.subplots(figsize=(8.5, 0.8 + 0.5 * len(mean)))
        y = np.arange(len(mean))
        ax.barh(y, mean.values * 100, color="#4c9a2a", label="COMMON share (shared across countries)")
        ax.barh(y, 100 - mean.values * 100, left=mean.values * 100, color="#d9d9d9",
                label="NATIONAL share (specific to each country)")
        for s in share.columns:
            ax.scatter(share.loc[mean.index, s] * 100, y, s=28, color=PALETTE.get(s, "k"),
                       edgecolor="white", zorder=3, label=nm(s))
        ax.axvline(50, color="k", lw=.6, ls=":")
        ax.set_yticks(y, mean.index, fontsize=8); ax.set_xlim(0, 100)
        ax.set_xlabel("% of each country's evolution explained by the common trend "
                      "(bar = average; dots = each country)")
        ax.set_title("Are emotional trends the same across countries?\n"
                     "Top: emotions with the most shared dynamics", fontsize=9)
        ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
        fig.tight_layout(); fig.savefig(out / "fig_v2_common_vs_national.png", dpi=200); plt.close(fig)

    # ---------------- V3: before / after (dumbbell)
    cols = 3; nr = int(np.ceil(len(emos) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(12, 2.0 * nr + .6), squeeze=False)
    for ax, e in zip(axes.flat, emos):
        for k, s in enumerate(srcs):
            d = trd[(trd.source == s) & (trd.emotion == e)]
            if d.empty:
                continue
            sd = d["observe"].std() or 1.0; mu = d["observe"].mean()
            b0, _ = window_mean(d, "tendance", a.years, True)
            b1, _ = window_mean(d, "tendance", a.years, False)
            b0, b1 = (b0 - mu) / sd, (b1 - mu) / sd
            c = PALETTE.get(s, "k")
            ax.plot([b0, b1], [k, k], color=c, lw=2, alpha=.6)
            ax.scatter([b0], [k], color="white", edgecolor=c, s=35, zorder=3)
            ax.scatter([b1], [k], color=c, s=35, zorder=3)
        ax.axvline(0, color="grey", lw=.5)
        ax.set_yticks(range(len(srcs)), [nm(s) for s in srcs], fontsize=6)
        ax.set_title(e, fontsize=8)
    for ax in list(axes.flat)[len(emos):]:
        ax.axis("off")
    fig.suptitle(f"Before → after: trend level over the first {a.years} years (○) "
                 f"and the last {a.years} years (●), in standard deviations", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_v3_before_after.png", dpi=200); plt.close(fig)

    # ---------------- V4: common trend + events
    fc_path = src_dir / "facteur_commun.csv"
    if fc_path.exists() and not share.empty:
        F = pd.read_csv(fc_path, index_col=0, parse_dates=True)
        F.columns = [EMO_EN.get(c, c) for c in F.columns]
        F = (F - F.mean()) / F.std()          # the factor has its own unit: standardise it
        top = share.mean(axis=1).sort_values(ascending=False).index[:4]
        tt = F.index.year + (F.index.dayofyear - 1) / 365.25
        fig, ax = plt.subplots(figsize=(10, 4))
        for e in top:
            if e in F:
                ax.plot(tt, F[e].rolling(4, center=True, min_periods=1).mean(), lw=2,
                        label=f"{e} ({share.loc[e].mean():.0%} common)")
        for x, lab in EVENTS.items():
            if tt.min() <= x <= tt.max():
                ax.axvline(x, color="k", lw=.6, ls=":")
                ax.text(x, ax.get_ylim()[1], lab, fontsize=7, ha="center", va="top")
        ax.axhline(0, color="grey", lw=.5)
        ax.set_ylabel("common trend (standard deviations)")
        ax.set_title("Trend shared by the parliaments, for the 4 most shared emotions", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        fig.tight_layout(); fig.savefig(out / "fig_v4_common_trend.png", dpi=200); plt.close(fig)

    # ---------------- V5: zoom on each emotion (data + trend + 95 % band, all parliaments)
    step = np.nanmedian(np.diff(np.sort(trd["t"].unique())))
    unit = "years" if step > 0.5 else "quarters"

    def zoom(ax, e, small=False):
        for s in srcs:
            d = trd[(trd.source == s) & (trd.emotion == e)].sort_values("t")
            if d.empty:
                continue
            c = PALETTE.get(s, None)
            ax.scatter(d["t"], d["observe"], s=6, color=c, alpha=.3)
            ax.plot(d["t"], d["tendance"], lw=1.8 if small else 2.2, color=c, label=nm(s))
            if d["bande_basse"].notna().any():
                ax.fill_between(d["t"], d["bande_basse"], d["bande_haute"], color=c, alpha=.15)
        lo, hi = np.nanpercentile(trd.loc[trd.emotion == e, "observe"], [1, 99])
        ax.set_ylim(lo - (hi - lo) * .1, hi + (hi - lo) * .25)
        for x, lab in EVENTS.items():
            ax.axvline(x, color="k", lw=.6, ls=":")
            if not small:
                ax.text(x, hi + (hi - lo) * .22, lab, fontsize=7, ha="center", va="top")

    def slug(e):
        t = unicodedata.normalize("NFKD", e).encode("ascii", "ignore").decode().lower()
        return re.sub(r"[^a-z]+", "_", t).strip("_")

    focus = emos if a.focus.lower() == "all" else [a.focus if a.focus in emos else emos[0]]
    for e in focus:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        zoom(ax, e)
        ax.set_ylabel(f"intensity of '{e}'"); ax.set_xlabel("year")
        ax.set_title(f"{e}: dots = observed {unit}; lines = modelled trend; "
                     "shaded areas = 95 % uncertainty", fontsize=9)
        ax.legend(fontsize=7, frameon=False, ncol=len(srcs), loc="lower center")
        fig.tight_layout(); fig.savefig(out / f"fig_v5_zoom_{slug(e)}.png", dpi=200); plt.close(fig)
    # all emotions on one page
    nc = 3; nr = int(np.ceil(len(emos) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(15, 3.3 * nr), squeeze=False)
    for ax, e in zip(axes.ravel(), emos):
        zoom(ax, e, small=True); ax.set_title(e, fontsize=10, weight="bold")
    for ax in axes.ravel()[len(emos):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(srcs), frameon=False, fontsize=9)
    fig.suptitle(f"Every emotion, every parliament: dots = observed {unit}; lines = modelled trend; "
                 "shaded = 95 % uncertainty; dotted = events", fontsize=11)
    fig.tight_layout(rect=(0, .03, 1, .97)); fig.savefig(out / "fig_v5_all_emotions.png", dpi=200)
    plt.close(fig)


    # ---------------- V6: evolution of the emotions, one panel per parliament
    EMO_COL = {"Anger / indignation": "#c0392b", "Fear / worry": "#8e44ad",
               "Sadness / disappointment": "#34495e", "Enthusiasm / pride": "#e67e22",
               "Gratitude / calm": "#27ae60", "Hope": "#f1c40f", "Nostalgia": "#a0522d",
               "Confidence / assurance": "#1f618d", "Doubt / uncertainty": "#7f8c8d",
               "Solidarity / unity": "#16a085", "Contempt / distrust": "#6c3483"}
    groups = {"Conflict": ["Anger / indignation", "Contempt / distrust", "Fear / worry"],
              "Assertiveness": ["Confidence / assurance", "Enthusiasm / pride", "Doubt / uncertainty"],
              "Softer emotions": ["Gratitude / calm", "Sadness / disappointment", "Nostalgia"],
              "Togetherness & future": ["Solidarity / unity", "Hope"]}
    fig, axes = plt.subplots(len(srcs), len(groups), figsize=(15, 2.4 * len(srcs) + .8),
                             sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(srcs):
        for j, (gname, gem) in enumerate(groups.items()):
            ax = axes[i, j]
            for e in gem:
                d = trd[(trd.source == s) & (trd.emotion == e)].sort_values("t")
                if d.empty:
                    continue
                z = (d["tendance"] - d["observe"].mean()) / (d["observe"].std() or 1)
                ax.plot(d["t"], z, lw=1.8, color=EMO_COL.get(e), label=e)
            ax.axhline(0, color="grey", lw=.5)
            for x in EVENTS:
                ax.axvline(x, color="k", lw=.4, ls=":")
            if i == 0:
                ax.set_title(gname, fontsize=10, weight="bold")
            if j == 0:
                ax.set_ylabel(nm(s), fontsize=8, weight="bold")
            if i == len(srcs) - 1:
                ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.suptitle("Evolution of emotional trends in each parliament (modelled trends, in standard "
                 "deviations of each series; dotted lines = major events)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_v6_by_parliament.png", dpi=200); plt.close(fig)


    # ---------------- V7: same style as V4, ONE FIGURE PER PARLIAMENT (+ one combined figure)
    def country_fig(ax, s, k_top=5):
        """Modelled trends of the k emotions that changed most in parliament s (z-scores)."""
        cs = ch[ch.source == s].assign(a=lambda d: d["variation"].abs()).sort_values("a", ascending=False)
        def flat(e):   # constant trend (model M0): nothing to show
            v = trd.loc[(trd.source == s) & (trd.emotion == e), "tendance"]
            return not (v.std() > 1e-9 * max(1.0, v.abs().mean()))
        top = [e for e in cs["emotion"] if not flat(e)][:k_top]
        styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
        for i, e in enumerate(top):
            d = trd[(trd.source == s) & (trd.emotion == e)].sort_values("t")
            z = (d["tendance"] - d["tendance"].mean()) / (d["tendance"].std() or 1)
            r = cs.set_index("emotion").loc[e]
            ax.plot(d["t"], z.rolling(4, center=True, min_periods=1).mean(), lw=2.2,
                    ls=styles[i % len(styles)], color=EMO_COL.get(e), label=f"{e} ({'↑' if r.variation > 0 else '↓'} "
                    f"{r.variation:+.1f} sd{' ★' if r.net else ''})")
        ax.axhline(0, color="grey", lw=.6)
        lo_, hi_ = ax.get_ylim()
        tmin, tmax = trd.loc[trd.source == s, "t"].min(), trd.loc[trd.source == s, "t"].max()
        for x, lab in EVENTS.items():
            if tmin <= x <= tmax:
                ax.axvline(x, color="k", lw=.6, ls=":")
                ax.text(x, hi_, lab, fontsize=7, ha="center", va="top")
        ax.set_ylabel("trend (standard deviations)")
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    for s in srcs:
        fig, ax = plt.subplots(figsize=(10, 4))
        country_fig(ax, s)
        ax.set_title(f"{nm(s)}: evolution of the 5 emotions that changed most "
                     "(modelled trends; ★ = clear change)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"fig_v7_country_{s}.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(len(srcs), 1, figsize=(10, 3.4 * len(srcs)), squeeze=False)
    for ax, s in zip(axes[:, 0], srcs):
        country_fig(ax, s)
        ax.set_title(nm(s), fontsize=10, weight="bold", loc="left")
    fig.suptitle("Evolution of the emotions that changed most, in each parliament", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig_v7_all_countries.png", dpi=200); plt.close(fig)

    # ---------------- reading guide + automatic findings
    L = ["HOW TO READ THE FIGURES", "",
         "V1 dashboard: each cell = change of the emotion in the parliament (end - start),",
         "   in standard deviations. ★ = clear change (beyond the uncertainty margin).",
         "V2 common vs national: long green bar = countries follow the same trend;",
         "   long grey bar = each country has its own dynamic.",
         "V3 before -> after: ○ = start, ● = end; towards the right = increase.",
         "V4 common trend: the shared dynamic, with major events as dotted lines.",
         "V5 zoom: raw data (dots), trend (line), uncertainty (shaded area).",
         "V6 by parliament: one row per parliament, emotions grouped by family; each line =",
         "   the modelled trend of one emotion over time (above 0 = above that parliament's average).",
         "V7 per country: same style as V4, for each parliament, the 5 emotions that changed most",
         "   (legend: direction, size of the change in sd, ★ = clear change).", "",
         "AUTOMATIC FINDINGS"]
    netc = ch[ch.net]
    for s in srcs:
        up = netc[(netc.source == s) & (netc.variation > 0)].sort_values("variation", ascending=False)
        dn = netc[(netc.source == s) & (netc.variation < 0)].sort_values("variation")
        L.append(f"- {nm(s)}: clear increase in {', '.join(up.emotion) or 'no emotion'}; "
                 f"clear decrease in {', '.join(dn.emotion) or 'no emotion'}.")
    for e in emos:
        d = ch[ch.emotion == e]
        signs = set(np.sign(d.loc[d.net, "variation"]))
        if len(d[d.net]) >= 2 and len(signs) == 1:
            L.append(f"- {e}: same direction ({'increase' if signs == {1.0} else 'decrease'}) in "
                     f"{len(d[d.net])} parliaments.")
        elif len(signs) == 2:
            L.append(f"- {e}: OPPOSITE directions across parliaments.")
    if not share.empty:
        m = share.mean(axis=1).sort_values(ascending=False)
        L.append(f"- Most shared emotion across countries: {m.index[0]} ({m.iloc[0]:.0%} common); "
                 f"most national: {m.index[-1]} ({m.iloc[-1]:.0%} common).")
    txt = "\n".join(L)
    (out / "how_to_read_the_figures.txt").write_text(txt, encoding="utf-8")
    print(txt + f"\n\nFigures in {out}/")


if __name__ == "__main__":
    main()