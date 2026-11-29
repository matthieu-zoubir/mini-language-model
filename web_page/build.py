# The present code is developed during a contest called "HI!CKATHON" organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi!PARIS Center.
# License: GNU LGPL v3.
"""Builds index.html (Task 2 web platform) from the aggregated results in data/.

Usage:  python3 build.py   ->  index.html (static, open in a browser or serve with GitHub Pages)"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOP = ["trust", "respect", "hope", "disappointment", "gratitude", "surprise", "anticipation", "irony"]
CHANCE = 1 / 22


def records(df: pd.DataFrame, key: str) -> dict:
    cols = ["year", "n", "p_neutral", "p_neutral_se"] + [f"{p}{e}{s}" for p in ("raw_", "share_", "z_")
                                                         for e in TOP for s in ("", "_se")]
    return {g: d.sort_values("year")[cols].round(5).to_dict(orient="list") for g, d in df.groupby(key)}


def summary(ch: pd.DataFrame) -> dict:
    w = lambda d, c: float(np.average(d[c], weights=d["n"]))
    by = {s: {"p_neutral": w(g, "p_neutral"), "n": int(g["n"].sum()),
              "years": [int(g.year.min()), int(g.year.max())],
              "share": {e: w(g, f"share_{e}") for e in TOP}} for s, g in ch.groupby("source")}
    return {"chambers": by, "raw": {e: w(ch, f"raw_{e}") for e in TOP},
            "p_neutral": w(ch, "p_neutral"), "n": int(ch["n"].sum()), "chance": CHANCE}


def main():
    ch = pd.read_csv(HERE / "data" / "agg_chambre.csv")
    co = pd.read_csv(HERE / "data" / "agg_pays.csv")
    data = {"chamber": records(ch, "source"), "country": records(co, "country"), "summary": summary(ch)}
    html = (HERE / "template.html").read_text().replace("/*__DATA__*/null", json.dumps(data))
    (HERE / "index.html").write_text(html)
    print(f"wrote index.html ({(HERE / 'index.html').stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
