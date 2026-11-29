# Hi!ckathon #7 - Groupe 36
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU Lesser General Public License (LGPL) as published by the Free Software Foundation, version 3.
# This code was produced as part of the Hi!ckathon #7 organised by Hi! PARIS.
"""
Convert the colleague's yearly aggregates (pretrained emotion classifier, agg_chambre.csv)
into the series format read by trend_models.py, so that the SAME trend models
(constant / linear / piecewise / Kalman local linear trend + common factor) are applied.

python tache2/convert_collegue.py --agg resultats_publiables/agg_chambre.csv --kind raw --out out_series_collegue
python tache2/trend_models.py --series out_series_collegue/series_collegue.csv --freq Y --out out_modeles_collegue
python tache2/figures_en.py --dir out_modeles_collegue --focus "Hope / optimism" --out out_figures_collegue
"""
import argparse
from pathlib import Path

import pandas as pd

LABELS = {"trust": "Trust / confidence", "respect": "Respect / esteem", "hope": "Hope / optimism",
          "disappointment": "Disappointment / letdown", "gratitude": "Gratitude / thanks",
          "surprise": "Surprise / astonishment", "anticipation": "Anticipation / expectation",
          "irony": "Irony / sarcasm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", required=True, help="agg_chambre.csv (or agg_pays.csv)")
    ap.add_argument("--kind", default="raw", choices=["raw", "share"],
                    help="raw = mean probability per speech; share = part among emotions (neutral excluded)")
    ap.add_argument("--out", default="out_series_collegue")
    a = ap.parse_args()

    d = pd.read_csv(a.agg)
    key = "source" if "source" in d.columns else "country"
    s = pd.DataFrame({"source": d[key],
                      "periode": pd.to_datetime(d["year"].astype(int).astype(str) + "-07-01"),
                      "t": d["year"].astype(float) + 0.5, "n": d["n"]})
    for k, lab in LABELS.items():
        s[lab] = d[f"{a.kind}_{k}"]
    if a.kind == "raw":
        s["Neutral / procedural"] = d["p_neutral"]
    s = s.sort_values(["source", "t"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "series_collegue.csv", index=False)
    print(s.groupby("source")["t"].agg(["min", "max", "size"]))
    print(f"-> {out / 'series_collegue.csv'}")


if __name__ == "__main__":
    main()
