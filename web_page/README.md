# Task 2 web page — Do emotional trends move the same way across countries?

*The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.* License: GNU LGPL v3.

The web platform for Task 2 (Group 36). It is a single static page in three parts:
1. How we chose the emotions.
2. The trends.
3. Interpretation and real-world use.

## Open it

Open `index.html` in a browser. It needs an internet connection for Plotly and the fonts (CDN). To put it online, enable **GitHub Pages** on the repository: Settings → Pages → Branch `main`, folder `/ (root)`. The page is then served at `https://<owner>.github.io/mini-language-model/web_page/`.

## Rebuild it

`index.html` is generated. Edit `template.html`, then run:

```bash
python3 build.py      # reads data/agg_chambre.csv and data/agg_pays.csv, writes index.html
```

## Files

| File | Role |
|---|---|
| `index.html` | the page (generated, self-contained data) |
| `template.html` | layout, text and charts; the data are injected at `/*__DATA__*/null` |
| `build.py` | builds `index.html` from the aggregates |
| `data/agg_chambre.csv`, `data/agg_pays.csv` | aggregated results of `graphs_1_task_2.py` (means and standard errors per chamber or country and year; no text) |

All figures are computed in the browser from these aggregates. The agreement scores (9/9, 7/9) are trend signs of z over the years two chambers share. The "× more different" values are distances between average eight-emotion profiles.
