# mini-language-model

A small multilingual **encoder-only Transformer built and trained from scratch**: our own byte-level BPE tokenizer, random initialisation, masked-language-model (MLM) pre-training on the unlabelled speeches, then valence / arousal regression scored with the **CCC**. Group 36, Hi!ckathon 2026.

Nothing pre-trained goes in: no BERT-like model, no GloVe initialisation, no external text.

## ⚠️ Contest rules this repo has to respect

| Rule | What it means here |
|---|---|
| No pre-trained model | Every weight starts random. The tokenizer is trained on our corpus. Keep it that way. |
| **No personal GPU (disqualifies the whole team)** | Train on the **HFactory GPU instance**. Colab only if the organisers confirm it is allowed. Not on a laptop or a lab GPU. |
| No LLM / API in the prediction chain, no AutoML | Inference = `finetuning/predict.py`, local code only. |
| Live check on Sunday: pre-processing + inference on 10 000 rows | `python -m finetuning.predict ... --nrows 10000` runs on CPU. Rehearse it. |
| Code under a free licence, with the contest header | LGPL v3 (`LICENSE`), header at the top of each `.py`. |
| Data stays private | `.gitignore` blocks `*.csv`, `*.bin`, `*.npy`, `*.pt`, `data/`, `checkpoints/`, `logs/`. Never `git add -f` data. |

## What the data actually looks like (checked on 28/11)

The first brief assumed long texts and a labelled set. In practice:

- **No `y_train`.** The organisers confirmed it is on purpose. The supervised stage (`finetuning/`) only runs once we have labels: see [Labels](#labels).
- **Short texts.** Median of 69 characters (« Très bien ! », « Order. »). A quarter of rows have 10 words or fewer. A 256-token window covers almost everything, so the main cost is padding, not truncation. This is why batches are grouped by length and sized by a **token budget** (see [Batching](#long-texts-and-batching)).
- `x_train_final.csv`: about 870 000 rows, sorted by parliament (`assemblee`, `senat`, `uk_commons`, `us_congress`), then by date. The text column is `clean_text`; `source` gives the parliament, which is our language proxy.
- **The train / test split is by exact text**: no test text appears in the train set. Our validation split does the same, and goes further by grouping near-duplicates (« Bravo ! » / « bravo !! ») on the same side.
- Predictions must be in [0, 1]. Submission columns: `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/check_environment.py          # real device, GPU name, memory, bf16, timing
python -m pytest -q                          # 34 tests, about 15 s on CPU, including a full end-to-end run
```

The end-to-end test (`tests/test_pipeline.py`) runs every script on a tiny set of hand-written sentences in a temporary folder. It checks the plumbing only: its numbers mean nothing.

## Pipeline

```bash
# 0. Which columns are there? (text / targets / GloVe and engineered features)
python scripts/prepare_data.py columns --input data/raw/x_train_final.csv

# 1. Audit + cleaned corpus. Streams the file; keeps the ORIGINAL text; drops missing, blank
#    and exact-duplicate texts. Writes column `text` plus id and source.
python scripts/audit_corpus.py --input data/raw/x_train_final.csv --text-column clean_text \
    --id-column id --group-column source --output data/processed/corpus_clean.csv

# 2. Tokenizer: byte-level BPE, 16 000 tokens, [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [MASK]=4
python -m tokenizer.train_tokenizer --input data/processed/corpus_clean.csv --text-column text --vocab-size 16000
python -m tokenizer.test_tokenizer --input data/processed/corpus_clean.csv --text-column text --group-column source

# 3. Tokenise once into binary files (uint16, memory-mapped), 1 % document-level validation
python scripts/prepare_data.py mlm --input data/processed/corpus_clean.csv --text-column text

# 4. MLM pre-training: smoke test, then the real run (resumable)
python -m pretraining.train_mlm --smoke-test
python -m pretraining.train_mlm --epochs 1 --max-minutes 150 --resume auto
python -m pretraining.evaluate_mlm --checkpoint checkpoints/mlm/best.pt

# 5. Labelled split (same split for every experiment), then regression A / B / C
python scripts/prepare_data.py labelled --input <labelled.csv> --text-column clean_text \
    --target-columns <valence_col> <arousal_col>
python -m finetuning.train_regression --mode features    --text-column clean_text --target-columns <v> <a> --feature-prefixes <prefix>
python -m finetuning.train_regression --mode transformer --text-column clean_text --target-columns <v> <a> --encoder checkpoints/mlm/encoder.pt
python -m finetuning.train_regression --mode fusion      --text-column clean_text --target-columns <v> <a> --encoder checkpoints/mlm/encoder.pt --feature-prefixes <prefix>

# 6. Submission (and the live 10 000-row check)
python -m finetuning.predict --checkpoint checkpoints/reg-fusion-mse_ccc/regressor_best.pt \
    --input data/raw/x_test_final.csv --output submission.csv --nrows 10000
```

On Colab or HFactory, `notebooks/colab_training.ipynb` chains steps 1 to 6. It keeps everything in a `WORK` folder (Drive or `~/my_work`), skips steps that are already done, and resumes training after a disconnection.

### Why `python -m tokenizer.train_tokenizer ...` produced no `tokenizer.json` at first

Neither `tokenizer/train_tokenizer.py` nor `data/processed/corpus_clean.csv` existed. Both are fixed now: the script exists, and it stops with a clear message if the corpus is missing. Build the corpus with step 1 first.

## Model

| | Value |
|---|---|
| Architecture | encoder-only, pre-LayerNorm, GELU, residuals, learned positions |
| Layers / hidden / heads / FFN | 4 / 192 / 3 / 576 |
| Vocabulary / max length / dropout | 16 000 / 256 / 0.1 |
| Parameters | **4.66 M** with the MLM decoder tied to the token embeddings (4.61 M encoder); 7.73 M untied (`--no-tie-embeddings`) |

All hyperparameters live in `config.py`. Every field is also a command-line flag (`--hidden-dim 256`, `--mask-prob 0.2`, ...). Padding is masked out of attention, and a test checks that adding `[PAD]` leaves real tokens unchanged. The MLM loss only projects the ~15 % selected positions onto the vocabulary, which gives the same loss for much less compute.

**MLM masking**: 15 % of eligible tokens are selected, never special tokens or padding. Of these, 80 % become `[MASK]`, 10 % a random token and 10 % stay unchanged. The loss is computed only on selected positions (`-100` elsewhere). Masks are redrawn at every batch. A sequence with no selected token gets one, because many speeches are 3 to 10 tokens long.

## Long texts and batching

- **Chunking.** A text is tokenised whole, then cut into `[CLS] … [SEP]` windows of 256 tokens with no overlap. If the last window is shorter than half a chunk, it is slid back to end the document with a full window. Nothing is truncated.
- **MLM sampling is per document.** One sample = one document per epoch. A long document gives a random 254-token window, a new one each epoch (`--chunks-per-long-doc` to draw more), so a few very long speeches cannot dominate.
- **Fine-tuning** keeps up to `--max-chunks 4` evenly spaced chunks per document. It takes a masked mean over tokens, then a mean (or `--chunk-pooling max`) over chunks.
- **Token-budget batches.** Samples are sorted by length inside shuffled pools, then batches are filled up to `max_tokens_per_batch` padded tokens. Short speeches therefore come in big batches and long ones in small batches, at the same memory. On CUDA, the budget is **probed** at full length on the actual GPU. Gradient accumulation then reaches `--target-tokens-per-step` (131 072 by default).
- Mixed precision: bf16 on Ampere and newer GPUs, fp16 with a grad scaler on older ones (T4), fp32 on MPS / CPU.

## Checkpoints and resuming

`checkpoints/<run>/last.pt` holds model, optimizer, scheduler, grad scaler, epoch, position inside the epoch, optimizer step, tokens seen, best validation loss and RNG states. The file is written atomically, so a disconnection during a save does not corrupt it. Batch order is a pure function of (seed, epoch), so `--resume auto` continues on the exact next batch. Other files:

- `best.pt`: the lowest validation loss;
- `encoder.pt`: encoder only, plus the model config and the tokenizer hash, for fine-tuning;
- `logs/<run>/train_log.jsonl`: train loss, validation loss / perplexity / accuracy, learning rate, tokens seen, tokens per second, GPU memory, minutes.

`--max-minutes` stops cleanly before a session limit. The tokenizer hash is checked at every stage: a model can never be fed with another tokenizer's ids.

## Labels

The regression needs targets, and the competition gives none. Options, to be decided as a team:

1. **Hand ratings** of training texts by us (another team does this). Ask the organisers whether it is allowed. No LLM-made labels: that would put an LLM in the chain.
2. **Pseudo-targets from the provided lexicon columns** (`nrc_V_mean`, `nrc_A_mean`, computed on an English translation we do not have), restricted to long speeches where they are reliable (`prepare_data.py labelled --min-words 20`). The encoder then learns, from the original-language text, a contextual version of the lexicon that also works on short texts. If you do this, **never also feed those columns as features**: `train_regression` refuses targets that are also features.
3. Either way, the final mean and scale are calibrated on the leaderboard, because CCC punishes a wrong mean or scale.

## Experiments (same validation split, CCC on the whole validation set)

| Run | Mode | Loss | Encoder | CCC valence | CCC arousal | Mean |
|---|---|---|---|---|---|---|
| A | features (GloVe + engineered) | mse_ccc | — | | | |
| B | transformer | mse_ccc | fine-tuned | | | |
| B' | transformer | mse_ccc | frozen | | | |
| C | fusion | mse_ccc | fine-tuned | | | |

Every run appends a row to `logs/experiments.tsv`. Losses: `--loss mse | ccc | mse_ccc` (`--ccc-weight`). CCC is noisy on small batches, so the score that counts is computed on the full validation set after each epoch. Training stops early after `--patience` epochs without a gain.

## Who does what (6 people)

| # | Area | Files |
|---|---|---|
| 1 | Data preparation, corpus audit | `scripts/audit_corpus.py`, `scripts/prepare_data.py` |
| 2 | Tokenizer, multilingual analysis | `tokenizer/` |
| 3 | Transformer architecture | `model/` |
| 4 | MLM dataset and masking | `pretraining/dataset.py`, `pretraining/masking.py` |
| 5 | GPU training, checkpoints | `pretraining/train_mlm.py`, `pretraining/checkpoint.py`, notebook |
| 6 | Regression, evaluation, experiments | `finetuning/` |

Work on a branch, open a pull request, and run `python -m pytest -q` before merging into `main`.

## Layout

```
config.py            all hyperparameters and paths
common.py            config <-> CLI, device and precision, CSV streaming, hashing
tokenizer/           train_tokenizer.py, load_tokenizer.py (encode, decode, chunk), test_tokenizer.py (report)
model/               embeddings, attention, transformer (encoder + MLM model), mlm_head, regression_head
pretraining/         dataset (binary corpus, sampler, collator), masking, train_mlm, evaluate_mlm, checkpoint
finetuning/          dataset, losses (CCC), train_regression, evaluate, predict
scripts/             audit_corpus, prepare_data, check_environment
notebooks/           colab_training.ipynb
tests/               tokenizer, model, masking, losses, end-to-end pipeline
data/ checkpoints/ logs/   local only (git-ignored)

```
## Task 2: are emotional trends the same across parliaments?

Pretrained models are allowed for Task 2. Two complementary parts:

1. **Emotion scores** (`top_8_emotions_finder.py`, `graphs_1_task_2.py`, `graphs_2_task_2.py`): a pretrained emotion classifier scores 300 sampled speeches per parliament and per year on 8 emotions (trust, respect, hope, disappointment, gratitude, surprise, anticipation, irony) plus neutral, then averages them per year (`agg_chambre.csv`, kept local).
2. **Trend models** (`task2_trends/`): for each parliament × emotion, four models compete (constant, linear, piecewise linear, structural time-series model smoothed with a Kalman filter, Harvey 1989), chosen by BIC and forecast error on the last years; a change is "clear" when it exceeds the 95 % band. Figures V1 (dashboard) and V7 (trends per parliament) are those of the White Book.

```bash
python task2_trends/convert_collegue.py --agg agg_chambre.csv --kind raw --out out_series_collegue
python task2_trends/trend_models.py --series out_series_collegue/series_collegue.csv --freq Y --min-points 8 --out out_modeles_collegue
python task2_trends/figures_en.py --dir out_modeles_collegue --out out_figures_collegue
```

Main finding: over the years two parliaments share, they mostly move in the same emotional direction (French chambers 9/9 emotions, UK Commons and French Senate 7/9); Italy is the exception (4/9).

## License

GNU LGPL v3, see `LICENSE`. *The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.*
