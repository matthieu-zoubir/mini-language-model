# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Single source of truth for hyperparameters and paths.

Every field below becomes a command-line flag of the scripts that use it
(see `common.add_config_args`): `hidden_dim` -> `--hidden-dim 256`.
Change a default here, never inside the training code.
"""

from dataclasses import dataclass
from typing import Optional

# Special tokens: their position in this tuple IS their id. `tokenizer/load_tokenizer.py`
# refuses any tokenizer file whose ids differ.
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
PAD_ID, UNK_ID, CLS_ID, SEP_ID, MASK_ID = 0, 1, 2, 3, 4
NUM_SPECIAL = len(SPECIAL_TOKENS)
IGNORE_INDEX = -100  # label value ignored by the cross-entropy

# Column names of the competition template (y_test_zero.csv).
SUBMISSION_ID_COLUMN = "id"
SUBMISSION_COLUMNS = ("valence_chunks_weighted_mean", "arousal_chunks_weighted_mean")


@dataclass
class PathsConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    clean_corpus: str = "data/processed/corpus_clean.csv"
    mlm_data_dir: str = "data/processed/mlm"
    labelled_dir: str = "data/processed/labelled"
    tokenizer_file: str = "tokenizer/tokenizer.json"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class TokenizerConfig:
    vocab_size: int = 16_000
    min_frequency: int = 2
    max_texts: Optional[int] = None  # cap for a quick first tokenizer; None = whole corpus
    chunk_rows: int = 20_000  # CSV rows read at a time (streaming)


@dataclass
class ModelConfig:
    vocab_size: int = 16_000  # overwritten by the real tokenizer size at training time
    max_seq_len: int = 256
    hidden_dim: int = 192
    num_layers: int = 4
    num_heads: int = 3
    ffn_dim: int = 576
    dropout: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    tie_embeddings: bool = True  # MLM decoder shares the token embedding matrix
    pad_token_id: int = PAD_ID


@dataclass
class MLMConfig:
    mask_prob: float = 0.15
    mask_token_ratio: float = 0.8  # of selected tokens -> [MASK]
    random_token_ratio: float = 0.1  # -> random token; the remaining 10 % stay unchanged
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-6
    warmup_ratio: float = 0.10
    lr_schedule: str = "linear"  # linear | cosine
    grad_clip: float = 1.0
    epochs: int = 1
    max_steps: Optional[int] = None  # optimizer steps; stops before `epochs` if reached
    max_minutes: Optional[float] = None  # save and stop cleanly before a session limit
    max_tokens_per_batch: Optional[int] = None  # padded tokens per micro-batch; None = probe GPU memory
    target_tokens_per_step: int = 131_072  # tokens per optimizer step, reached by gradient accumulation
    max_batch_size: int = 1024  # sequences per micro-batch, whatever their length
    length_group_size: int = 64  # batches per length-sorted pool (less padding)
    chunks_per_long_doc: int = 1  # random windows drawn per long document per epoch
    mixed_precision: str = "auto"  # auto | bf16 | fp16 | off (auto = bf16/fp16 on CUDA only)
    val_fraction: float = 0.01  # used by scripts/prepare_data.py mlm
    subset: Optional[int] = None  # train on the first N documents only (pipeline check)
    eval_every: int = 1_000
    eval_batches: int = 200
    log_every: int = 50
    save_every: int = 500
    num_workers: int = 2
    seed: int = 42


@dataclass
class FinetuneConfig:
    mode: str = "transformer"  # features | transformer | fusion
    max_chunks: int = 4  # chunks kept per document (evenly spaced if more)
    token_pooling: str = "mean"  # mean | cls
    chunk_pooling: str = "mean"  # mean | max
    head_hidden_dim: int = 256
    head_dropout: float = 0.1
    output_activation: str = "none"  # none | sigmoid (predictions are clipped to [0, 1] anyway)
    loss: str = "mse_ccc"  # mse | ccc | mse_ccc
    ccc_weight: float = 0.5  # weight of (1 - CCC) in mse_ccc
    freeze_encoder: bool = False
    encoder_lr: float = 5e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 5
    batch_size: int = 64
    eval_batch_size: int = 256
    grad_clip: float = 1.0
    patience: int = 2  # epochs without a better validation CCC before stopping
    mixed_precision: str = "auto"
    seed: int = 42
