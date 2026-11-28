# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""BERT dynamic masking: 15 % of eligible tokens selected; of those 80 % [MASK], 10 % random, 10 % kept.

Eligible = real (non-padding) and not a special token. Labels hold the original id at
selected positions and IGNORE_INDEX (-100) everywhere else, so the loss sees only them.
"""

import torch

from config import IGNORE_INDEX, MASK_ID, NUM_SPECIAL


def mask_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    vocab_size: int,
    mask_prob: float = 0.15,
    mask_token_ratio: float = 0.8,
    random_token_ratio: float = 0.1,
    generator: torch.Generator = None,
    ensure_one: bool = True,
):
    """Return (masked_input_ids, labels). Inputs are not modified.

    `ensure_one`: a sequence with eligible tokens but none drawn gets one selected at
    random. Most speeches here are a few tokens long; without this many would add no
    training signal at all.
    """
    if mask_token_ratio + random_token_ratio > 1:
        raise ValueError("mask_token_ratio + random_token_ratio must be <= 1")
    # Special tokens are exactly ids 0..NUM_SPECIAL-1 (checked when the tokenizer is loaded).
    eligible = attention_mask.bool() & (input_ids >= NUM_SPECIAL)
    selected = (torch.rand(input_ids.shape, generator=generator) < mask_prob) & eligible
    if ensure_one:
        missing = eligible.any(dim=1) & ~selected.any(dim=1)
        if missing.any():
            scores = torch.rand(input_ids.shape, generator=generator).masked_fill(~eligible, -1.0)
            rows = missing.nonzero(as_tuple=True)[0]
            selected[rows, scores[rows].argmax(dim=1)] = True

    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[selected] = input_ids[selected]

    action = torch.rand(input_ids.shape, generator=generator)
    to_mask = selected & (action < mask_token_ratio)
    to_random = selected & (action >= mask_token_ratio) & (action < mask_token_ratio + random_token_ratio)
    random_ids = torch.randint(NUM_SPECIAL, vocab_size, input_ids.shape, generator=generator, dtype=input_ids.dtype)

    masked = input_ids.clone()
    masked[to_mask] = MASK_ID
    masked[to_random] = random_ids[to_random]
    return masked, labels
