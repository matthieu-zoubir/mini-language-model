# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
import torch

from config import CLS_ID, IGNORE_INDEX, MASK_ID, NUM_SPECIAL, PAD_ID, SEP_ID
from pretraining.dataset import MLMCollator
from pretraining.masking import mask_tokens

VOCAB = 1000


def batch(rows=400, length=128, pad_from=100):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(NUM_SPECIAL, VOCAB, (rows, length), generator=g)
    ids[:, 0], ids[:, pad_from - 1] = CLS_ID, SEP_ID
    ids[:, pad_from:] = PAD_ID
    mask = (torch.arange(length) < pad_from).long().expand(rows, length).clone()
    return ids, mask


def test_never_masks_special_or_padding():
    ids, mask = batch()
    masked, labels = mask_tokens(ids, mask, VOCAB, generator=torch.Generator().manual_seed(1))
    selected = labels != IGNORE_INDEX
    assert not selected[ids < NUM_SPECIAL].any()
    assert not selected[mask == 0].any()
    assert torch.equal(masked[ids < NUM_SPECIAL], ids[ids < NUM_SPECIAL])  # specials untouched


def test_labels_and_rates():
    ids, mask = batch()
    masked, labels = mask_tokens(ids, mask, VOCAB, generator=torch.Generator().manual_seed(2))
    selected = labels != IGNORE_INDEX
    eligible = (mask == 1) & (ids >= NUM_SPECIAL)
    assert torch.equal(labels[selected], ids[selected])
    rate = selected.sum().item() / eligible.sum().item()
    assert abs(rate - 0.15) < 0.01
    n = selected.sum().item()
    as_mask = (masked[selected] == MASK_ID).sum().item() / n
    unchanged = (masked[selected] == ids[selected]).sum().item() / n
    assert abs(as_mask - 0.8) < 0.02
    assert abs(unchanged - 0.1) < 0.02  # (+ a few random draws that hit the same id)
    assert (masked[selected & (masked != MASK_ID)] >= NUM_SPECIAL).all()  # random ids are never special
    assert torch.equal(masked[~selected], ids[~selected])


def test_ensure_one_per_sequence():
    ids = torch.tensor([[CLS_ID, 50, SEP_ID, PAD_ID]] * 64)
    mask = torch.tensor([[1, 1, 1, 0]] * 64)
    _, labels = mask_tokens(ids, mask, VOCAB, generator=torch.Generator().manual_seed(3))
    assert ((labels != IGNORE_INDEX).sum(1) == 1).all()


def test_dynamic_masking_changes_between_calls():
    collate = MLMCollator(VOCAB, seed=0)
    samples = [torch.randint(NUM_SPECIAL, VOCAB, (50,)).tolist() for _ in range(8)]
    a, b = collate(samples), collate(samples)
    assert not torch.equal(a["labels"], b["labels"])
    assert a["attention_mask"].sum() == a["n_tokens"] == 400
