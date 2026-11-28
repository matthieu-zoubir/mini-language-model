# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
import pytest
import torch

from config import IGNORE_INDEX, PAD_ID, FinetuneConfig, ModelConfig
from model.attention import MultiHeadSelfAttention
from model.regression_head import DocumentRegressor, pool_chunks
from model.transformer import MaskedLanguageModel, TransformerEncoder, count_parameters

SMALL = ModelConfig(vocab_size=300, max_seq_len=32, hidden_dim=24, num_layers=2, num_heads=3, ffn_dim=48)


def test_default_size_and_tying():
    model = MaskedLanguageModel(ModelConfig())
    n = count_parameters(model)
    assert 4_000_000 < n < 8_000_000, n  # 4.66 M with tied embeddings
    assert model.mlm_head.decoder.weight is model.encoder.embeddings.token.weight
    assert torch.all(model.encoder.embeddings.token.weight[PAD_ID] == 0)


def test_shapes():
    enc = TransformerEncoder(SMALL)
    ids = torch.randint(5, 300, (3, 17))
    assert enc(ids).shape == (3, 17, 24)
    with pytest.raises(ValueError):
        enc(torch.randint(5, 300, (1, 33)))


def test_padding_does_not_change_real_tokens():
    torch.manual_seed(0)
    enc = TransformerEncoder(SMALL).eval()
    ids = torch.randint(5, 300, (2, 10))
    padded = torch.cat([ids, torch.full((2, 6), PAD_ID)], dim=1)
    mask = torch.cat([torch.ones(2, 10), torch.zeros(2, 6)], dim=1).long()
    a = enc(ids, torch.ones_like(ids))
    b = enc(padded, mask)[:, :10]
    assert torch.allclose(a, b, atol=1e-5)


def test_fused_and_explicit_attention_agree():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(24, 3, 0.0, 0.0).eval()
    x = torch.randn(2, 9, 24)
    mask = torch.ones(2, 9, dtype=torch.long)
    mask[1, 6:] = 0
    fused, _ = attn(x, mask)
    explicit, weights = attn(x, mask, return_weights=True)
    assert torch.allclose(fused, explicit, atol=1e-5)
    assert torch.all(weights[1, :, :, 6:] == 0)  # padding keys get zero weight


def test_mlm_loss_only_on_selected_positions():
    torch.manual_seed(0)
    model = MaskedLanguageModel(SMALL).eval()  # no dropout: both passes must match
    ids = torch.randint(5, 300, (2, 12))
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[0, 3], labels[1, 7] = ids[0, 3], ids[1, 7]
    out = model(ids, torch.ones_like(ids), labels)
    assert out["n_masked"] == 2 and out["logits"].shape == (2, 300)
    full = model.mlm_head(model.encoder(ids))
    ref = torch.nn.functional.cross_entropy(full[labels != IGNORE_INDEX], labels[labels != IGNORE_INDEX])
    assert torch.allclose(out["loss"], ref, atol=1e-5)
    out["loss"].backward()


def test_pool_chunks_mean_and_max():
    vecs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0]])
    doc = torch.tensor([0, 0, 1])
    assert torch.allclose(pool_chunks(vecs, doc, 2, "mean"), torch.tensor([[2.0, 3.0], [10.0, 0.0]]))
    assert torch.allclose(pool_chunks(vecs, doc, 2, "max"), torch.tensor([[3.0, 4.0], [10.0, 0.0]]))


@pytest.mark.parametrize("mode", ["features", "transformer", "fusion"])
def test_regressor_modes(mode):
    enc = TransformerEncoder(SMALL)
    model = DocumentRegressor(enc, 5, 2, FinetuneConfig(mode=mode, output_activation="sigmoid"))
    ids = torch.randint(5, 300, (3, 8))
    out = model(ids, torch.ones_like(ids), torch.tensor([0, 0, 1]), torch.randn(2, 5), 2)
    assert out.shape == (2, 2) and torch.all((out > 0) & (out < 1))


def test_frozen_encoder_gets_no_gradient():
    enc = TransformerEncoder(SMALL)
    model = DocumentRegressor(enc, 0, 2, FinetuneConfig(mode="transformer", freeze_encoder=True)).train()
    assert not enc.training
    ids = torch.randint(5, 300, (2, 8))
    model(ids, torch.ones_like(ids), torch.tensor([0, 1]), None, 2).sum().backward()
    assert all(p.grad is None for p in enc.parameters())
    assert all(p.grad is not None for p in model.head.parameters())
