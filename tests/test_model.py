import torch

from phoenix.train.config import ModelConfig, load_config
from phoenix.train.model import Transformer, apply_rope, param_count, rope_tables


def test_tiny_is_about_10m_params():
    cfg = load_config("configs/tiny.yaml")
    n = param_count(Transformer(cfg.model))
    assert 9e6 < n < 11e6


def test_forward_shapes_and_causality():
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=96,
        max_seq_len=16,
    )
    m = Transformer(cfg)
    m.init_weights(0)
    x = torch.randint(0, 128, (2, 16))
    out = m(x)
    assert out.shape == (2, 16, 128)
    # Changing a future token must not change earlier logits.
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 128
    torch.testing.assert_close(m(x2)[:, :10], out[:, :10])


def test_init_is_seeded():
    cfg = ModelConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, ffn_hidden=64, max_seq_len=8
    )
    a, b, c = Transformer(cfg), Transformer(cfg), Transformer(cfg)
    a.init_weights(1), b.init_weights(1), c.init_weights(2)
    for (_, pa), (_, pb), (_, pc) in zip(
        a.named_parameters(), b.named_parameters(), c.named_parameters(), strict=True
    ):
        assert torch.equal(pa, pb)
        if pa.ndim >= 2:
            assert not torch.equal(pa, pc)


def test_rope_preserves_norm_and_is_relative():
    cos, sin = rope_tables(8, 16, 10000.0)
    q = torch.randn(1, 1, 16, 8)
    rq = apply_rope(q, cos, sin)
    torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1))
    # <R_m q, R_n k> depends only on m - n.
    v = torch.randn(8)
    k = torch.randn(8)
    qs = apply_rope(v.expand(1, 1, 16, 8), cos, sin)[0, 0]
    ks = apply_rope(k.expand(1, 1, 16, 8), cos, sin)[0, 0]
    torch.testing.assert_close(qs[5] @ ks[3], qs[12] @ ks[10], rtol=1e-4, atol=1e-5)
