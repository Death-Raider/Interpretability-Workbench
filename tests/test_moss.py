"""MOSS-Image transformer (core/moss.py): a tiny random model on the CPU, no files.
Run:  .venv\\Scripts\\python -m pytest tests/test_moss.py -q
"""
import pytest
import torch

from intr_wrkbnch.core import moss

CFG = moss.MossConfig(dim=64, ffn_dim=96, head_dim=16, layers=3, text_dim=40, latent=8, freq_dim=32)
GRID = (3, 4)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = moss.MossImageTransformer(CFG)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    return m.eval().requires_grad_(False)


def _inputs(n_text=5, batch=2):
    torch.manual_seed(1)
    return torch.randn(batch, GRID[0] * GRID[1], CFG.latent), torch.randn(batch, n_text, CFG.text_dim)


def _grab(module, x, t, text, model, **kw):
    seen = {}
    h = module.register_forward_hook(lambda m, i, o: seen.update(i=i[0], o=o))
    try:
        out = model(x, t, text, GRID, **kw)
    finally:
        h.remove()
    return seen, out


def test_shapes_batch_and_dtype(model):
    x, text = _inputs()
    t = torch.tensor([0.9, 0.2])
    out = model(x, t, text, GRID)
    assert out.shape == x.shape
    for i in range(2):                                           # each batch row stands alone
        torch.testing.assert_close(model(x[i:i + 1], t[i], text[i:i + 1], GRID), out[i:i + 1])
    with pytest.raises(ValueError):
        model(x, 0.5, text, (2, 4))
    half = moss.MossImageTransformer(CFG)
    half.load_state_dict(model.state_dict())
    assert half.to(torch.bfloat16)(x, 0.5, text, GRID).dtype == torch.bfloat16


def test_names_and_config_from_shapes(model):
    sd = model.state_dict()
    assert moss.config_from_shapes(sd, lambda n: tuple(sd[n].shape)) == CFG
    for name in ("rope.bands", "layers.0.proj.qkv.weight", "layers.2.proj.ffn_up_gate.weight",
                 "text_embedder.blocks.1.ffn_gate.bias", "time_embedding.2.weight", "video_head_modulation.bias"):
        assert name in sd
    assert "layers.0.proj.o.bias" not in sd and "final_linear_video.bias" not in sd
    with torch.device("meta"):
        full = moss.MossImageTransformer()
    assert len(full.state_dict()) == 379                         # as in the released file


def test_text_sees_picture_only_in_main_blocks(model):
    x, text = _inputs(batch=1)
    for module, same in ((model.text_embedder, True), (model.layers[0], False)):
        a, _ = _grab(module, x, 0.5, text, model)
        b, _ = _grab(module, x + 1, 0.5, text, model)
        n = 0 if module is model.text_embedder else GRID[0] * GRID[1]
        assert torch.equal(a["o"][:, n:], b["o"][:, n:]) is same


def test_hooks_and_serial_block(model):
    x, text = _inputs(batch=1)
    layer, seen = model.layers[1], {}

    def keep(name):
        return lambda m, i, o: seen.__setitem__(name, (i[0], o))

    handles = [m.register_forward_hook(keep(n)) for n, m in
               (("block", layer), ("o", layer.proj["o"]), ("down", layer.proj["ffn_down"]),
                ("up", layer.proj["ffn_up_gate"]), ("mod", model.shared_block_modulation),
                ("norm2", layer.norm2))]
    try:
        model(x, 0.5, text, GRID)
    finally:
        for h in handles:
            h.remove()
    mod = seen["mod"][1].unflatten(-1, (6, CFG.dim))
    into, out = seen["block"]
    after_attn = into + seen["o"][1] * mod[:, 2, None]
    torch.testing.assert_close(seen["norm2"][0], after_attn)     # the FFN reads after the attention: serial
    torch.testing.assert_close(out, after_attn + seen["down"][1] * mod[:, 5, None])
    torch.testing.assert_close(seen["down"][0], moss.situ(*seen["up"][1].chunk(2, -1)))
    assert seen["o"][0].shape[-1] == CFG.dim and seen["down"][0].shape[-1] == CFG.ffn_dim


def test_skip_and_replaced_linears(model):
    x, text = _inputs(batch=1)
    base = model(x, 0.5, text, GRID)
    assert not torch.allclose(model(x, 0.5, text, GRID, skip=(1,)), base)

    class Wrapped(torch.nn.Module):                              # stands for a compressed layer: no .weight
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, v):
            return self.inner(v)

    other = moss.MossImageTransformer(CFG)
    other.load_state_dict(model.state_dict())
    for m in list(other.modules()):
        for name, child in list(m.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(m, name, Wrapped(child)) if not isinstance(m, torch.nn.ModuleDict) else \
                    m.__setitem__(name, Wrapped(child))
    torch.testing.assert_close(other(x, 0.5, text, GRID), base)


def test_rope():
    r = moss.Rope(16, 10000.0)(GRID, 5)                          # 2 bands per axis; 8 sines, then 8 cosines
    assert r.shape == (GRID[0] * GRID[1] + 5, 16)
    sin, cos = r.chunk(2, -1)
    pos = torch.atan2(sin, cos)[:, ::2]                          # the first band has frequency 1: position itself
    torch.testing.assert_close(pos[0], torch.tensor([0.0, 5 - 2 * torch.pi, -1.0, -1.5]))
    torch.testing.assert_close(pos[-1], torch.tensor([0.0, 4 - 2 * torch.pi, 0.0, 0.0]))


def test_pack_unpack():
    torch.manual_seed(2)
    z, mean, var = torch.randn(2, 32, 6, 8), torch.randn(128), torch.rand(128) + 0.5
    t = moss.pack(z, mean, var)
    assert t.shape == (2, 12, 128)
    # channel 4c + 2 row + col of token (y, x) is pixel (2y + row, 2x + col) of VAE channel c
    k = 4 * 5 + 2 * 1 + 1
    want = (z[1, 5, 2 * 2 + 1, 2 * 3 + 1] - mean[k]) / (var[k] + 1e-4).sqrt()
    torch.testing.assert_close(t[1, 2 * 4 + 3, k], want)
    torch.testing.assert_close(moss.unpack(t, (3, 4), mean, var), z)


def test_sigmas_and_template():
    s = moss.sigmas(50)
    assert len(s) == 51 and s[0] == 1 and s[-1] == 0 and bool((s[1:] < s[:-1]).all())
    torch.testing.assert_close(s * 1000, (s * 1000).round())     # on the training grid
    torch.testing.assert_close(s[[1, 25, -2]], torch.tensor([0.996, 0.829, 0.024]))
    assert torch.equal(s, moss.sigmas(50, tokens=4096))
    assert moss.template("  a cat\n") == "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n<think>\n"
