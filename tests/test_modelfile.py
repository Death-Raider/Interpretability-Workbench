"""core/modelfile.py on tiny files written here: every format it unpacks, the block and role grouping, broken files."""
import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from intr_wrkbnch.core import modelfile
from intr_wrkbnch.core.modelfile import ModelFile, peek, scan


def blob(obj) -> torch.Tensor:
    return torch.tensor(list(json.dumps(obj).encode()), dtype=torch.uint8)


def write(tmp_path, tensors: dict, name="m.safetensors", meta=None) -> str:
    path = str(tmp_path / name)
    save_file(tensors, path, metadata=meta)
    return path


def rotation(n: int) -> torch.Tensor:
    r = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32) / 2
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.kron(h, r)
    return h


def test_float_tensors_rows_and_close(tmp_path):
    torch.manual_seed(0)
    a, b = torch.randn(6, 4), torch.randn(5, 3).bfloat16()
    path = write(tmp_path, {"a.weight": a, "b.weight": b, "step": torch.tensor(7)})
    m = ModelFile(path)
    assert m.name == "m" and m.size == os.path.getsize(path)
    assert m.fmt("a.weight") == "f32" and m.fmt("b.weight") == "bf16" and m.shape("b.weight") == (5, 3)
    assert torch.equal(m.tensor("a.weight"), a) and torch.equal(m.tensor("b.weight"), b.float())
    assert torch.equal(m.rows("a.weight", 2, 4), a[2:4]) and m.tensor("step").item() == 7
    m._cache.clear()
    assert torch.equal(m.rows("b.weight", 3, 99), b.float()[3:])
    assert m.numel() == 24 + 15 + 1 and m.formats() == {"f32": 96, "bf16": 30, "i64": 8}
    m.close()
    os.remove(path)                                  # nothing holds the file, which matters on Windows
    with pytest.raises(ValueError):
        m.tensor("a.weight")


@pytest.mark.parametrize("scale", [torch.tensor(0.25), torch.tensor([0.25]), torch.arange(1.0, 9.0)[:, None]])
def test_int8(tmp_path, scale):
    q = torch.randint(-127, 128, (8, 5), dtype=torch.int8)
    m = ModelFile(write(tmp_path, {"l.weight": q, "l.weight_scale": scale.float().clone(),
                                   "l.comfy_quant": blob({"format": "int8_tensorwise"})}))
    want = q.float() * scale
    assert m.names() == ["l.weight"] and m.fmt("l.weight") == "int8"
    assert torch.allclose(m.tensor("l.weight"), want)
    m._cache.clear()
    assert torch.allclose(m.rows("l.weight", 3, 6), want[3:6])


def test_int8_rotated(tmp_path):
    torch.manual_seed(1)
    w = torch.randn(6, 32)
    r = (w.reshape(-1, 16) @ rotation(16)).reshape(w.shape)          # the rotation is its own inverse
    scale = r.abs().amax(1, keepdim=True) / 127
    conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
    m = ModelFile(write(tmp_path, {"l.weight": (r / scale).round().to(torch.int8), "l.weight_scale": scale,
                                   "l.comfy_quant": blob(conf)}))
    assert m.fmt("l.weight") == "int8 rotated"
    assert (m.tensor("l.weight") - w).norm() / w.norm() < 0.02


def test_fp8_and_metadata_label(tmp_path):
    w = torch.tensor([[0.5, -2.0], [1.0, 4.0]])
    q = torch.tensor([[1, -2]], dtype=torch.int8)
    meta = {"_quantization_metadata": json.dumps({"layers": {"i": {"format": "float8_e4m3fn"}}})}
    m = ModelFile(write(tmp_path, {"f.weight": w.to(torch.float8_e4m3fn), "f.weight_scale": torch.tensor([2.0]),
                                   "i.weight": q, "i.weight_scale": torch.tensor([0.5])}, meta=meta))
    assert m.fmt("f.weight") == "fp8" and torch.equal(m.tensor("f.weight"), w * 2)
    assert m.fmt("i.weight") == "int8" and torch.equal(m.tensor("i.weight"), q.float() * 0.5)     # the dtype wins


def test_nvfp4(tmp_path):
    rows, cols = 130, 80                              # more than one tile of scales (128 rows x 4 blocks of 16)
    torch.manual_seed(2)
    values = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    idx = torch.randint(0, 16, (rows, cols))
    scales = (2.0 ** torch.randint(-3, 4, (rows, cols // 16))).float()
    stored = torch.zeros(256, 8)                      # padded to whole tiles, then laid out tile by tile
    flat = stored.reshape(-1)
    for r in range(rows):
        for c in range(cols // 16):
            flat[((r // 128) * 2 + c // 4) * 512 + r % 32 * 16 + (r % 128) // 32 * 4 + c % 4] = scales[r, c]
    pre = torch.linspace(0.5, 2, cols)
    m = ModelFile(write(tmp_path, {
        "l.weight": (idx[:, 0::2] << 4 | idx[:, 1::2]).to(torch.uint8),
        "l.weight_scale": stored.to(torch.float8_e4m3fn), "l.weight_scale_2": torch.tensor(0.25),
        "l.pre_quant_scale": pre.clone(), "l.comfy_quant": blob({"format": "nvfp4"})}))
    want = values[idx] * scales.repeat_interleave(16, 1) * 0.25 * pre
    assert m.fmt("l.weight") == "nvfp4" and m.shape("l.weight") == (rows, cols)
    assert torch.allclose(m.tensor("l.weight"), want)
    m._cache.clear()
    assert torch.allclose(m.rows("l.weight", 127, 130), want[127:])


def test_gguf(tmp_path):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(0)
    path = str(tmp_path / "g.gguf")
    out = gguf.GGUFWriter(path, "wan")
    plain = {"a.weight": gguf.GGMLQuantizationType.Q4_0, "b.weight": gguf.GGMLQuantizationType.Q8_0,
             "c.weight": gguf.GGMLQuantizationType.F32}
    for name, t in plain.items():
        x = rng.standard_normal((3, 64)).astype(np.float32)
        out.add_tensor(name, x if t.name == "F32" else gguf.quants.quantize(x, t), raw_dtype=t)
    out.add_token_list([f"t{i}" for i in range(100)])          # a long array, skipped by the reader
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    m = ModelFile(path)
    assert m.arch == "wan" and m.file_kind == "video model"
    assert m.fmt("a.weight") == "gguf Q4_0" and m.shape("b.weight") == (3, 64)
    reader = gguf.GGUFReader(path)
    ref = {t.name: np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32) for t in reader.tensors}
    del reader
    for name in plain:
        assert np.array_equal(m.tensor(name).numpy(), ref[name])
        m._cache.clear()
        assert np.array_equal(m.rows(name, 1, 3).numpy(), ref[name][1:3])
    m.close()
    os.remove(path)


def test_unsupported_format(tmp_path):
    m = ModelFile(write(tmp_path, {"l.weight": torch.zeros(4, 4, dtype=torch.uint8),
                                   "l.comfy_quant": blob({"format": "mxfp8"})}))
    assert m.fmt("l.weight") == "mxfp8" and not m.supported("l.weight")
    with pytest.raises(ValueError, match="mxfp8"):
        m.tensor("l.weight")


def grouped(m: ModelFile, part: str, index: int = 0) -> dict:
    b = m.blocks(part)[index]
    return {g["name"]: [n[len(b["prefix"]) + 1:] for n in g["tensors"]] for g in b["groups"]}


def zeros(*names, shape=(2, 2)):
    return {n: torch.zeros(shape) for n in names}


def test_dit_blocks(tmp_path):
    names = [f"transformer_blocks.{i}.{n}" for i in range(3) for n in (
        "attn1.to_q.weight", "attn1.to_out.0.weight", "attn1.norm_q.weight", "attn2.to_k.weight", "ff.net.0.proj.weight",
        "adaln_proj.linear.weight", "scale_shift_table", "norm1.weight")]
    names += ["refiner.blocks.0.proj.qkv.weight", "refiner.blocks.0.proj.ffn_down.weight", "time_embed.0.weight",
              "time_embed.2.weight", "video_in.weight"]
    m = ModelFile(write(tmp_path, zeros(*names)))
    assert m.file_kind == "video model"
    parts = m.parts()
    assert [(p["id"], p["n"]) for p in parts] == [("transformer_blocks", 3), ("refiner.blocks", 1)]
    assert parts[0]["tensors"] == 24 and parts[0]["numel"] == 96
    g = grouped(m, "transformer_blocks", 2)
    assert list(g) == ["attn", "cross_attn", "mlp", "mod", "norm"]
    assert g["attn"] == ["attn1.to_out.0.weight", "attn1.to_q.weight"] and g["cross_attn"] == ["attn2.to_k.weight"]
    assert g["mlp"] == ["ff.net.0.proj.weight"] and g["mod"] == ["adaln_proj.linear.weight", "scale_shift_table"]
    assert g["norm"] == ["attn1.norm_q.weight", "norm1.weight"]
    assert grouped(m, "refiner.blocks") == {"attn": ["proj.qkv.weight"], "mlp": ["proj.ffn_down.weight"]}
    assert "time_embed.0.weight" in m.rest("transformer_blocks") and "video_in.weight" in m.rest("transformer_blocks")


def test_text_encoder_parts(tmp_path):
    names = [f"model.layers.{i}.{n}.weight" for i in range(4) for n in
             ("self_attn.q_proj", "mlp.gate_proj", "input_layernorm")]
    names += [f"visual.blocks.{i}.attn.qkv.weight" for i in range(2)] + ["model.embed_tokens.weight"]
    m = ModelFile(write(tmp_path, zeros(*names)))
    assert m.file_kind == "text encoder"
    assert [p["id"] for p in m.parts()] == ["model.layers", "visual.blocks"]
    assert m.parts()[0]["title"] == "layers"
    assert list(grouped(m, "model.layers")) == ["attn", "mlp", "norm"]
    assert m.blocks("model.layers")[3]["prefix"] == "model.layers.3"


def test_vae_sides(tmp_path):
    names = ["encoder.conv_in.weight", "decoder.conv_in.weight"]
    for i in range(2):
        names += [f"encoder.down.{i}.block.0.conv1.weight", f"decoder.up.{i}.block.0.conv1.weight",
                  f"decoder.up.{i}.block.0.norm1.weight"]
    names += ["encoder.mid.attn_1.q.weight", "decoder.mid.block_1.conv1.weight"]
    m = ModelFile(write(tmp_path, {n: torch.zeros(2, 2) if "norm" in n else torch.zeros(2, 2, 3, 3) for n in names}))
    assert m.file_kind == "vae" and [p["id"] for p in m.parts()] == ["vae"]
    blocks = m.blocks("vae")
    assert [(b["side"], b["label"]) for b in blocks] == [
        ("encoder", "down 0"), ("encoder", "down 1"), ("encoder", "mid"),
        ("decoder", "mid"), ("decoder", "up 1"), ("decoder", "up 0")]
    assert [b["index"] for b in blocks] == list(range(6))
    assert grouped(m, "vae", 2) == {"attn": ["attn_1.q.weight"]}
    assert list(grouped(m, "vae", 5)) == ["conv", "norm"]


def test_lora_pairs(tmp_path):
    names = [f"diffusion_model.blocks.{i}.{n}" for i in range(2) for n in (
        "attn.qkv.lora_A.weight", "attn.qkv.lora_B.weight", "attn.qkv.alpha", "mlp.fc1.lora_down.weight",
        "mlp.fc1.lora_up.weight")]
    m = ModelFile(write(tmp_path, zeros(*names)))
    assert m.file_kind == "lora"
    assert grouped(m, "diffusion_model.blocks") == {
        "attn": ["attn.qkv.alpha", "attn.qkv.lora_A.weight", "attn.qkv.lora_B.weight"],
        "mlp": ["mlp.fc1.lora_down.weight", "mlp.fc1.lora_up.weight"]}
    kohya = zeros(*[f"lora_unet_double_blocks_{i}_img_attn_qkv.lora_down.weight" for i in range(2)])
    k = ModelFile(write(tmp_path, kohya, "k.safetensors"))
    assert k.parts()[0]["n"] == 2 and k.blocks(k.parts()[0]["id"])[1]["groups"][0]["name"] == "attn"


def test_peek_scan_and_broken_files(tmp_path):
    good = write(tmp_path, zeros(*[f"blocks.{i}.attn.q.weight" for i in range(3)]), "good.safetensors")
    data = open(good, "rb").read()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "cut.safetensors").write_bytes(data[:-4])
    (tmp_path / "sub" / "junk.gguf").write_bytes(b"GGUF\x03\x00\x00\x00junk")
    (tmp_path / "empty.safetensors").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    p = peek(good)
    assert p["n_blocks"] == 3 and p["formats"] == {"f32": 48} and "error" not in p
    assert peek(good) == p
    for bad in ("sub/cut.safetensors", "sub/junk.gguf", "empty.safetensors", "missing.safetensors"):
        assert peek(str(tmp_path / bad))["error"]
    found = scan([str(tmp_path), str(tmp_path / "sub")])
    assert sorted(f["name"] for f in found) == ["cut", "empty", "good", "junk"]
    assert [f["kind"] for f in found] == sorted(f["kind"] for f in found)


def test_cache_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(modelfile, "_cache_limit", lambda: 100)
    m = ModelFile(write(tmp_path, zeros("a.weight", "b.weight", shape=(4, 4))))
    m.tensor("a.weight"), m.tensor("b.weight")
    assert list(m._cache) == ["b.weight"] and m._cached == 64
