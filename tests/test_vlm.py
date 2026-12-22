"""Vision-language (LLaVA) support on a tiny random LLaVA built in a temp dir (see conftest.py). CPU, ~1-2 minutes.

    .venv\\Scripts\\python -m pytest tests/test_vlm.py -q
"""
import pytest
import torch

from intr_wrkbnch.core.gen import forward, format_prompt, generate
from intr_wrkbnch.core.hooks import STACK

IMG_PROMPT = "<image>\nWhat is in this picture?"
N_PATCH = 16                      # 4x4 grid
N_VIS = N_PATCH + 1               # vision encoder: patches + CLS
D = 64


def _img_pos(toks):
    return [i for i, t in enumerate(toks) if t.startswith("<img")]


@pytest.fixture(scope="module")
def S(vlm):
    return vlm["session"]


@pytest.fixture
def image_set(S, iwb, test_image):
    """Make sure the image is set for the test, and restore it afterwards."""
    iwb.set_image(str(test_image))
    yield S
    iwb.set_image(str(test_image))


# ------------------------------------------------------------------ loading / tokens
def test_load_detects_vlm(vlm, S):
    info = vlm["info"]
    assert info["vlm"] is True and S.is_vlm
    assert info["class"] == "LlavaForConditionalGeneration"
    assert info["image_token"] == "<image>"
    assert info["n_layers"] == 28 and info["d_model"] == D        # language model sizes, not the vision tower's
    v = info["vision"]
    assert v["n_layers"] == 2 and v["d"] == D and v["type"] == "CLIPVisionModel" and v["patch_size"] == 14
    assert S.image_token_id is not None


def test_set_image_and_expansion(image_set):
    S = image_set
    assert S.image is not None and S.image_name == "circle.png"
    assert S.image_grid() == (4, 4)
    ids = S.ids(IMG_PROMPT)
    assert ids.count(S.image_token_id) == N_PATCH                  # one <image> -> grid-many image tokens
    labels = S.token_labels(ids)
    imgs = [t for t in labels if t.startswith("<img")]
    assert imgs == [f"<img {r},{c}>" for r in range(4) for c in range(4)]
    assert not any("<image>" in t for t in labels)
    # two <image> in one prompt -> two grids, row/col labels restart
    labels2 = S.token_labels(S.ids("<image>\n<image>\nx"))
    assert len(_img_pos(labels2)) == 2 * N_PATCH and labels2.count("<img 0,0>") == 2
    # the tool path reports the same
    assert S.info()["image"] == "circle.png" and S.info()["vision"]["grid"] == [4, 4] or S.info()["vision"]["grid"] == (4, 4)


def test_set_image_api_forms(S, iwb, test_image):
    from PIL import Image
    r = iwb.set_image(Image.open(test_image))                      # PIL
    assert "Image set" in r.text and S.image is not None
    r = iwb.set_image(test_image.read_bytes(), name="b.png")       # bytes
    assert S.image_name == "b.png"
    iwb.set_image(None)
    assert S.image is None and S.image_grid() is None
    with pytest.raises(ValueError, match="no image is set"):
        S.encode(IMG_PROMPT)
    iwb.set_image(str(test_image))
    assert S.image is not None


def test_text_only_tool_error_without_image(S, iwb, test_image):
    iwb.set_image(None)
    try:
        with pytest.raises(Exception, match="no image"):
            iwb.run("patch_activations", prompt=IMG_PROMPT)
    finally:
        iwb.set_image(str(test_image))


# ------------------------------------------------------------------ hook path
def test_hook_path_equals_pixel_values(image_set):
    S = image_set
    enc = S.encode(format_prompt(IMG_PROMPT, True))
    assert "pixel_values" in enc
    with torch.no_grad():
        direct = S.model(**enc).logits.float()
        hooked = S.model(input_ids=enc["input_ids"]).logits.float()      # no pixels: the pre-hook injects them
        hooked_mask = S.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float()
    assert direct.shape == hooked.shape
    assert torch.allclose(direct, hooked, atol=1e-5), float((direct - hooked).abs().max())
    assert torch.allclose(direct, hooked_mask, atol=1e-5)
    # the workbench forward() agrees with both
    lg, _, toks = forward(IMG_PROMPT, use_stack=False, chat=True)
    assert torch.allclose(lg, direct[0].cpu(), atol=1e-5)
    assert len(_img_pos(toks)) == N_PATCH


def test_hook_path_two_images_in_batch(image_set):
    S = image_set
    ids = torch.tensor([S.ids(IMG_PROMPT), S.ids(IMG_PROMPT)])
    with torch.no_grad():
        one = S.model(input_ids=ids[:1]).logits
        two = S.model(input_ids=ids).logits
    assert torch.allclose(two[0], one[0], atol=1e-5) and torch.allclose(two[1], one[0], atol=1e-5)


def test_image_changes_logits(S, iwb, test_image):
    from PIL import Image
    a, _, _ = forward(IMG_PROMPT, use_stack=False, chat=True)
    iwb.set_image(Image.new("RGB", (80, 60), "green"))
    try:
        b, _, _ = forward(IMG_PROMPT, use_stack=False, chat=True)
    finally:
        iwb.set_image(str(test_image))
    assert a.shape == b.shape and not torch.allclose(a[-1], b[-1], atol=1e-4)


# ------------------------------------------------------------------ sites: read API + hooks
VIS_EXPECT = {"vis_resid_pre": (0, D), "vis_resid_post": (1, D), "vis_attn_out": (1, D), "vis_mlp_out": (1, D),
              "vis_mlp_neurons": (1, 128)}


@pytest.mark.parametrize("site", list(VIS_EXPECT))
def test_vision_site_shapes_via_read(image_set, iwb, site):
    layer, width = VIS_EXPECT[site]
    _, vals = iwb.read(IMG_PROMPT, layer, site, chat=True)
    assert vals.shape == (N_VIS, width), vals.shape


def test_proj_out_shape_via_read(image_set, iwb):
    _, vals = iwb.read(IMG_PROMPT, 0, "proj_out", chat=True)
    assert vals.shape == (N_PATCH, D)                              # the CLS token is dropped by the 'default' select strategy


def test_decoder_site_shapes_with_image(image_set, iwb):
    toks, vals = iwb.read(IMG_PROMPT, 5, "resid_post", chat=True)
    assert vals.shape == (len(toks), D) and len(_img_pos(toks)) == N_PATCH
    toks, vals = iwb.read(IMG_PROMPT, 5, "mlp_neurons", chat=True)
    assert vals.shape == (len(toks), 128)


def test_vision_sites_via_forward_capture(image_set):
    keys = [(l, s) for s in ("vis_resid_pre", "vis_resid_post", "vis_attn_out", "vis_mlp_out") for l in (0, 1)] + \
        [(0, "vis_mlp_neurons"), (1, "vis_mlp_neurons"), (0, "proj_out")]
    _, cap, toks = forward(IMG_PROMPT, use_stack=False, chat=True, capture=keys)
    for k in keys:
        want = (N_PATCH if k[1] == "proj_out" else N_VIS, 128 if k[1] == "vis_mlp_neurons" else D)
        assert tuple(cap[k].shape) == want, (k, cap[k].shape)
    # the proj_out vectors are exactly what lands at the image-token positions of the decoder input
    # (layer-0 resid_pre at the image tokens = projector output)
    _, cap2, _ = forward(IMG_PROMPT, use_stack=False, chat=True, capture=[(0, "resid_pre")])
    assert torch.allclose(cap2[(0, "resid_pre")][_img_pos(toks)], cap[(0, "proj_out")], atol=1e-5)


def test_site_layer_metadata(image_set):
    from intr_wrkbnch.tools.stack import site_layers
    S = image_set
    assert site_layers("vis_resid_post") == 2 and site_layers("proj_out") == 1 and site_layers("resid_post") == 28
    assert S.site_dim("vis_mlp_neurons") == 128 and S.site_dim("vis_resid_post") == D and S.site_dim("proj_out") == D
    assert type(S.module_for(0, "proj_out")).__name__ == "LlavaMultiModalProjector"
    assert S.module_for(1, "vis_attn_out") is S.vision_layers[1].self_attn


# ------------------------------------------------------------------ Stack edits
def _last_logits(use_stack=True):
    lg, _, toks = forward(IMG_PROMPT, use_stack=use_stack, chat=True)
    return lg[-1], toks


def test_stack_zero_at_image_positions_changes_logits(image_set, iwb):
    base, toks = _last_logits()
    pos = _img_pos(toks)
    iwb.stack.push("zero", layers=1, site="resid_post", positions=",".join(map(str, pos)))
    edited, _ = _last_logits()
    assert not torch.allclose(base, edited, atol=1e-4)
    # switched off -> back to the clean run
    iwb.stack.clear()
    again, _ = _last_logits()
    assert torch.allclose(base, again, atol=1e-5)
    # use_stack=False ignores the edit
    iwb.stack.push("zero", layers=1, site="resid_post", positions=",".join(map(str, pos)))
    off, _ = _last_logits(use_stack=False)
    assert torch.allclose(base, off, atol=1e-5)


def test_stack_zero_proj_out_and_vision_site(image_set, iwb):
    base, _ = _last_logits()
    iwb.stack.push("zero", layers=0, site="proj_out", positions="all")
    z, _ = _last_logits()
    assert not torch.allclose(base, z, atol=1e-4)
    iwb.stack.clear()
    iwb.stack.push("zero", layers=0, site="vis_mlp_out", positions="all")
    v, _ = _last_logits()
    assert not torch.allclose(base, v, atol=1e-4)
    # vision_feature_layer=-2 of 2 blocks: the projector reads block 0's output, so block 1 is never used
    iwb.stack.clear()
    iwb.stack.push("zero", layers=1, site="vis_mlp_out", positions="all")
    unused, _ = _last_logits()
    assert torch.allclose(base, unused, atol=1e-5)


def test_stack_image_and_text_keywords(image_set, iwb):
    base, toks = _last_logits()
    pos = _img_pos(toks)
    iwb.stack.push("zero", layers=2, site="resid_post", positions=",".join(map(str, pos)))
    explicit, _ = _last_logits()
    iwb.stack.clear()
    iwb.stack.push("zero", layers=2, site="resid_post", positions="image")
    kw, _ = _last_logits()
    assert torch.allclose(explicit, kw, atol=1e-5), "positions='image' should equal the explicit image-token indices"
    iwb.stack.clear()
    iwb.stack.push("zero", layers=2, site="resid_post", positions="text")
    txt, _ = _last_logits()
    assert not torch.allclose(txt, kw, atol=1e-4) and not torch.allclose(txt, base, atol=1e-4)
    iwb.stack.clear()
    # 'image'/'text' on a vision site covers every patch; 'text' there is a no-op
    iwb.stack.push("zero", layers=0, site="proj_out", positions="text")
    noop, _ = _last_logits()
    assert torch.allclose(noop, base, atol=1e-5)


def test_stack_edit_helps_generate_with_image(image_set, iwb):
    out = generate(IMG_PROMPT, max_new_tokens=3, use_stack=False, chat=True)
    assert isinstance(out, str)
    iwb.stack.push("zero", layers=0, site="proj_out", positions="all")
    out2 = generate(IMG_PROMPT, max_new_tokens=3, use_stack=True, chat=True)
    assert isinstance(out2, str)


# ------------------------------------------------------------------ real_name
def test_real_name_maps_layers_to_language_model(image_set):
    S = image_set
    n = S.real_name("model.layers.3.mlp.down_proj.weight")
    assert n == "model.language_model.layers.3.mlp.down_proj.weight"
    assert n in dict(S.model.named_parameters())
    assert S.real_name("lm_head.weight") == "lm_head.weight"          # other names are left alone
    assert S.real_name("model.embed_tokens.weight") == "model.embed_tokens.weight"


# ------------------------------------------------------------------ Vision tools
def _check_result(r, min_plots=1):
    assert r.status in (None, "done", "ok", "success") or r.status != "error"
    assert r.text
    assert len(r.plots or []) >= min_plots
    for p in r.plots:
        assert "data" in p and p["data"]
    return r


def test_tool_image_lens(image_set, iwb):
    r = _check_result(iwb.run("image_lens", prompt=IMG_PROMPT, site="proj_out"))
    assert r.data["grid"] == [4, 4] or tuple(r.data["grid"]) == (4, 4)
    assert r.table["rows"] and sum(row[1] for row in r.table["rows"]) <= N_PATCH
    r = _check_result(iwb.run("image_lens", prompt=IMG_PROMPT, site="resid_post", layer=10))
    assert r.data["layer"] == 10
    r = _check_result(iwb.run("image_lens", prompt=IMG_PROMPT, site="resid_post", target=" red"))
    assert r.data["target"] == " red"
    z = r.plots[0]["data"][0]["z"]
    assert len(z) == 4 and len(z[0]) == 4


def test_tool_vision_layers(image_set, iwb):
    r = _check_result(iwb.run("vision_layers", prompt=IMG_PROMPT), min_plots=2)
    assert len(r.table["rows"]) == 3                                     # embeddings + 2 blocks
    assert "projector reads" in r.text


def test_tool_image_attention(image_set, iwb):
    r = _check_result(iwb.run("image_attention", prompt=IMG_PROMPT, layer=5), min_plots=2)
    att = r.data["attention"]
    assert len(att) == N_PATCH and all(a >= 0 for a in att)
    assert len(r.data["mass_on_image"]) == 4                              # one per head
    r = _check_result(iwb.run("image_attention", prompt=IMG_PROMPT, layer=-1, heads="0,2", query_text="assistant"))
    assert r.data["heads"] == [0, 2]


@pytest.mark.parametrize("site,layer,n", [("vis_resid_post", 1, N_VIS), ("vis_mlp_neurons", 0, N_VIS), ("proj_out", 0, N_PATCH),
                                          ("resid_post", 6, N_PATCH), ("mlp_neurons", 6, N_PATCH)])
def test_tool_patch_activations(image_set, iwb, site, layer, n):
    r = _check_result(iwb.run("patch_activations", prompt=IMG_PROMPT, site=site, layer=layer))
    # the vision encoder's CLS vector is dropped when the grid is drawn, so the listed values are 17 or 16
    assert len(r.data["values"]) in (n, n - 1 if site.startswith("vis_") else n)
    r = iwb.run("patch_activations", prompt=IMG_PROMPT, site=site, layer=layer, unit=3)
    assert r.data["unit"] == 3


def test_tool_patch_activations_bad_unit(image_set, iwb):
    with pytest.raises(Exception, match="out of range"):
        iwb.run("patch_activations", prompt=IMG_PROMPT, site="proj_out", unit=10_000)


def test_tool_occlusion_scan(image_set, iwb):
    from intr_wrkbnch.core.registry import TOOLS
    if "occlusion_scan" not in TOOLS:
        pytest.skip("occlusion_scan not registered in this checkout")
    r = _check_result(iwb.run("occlusion_scan", prompt=IMG_PROMPT, block=2))
    assert len(r.data["blocks"]) == 4 and len(r.data["delta"]) == 4
    r = _check_result(iwb.run("occlusion_scan", prompt=IMG_PROMPT, block=4, mode="mean"))
    assert len(r.data["blocks"]) == 1
    with pytest.raises(Exception, match="block must be"):
        iwb.run("occlusion_scan", prompt=IMG_PROMPT, block=9)


def test_vision_tools_reject_prompt_without_image_token(image_set, iwb):
    with pytest.raises(Exception, match="no image"):
        iwb.run("image_lens", prompt="just text")


def test_tool_set_image_result(S, iwb, test_image):
    r = iwb.set_image(str(test_image))
    assert "16 tokens" in r.text and r.plots
    assert r.data["image"] == "circle.png"


# ------------------------------------------------------------------ text-only behaviour unchanged
def test_text_only_prompt_unaffected_by_image(S, iwb, test_image):
    text = "The capital of France is"
    toks_with = S.token_labels(S.ids(text))
    assert not any(t.startswith("<img") for t in toks_with)
    iwb.set_image(str(test_image))
    with_img, _, t1 = forward(text, use_stack=False)
    iwb.set_image(None)
    try:
        no_img, _, t2 = forward(text, use_stack=False)
    finally:
        iwb.set_image(str(test_image))
    assert t1 == t2 and torch.allclose(with_img, no_img, atol=1e-6)
    enc = S.tok(text, return_tensors="pt")
    with torch.no_grad():
        direct = S.model(input_ids=enc["input_ids"]).logits[0].float()      # plain HF call, no pixels
    assert torch.allclose(direct, no_img, atol=1e-5)
    assert S.tokens(text) == [S.tok.decode([i]) for i in enc["input_ids"][0].tolist()]


def test_text_only_generate_stack_and_read(image_set, iwb):
    out = generate("The capital of France is", max_new_tokens=4, use_stack=False)
    assert isinstance(out, str)
    toks, vals = iwb.read("The capital of France is", 3, "resid_post")
    assert vals.shape == (len(toks), D)
    base, _, _ = forward("The capital of France is", use_stack=True)
    iwb.stack.push("zero", layers=3, site="resid_post", positions="last")
    edited, _, _ = forward("The capital of France is", use_stack=True)
    assert not torch.allclose(base[-1], edited[-1], atol=1e-4)
    iwb.stack.clear()
    with pytest.raises(Exception):                                      # image/text keywords need image tokens in the prompt
        iwb.stack.push("zero", layers=3, site="resid_post", positions="image")
        forward("The capital of France is", use_stack=True)


def test_vis_resid_endpoint_shape(image_set, iwb):
    """/api/model/vis_resid: per-block patch-norm maps + one patch's vector, for the embeddings, every vision block and the projector."""
    import base64
    import numpy as np
    from fastapi import HTTPException
    from intr_wrkbnch import server
    f32 = lambda b, n: np.frombuffer(base64.b64decode(b), dtype=np.float32)[:n]
    r = server.model_vis_resid(patch="")
    assert r["grid"] == [4, 4] and r["d"] == D and r["proj_grid"] == [4, 4] and not r["patch_user"] and r["patch_basis"]
    assert len(r["blocks"]) == 2 and len(r["vectors"]) == 2 and [b["index"] for b in r["blocks"]] == [0, 1]
    for e in r["blocks"] + [r["embed"], r["proj"]]:
        nm = f32(e["norm_map_b64"], N_PATCH)
        assert nm.shape == (N_PATCH,) and (nm > 0).all() and e["p99"] > 0 and e["mean"] > 0
    for v in r["vectors"] + [r["embed_vector"], r["proj_vector"]]:
        vec = f32(v["b64"], D)
        assert vec.shape == (D,) and abs(float(np.linalg.norm(vec)) - v["norm"]) < 1e-3 * max(1.0, v["norm"]) and v["patch"] == r["patch"]
    # the vector is that patch's row of vis_resid_post, i.e. what iwb.read sees at (block, patch)
    rr, cc = r["patch"]
    again = server.model_vis_resid(patch=f"{rr},{cc}")
    assert again["patch"] == [rr, cc] and again["patch_user"] and again["vectors"][1]["b64"] == r["vectors"][1]["b64"]
    other = server.model_vis_resid(patch="0,0")
    assert other["patch"] == [0, 0] and other["vectors"][1]["b64"] != r["vectors"][1]["b64"] or r["patch"] == [0, 0]
    assert other["blocks"][1]["norm_map_b64"] == r["blocks"][1]["norm_map_b64"]            # the maps do not depend on the chosen patch
    with pytest.raises(HTTPException) as e:
        server.model_vis_resid(patch="9,9")
    assert e.value.status_code == 400
    with pytest.raises(HTTPException):
        server.model_vis_resid(patch="x")
    # an edit in the Stack is honoured (vision block 0 zeroed -> a different map downstream), and the cache is keyed on it
    iwb.stack.push("zero", layers=0, site="vis_resid_post", positions="all")
    edited = server.model_vis_resid(patch="")
    assert edited["blocks"][1]["norm_map_b64"] != r["blocks"][1]["norm_map_b64"]
    iwb.stack.clear()
    assert server.model_vis_resid(patch="")["blocks"][1]["norm_map_b64"] == r["blocks"][1]["norm_map_b64"]
    # no image -> a clear 400
    iwb.set_image(None)
    with pytest.raises(HTTPException) as e:
        server.model_vis_resid(patch="")
    assert e.value.status_code == 400 and "no image" in e.value.detail


def test_feature_graph_between_vision_saes(image_set, iwb, tmp_path):
    """feature_graph on two SAEs trained on vision blocks 0 and 1: data = the pictures of an image dataset, labels = the feature
    number (no logit lens), both methods; a text dataset and a vision/LM pair are refused with a clear message."""
    import json
    from pathlib import Path
    from PIL import Image
    from intr_wrkbnch.core import db
    g = torch.Generator().manual_seed(1)
    paths = []
    for i in range(4):
        p = tmp_path / f"g{i}.png"
        Image.fromarray((torch.rand(60, 80, 3, generator=g) * 255).byte().numpy()).save(p)
        paths.append(str(p))
    iwb.run("dataset_images", files=",".join(paths), name="graph_imgs")
    ids = []
    for layer in (0, 1):
        a = iwb.run("collect_activations", dataset="graph_imgs", layer=layer, site="vis_resid_post", max_texts=4,
                    drop_outlier_patches=False)
        s = iwb.run("train_sae", acts=a.artifacts[0], expansion=2, k=4, epochs=2, batch=32, device="cpu")
        ids.append(s.artifacts[0])
    for method in ("ablation", "virtual"):
        r = iwb.run("feature_graph", src_sae=ids[0], dst_sae=ids[1], dataset="graph_imgs", max_texts=4, n_src=3, n_dst=3,
                    method=method)
        assert "V0" in r.text and "V1" in r.text and "images" in r.text
        g = json.loads((Path(db.get_artifact(r.artifacts[0])["path"]) / "graph.json").read_text())
        assert g["vision"] is True and g["dataset"] == "graph_imgs" and g["n_texts"] == 4
        assert (g["src_layer"], g["dst_layer"], g["src_site"]) == (0, 1, "vis_resid_post")
        assert len(g["W"]) == len(g["src_feats"]) == 3 and len(g["W"][0]) == len(g["dst_feats"]) == 3
        assert g["src_labels"] == [str(f) for f in g["src_feats"]] and g["dst_labels"] == [str(f) for f in g["dst_feats"]]
        assert db.get_artifact(r.artifacts[0])["meta"].get("vision") is True
        if method == "ablation":
            assert any(abs(w) > 0 for row in g["W"] for w in row)
    assert not STACK.stack                                              # the ablation pass left nothing behind
    with pytest.raises(Exception, match="image dataset"):
        iwb.run("feature_graph", src_sae=ids[0], dst_sae=ids[1], dataset="probe_words")
    with pytest.raises(Exception, match="later layer"):
        iwb.run("feature_graph", src_sae=ids[1], dst_sae=ids[0], dataset="graph_imgs")

def test_image_placeholder_alias():
    """'<image>' is a universal alias for each model's own image text (Qwen-VL wraps its pad token in vision markers)."""
    from types import SimpleNamespace
    from intr_wrkbnch.core.session import ModelSession

    def render(msgs, tokenize=False):
        c = msgs[0]["content"]
        body = "".join("<|vision_start|><|image_pad|><|vision_end|>" if x["type"] == "image" else x["text"] for x in c)
        return f"<|im_start|>user\n{body}<|im_end|>\n"
    proc = SimpleNamespace(image_token="<|image_pad|>", apply_chat_template=render)
    assert ModelSession._derive_placeholder(proc) == "<|vision_start|><|image_pad|><|vision_end|>"
    proc.apply_chat_template = lambda *a, **k: (_ for _ in ()).throw(ValueError("no template"))
    assert ModelSession._derive_placeholder(proc) == "<|image_pad|>"       # fallback: the processor's own token
    proc.apply_chat_template = render
    st = ModelSession()
    st.processor = proc
    assert st.expand_placeholder("<image>\nhi") == "<|vision_start|><|image_pad|><|vision_end|>\nhi"
    native = "<|vision_start|><|image_pad|><|vision_end|>\nhi"
    assert st.expand_placeholder(native) == native and st.expand_placeholder("no image") == "no image"


def test_alias_is_identity_on_llava(S):
    assert S.image_placeholder == "<image>" and S.expand_placeholder(IMG_PROMPT) == IMG_PROMPT



def test_vision_block_order_and_adds_after(S):
    from intr_wrkbnch.core.structure import structure
    s = structure()
    assert [m["name"] for m in s["vision"]["modules"]] == ["layer_norm1", "self_attn", "layer_norm2", "mlp"]
    assert s["vision"]["adds_after"] == ["self_attn", "mlp"]
    assert all(lay["adds_after"] == ["self_attn", "mlp"] for lay in s["layers"])


def test_chat_keeps_the_prompt_with_a_template_that_only_reads_parts(S):
    """LLaVA 1.5's template skips plain-string content: the question used to vanish without an error."""
    from intr_wrkbnch.core.gen import chat_text
    parts_only = ("{% for m in messages %}{{ m['role'].upper() + ': ' }}{% for c in m['content'] | selectattr('type', 'equalto', 'text') %}"
                  "{{ c['text'] + ' ' }}{% endfor %}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}")
    old = S.tok.chat_template
    want = format_prompt(IMG_PROMPT, True)
    try:
        S.tok.chat_template = parts_only
        assert format_prompt(IMG_PROMPT, True) == f"USER: {IMG_PROMPT} ASSISTANT:"
        two = chat_text(S.tok, [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}], add_generation_prompt=False)
        assert two == "USER: q1 ASSISTANT: a1 "
    finally:
        S.tok.chat_template = old
    assert format_prompt(IMG_PROMPT, True) == want and IMG_PROMPT in want
