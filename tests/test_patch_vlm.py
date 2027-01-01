"""Vision-language models whose processor returns FLATTENED patches: Gemma 4, Qwen2.5-VL and Qwen3-VL, all tiny and random, on CPU.

    .venv\\Scripts\\python -m pytest tests/test_patch_vlm.py -q
Skipped if the Gemma 4 processor / Qwen3 tokenizer are not in the local HF cache.
"""
import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

GEMMA = "google/gemma-4-E2B-it"
PROMPT = "<image>\nWhat is in this picture?"
SIZES = {"square": (80, 80), "wide": (160, 64)}


def picture(size):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    w, h = size
    d.ellipse((w // 4, h // 6, w * 3 // 4, h * 5 // 6), fill=(220, 20, 20))
    d.rectangle((0, 0, w // 4, h // 3), fill=(20, 20, 220))
    return im


def _build_gemma4(out, shared=0):
    import transformers as T
    try:
        p = T.AutoProcessor.from_pretrained(GEMMA, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{GEMMA} processor is not in the local HF cache ({type(e).__name__})")
    p.image_processor.max_soft_tokens = 70                  # smallest budget: 630 patches
    vc = T.Gemma4VisionConfig(hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, head_dim=16,
                              global_head_dim=16, patch_size=16, pooling_kernel_size=3, position_embedding_size=128,
                              standardize=False, num_key_value_heads=4)
    tc = T.Gemma4TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3 + shared, num_attention_heads=4, num_key_value_heads=2,
                            num_kv_shared_layers=shared, head_dim=16, vocab_size=262144, vocab_size_per_layer_input=262144, hidden_size_per_layer_input=32,
                            tie_word_embeddings=False, sliding_window=512,
                            layer_types=["sliding_attention", "sliding_attention", "full_attention"] + ["full_attention"] * shared)
    c = T.Gemma4Config(vision_config=vc, text_config=tc, audio_config=None, image_token_id=p.image_token_id,
                       vision_soft_tokens_per_image=70)
    torch.manual_seed(0)
    T.Gemma4ForConditionalGeneration(c).save_pretrained(out)
    p.save_pretrained(out)


def _build_qwen25(out):
    import transformers as T
    try:
        tok = T.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception as e:
        pytest.skip(f"Qwen3-0.6B tokenizer is not in the local HF cache ({type(e).__name__})")
    rope = {"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [2, 3, 3]}
    vc = T.Qwen2_5_VLVisionConfig(depth=2, hidden_size=48, intermediate_size=96, num_heads=4, out_hidden_size=64, patch_size=14,
                                  spatial_merge_size=2, temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1])
    tc = T.Qwen2_5_VLTextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                                num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=False, rope_parameters=rope)
    c = T.Qwen2_5_VLConfig(vision_config=vc, text_config=tc, image_token_id=151655, video_token_id=151656,
                           vision_start_token_id=151652, vision_end_token_id=151653)
    ip = T.Qwen2VLImageProcessor(min_pixels=28 * 28, max_pixels=28 * 28 * 32, patch_size=14, merge_size=2, temporal_patch_size=2)
    proc = T.Qwen2_5_VLProcessor(image_processor=ip, tokenizer=tok, video_processor=T.Qwen2VLVideoProcessor(),
                                 chat_template=tok.chat_template)
    torch.manual_seed(0)
    T.Qwen2_5_VLForConditionalGeneration(c).save_pretrained(out)
    proc.save_pretrained(out)


def _build_qwen3(out):
    import transformers as T
    try:
        tok = T.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception as e:
        pytest.skip(f"Qwen3-0.6B tokenizer is not in the local HF cache ({type(e).__name__})")
    rope = {"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [2, 3, 3], "mrope_interleaved": True}
    vc = T.Qwen3VLVisionConfig(depth=2, hidden_size=48, intermediate_size=96, num_heads=4, out_hidden_size=64, patch_size=16,
                               spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64, deepstack_visual_indexes=[0])
    tc = T.Qwen3VLTextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, head_dim=16,
                             num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=False, rope_parameters=rope)
    c = T.Qwen3VLConfig(vision_config=vc, text_config=tc, image_token_id=151655, video_token_id=151656,
                        vision_start_token_id=151652, vision_end_token_id=151653)
    ip = T.Qwen2VLImageProcessor(min_pixels=32 * 32, max_pixels=32 * 32 * 32, patch_size=16, merge_size=2, temporal_patch_size=2)
    proc = T.Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=T.Qwen3VLVideoProcessor(),
                              chat_template=tok.chat_template)
    torch.manual_seed(0)
    T.Qwen3VLForConditionalGeneration(c).save_pretrained(out)
    proc.save_pretrained(out)


@pytest.fixture(scope="module")
def qwen3_dir(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny_qwen3vl"))
    _build_qwen3(out)
    return out


@pytest.fixture
def qwen3(iwb, qwen3_dir):
    S = _load(iwb, qwen3_dir)
    iwb.set_image(picture(SIZES["wide"]))
    return S


@pytest.fixture(scope="module")
def gemma_dir(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny_gemma4"))
    _build_gemma4(out)
    return out


@pytest.fixture(scope="module")
def qwen_dir(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny_qwen25vl"))
    _build_qwen25(out)
    return out


def _load(iwb, path):
    from intr_wrkbnch.core.session import SESSION
    if SESSION.source != path or SESSION.model is None:
        iwb.run("load_model", source=path, device="cpu", dtype="float32")
    return SESSION


@pytest.fixture
def gemma(iwb, gemma_dir):
    S = _load(iwb, gemma_dir)
    iwb.set_image(picture(SIZES["wide"]))
    return S


@pytest.fixture
def qwen(iwb, qwen_dir):
    S = _load(iwb, qwen_dir)
    iwb.set_image(picture(SIZES["wide"]))
    return S


def _png(data_url_or_bytes):
    b = data_url_or_bytes
    if isinstance(b, str):
        b = base64.b64decode(b.split(",", 1)[1])
    return Image.open(io.BytesIO(b)).convert("RGB")


def _diff(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b.resize(a.size, Image.BICUBIC), float)).mean())


def _f32(b64):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float32)


# ------------------------------------------------------------------ Gemma 4
@pytest.mark.parametrize("shape", list(SIZES))
def test_gemma_image_grid_and_model_view(gemma, iwb, shape):
    from intr_wrkbnch import server
    from intr_wrkbnch.core import visacts
    from intr_wrkbnch.tools.model import image_figure
    S, src = gemma, picture(SIZES[shape])
    iwb.set_image(src)
    (hp, wp), (r, c) = S._gemma4_grids()
    assert S.image_grid() == (r, c) and (hp, wp) == (3 * r, 3 * c)
    assert S.ids(PROMPT).count(S.image_token_id) == r * c
    assert (r == c) if shape == "square" else (c > 2 * r)
    want = (wp * 16, hp * 16)
    for view in (visacts.encoder_view(src), _png(server.model_image(maxpx=1024).body),
                 _png(image_figure()["layout"]["images"][0]["source"])):
        assert view.size == want
        assert _diff(view, src) < 4                                  # the picture itself, not flattened-patch stripes
    other = picture((64, 128))                                       # an arbitrary picture, not the active one
    v = visacts.encoder_view(other)
    assert v.size[1] > v.size[0] and v.size[0] % 48 == 0 and v.size[1] % 48 == 0 and _diff(v, other) < 4


def test_gemma_layers_that_share_keys_see_every_token(iwb, tmp_path):
    """The real models share keys and values in their later layers, where transformers would keep only the last token."""
    from intr_wrkbnch.core.hooks import STACK
    _build_gemma4(str(tmp_path), shared=2)
    S = _load(iwb, str(tmp_path))
    ids = S.encode("The Eiffel Tower is in the city of")["input_ids"]
    T = ids.shape[1]
    with torch.no_grad():
        full = S.model(input_ids=ids).logits[:, -1]
        for call in (lambda: S.model(input_ids=ids, logits_to_keep=1).logits[:, -1],
                     lambda: S.model.generate(input_ids=ids, max_new_tokens=1, do_sample=False, output_logits=True,
                                              return_dict_in_generate=True).logits[0]):
            with STACK.run(use_stack=False, capture=[(l, "resid_post") for l in range(5)], prompt_len=T) as cap:
                out = call()
            assert [cap[(l, "resid_post")][0].shape[1] for l in range(5)] == [T] * 5
            assert torch.allclose(out, full, atol=1e-5)
    r = iwb.run("activation_patching", layers="all", target=" Paris", foil=" Rome")
    assert len(r["data"]["recovery"]) == 5


def test_gemma_block_order_and_adds_after(gemma):
    from intr_wrkbnch.core.structure import structure
    S = gemma
    s = structure()
    order = ["input_layernorm", "self_attn", "post_attention_layernorm", "pre_feedforward_layernorm", "mlp",
             "post_feedforward_layernorm"]
    assert [m["name"] for m in s["vision"]["modules"]] == order
    assert s["vision"]["adds_after"] == ["post_attention_layernorm", "post_feedforward_layernorm"]
    # the clipped projections wrap a Linear: its weight is listed under a name that really exists in the model
    att = next(m for m in s["vision"]["modules"] if m["name"] == "self_attn")
    q = next(c for c in att["children"] if c["name"] == "self_attn.q_proj")
    real = S.model.get_parameter(f'{s["vision"]["layers_path"]}.0.self_attn.q_proj.linear.weight')
    assert q["params"] == {"linear.weight": list(real.shape)}
    adds = ["post_attention_layernorm", "post_feedforward_layernorm", "post_per_layer_input_norm"]
    assert [m["name"] for m in s["layers"][0]["modules"]][:6] == order
    assert all(lay["adds_after"] == adds for lay in s["layers"])
    # and it is the truth: block output = block input + the outputs of exactly those modules
    for block, names, run in (
            (S.layers[1], adds, lambda: S.model(**S.encode("hello there"))),
            (S.vision_layers[1], s["vision"]["adds_after"], lambda: S.model(**S.encode(PROMPT)))):
        got = {}
        hs = [block.register_forward_pre_hook(lambda _m, a, k: got.__setitem__("in", a[0] if a else k["hidden_states"]),
                                              with_kwargs=True),
              block.register_forward_hook(lambda _m, _a, o: got.__setitem__("out", o[0] if isinstance(o, tuple) else o))]
        hs += [getattr(block, n).register_forward_hook(lambda _m, _a, o, n=n: got.__setitem__(n, o)) for n in names]
        try:
            with torch.no_grad():
                run()
        finally:
            for h in hs:
                h.remove()
        assert torch.allclose(got["out"], got["in"] + sum(got[n] for n in names), atol=1e-4)


def test_gemma_vis_resid(gemma):
    from intr_wrkbnch import server
    from intr_wrkbnch.core import visacts
    S = gemma
    (hp, wp), lm = S._gemma4_grids()
    server._VIS_RESID_CACHE.clear(); server._VIS_RESID_ACTS.clear()
    r = server.model_vis_resid(patch="")
    assert r["grid"] == [hp, wp] and r["proj_grid"] == list(lm) and r["grid_note"] is None and r["d"] == 48
    assert len(r["blocks"]) == 2
    assert all(len(_f32(b["norm_map_b64"])) == hp * wp for b in r["blocks"] + [r["embed"]])
    assert len(_f32(r["proj"]["norm_map_b64"])) == lm[0] * lm[1] and r["proj_vector"]["d"] == 64
    # against a direct forward of the tower: the real patches are the first hp*wp of the padded list
    enc = S._image_enc()[0]
    with torch.no_grad():
        o = S.model.get_image_features(pixel_values=enc["pixel_values"], image_position_ids=enc["image_position_ids"],
                                       output_hidden_states=True)
    A, grid = visacts.run_active([(1, "vis_resid_post"), (0, "proj_out")])
    assert grid == (hp, wp)
    proj = o.pooler_output[0]
    assert torch.allclose(A[(0, "proj_out")], proj.float().reshape(A[(0, "proj_out")].shape), atol=1e-5)
    np.testing.assert_allclose(_f32(r["blocks"][1]["norm_map_b64"]), A[(1, "vis_resid_post")].norm(dim=-1).numpy(), rtol=1e-4)
    far = server.model_vis_resid(patch=f"{hp - 1},{wp - 1}")
    assert far["patch"] == [hp - 1, wp - 1] and far["proj_vector"]["patch"] == [lm[0] - 1, lm[1] - 1]
    n = server._vis_resid_norm(1, "vis_resid_post")
    assert n["available"] and n["norm"] == pytest.approx(float(A[(1, "vis_resid_post")].norm(dim=-1).mean()), rel=1e-4)


def test_gemma_vision_parts_add_up(gemma):
    """Gemma 4's vision blocks normalise after attention and after the MLP: the sites hold what is really added."""
    from intr_wrkbnch.core import visacts
    for l in range(2):
        sites = ("vis_resid_pre", "vis_attn_out", "vis_mlp_out", "vis_resid_post")
        A = visacts.run_active([(l, s) for s in sites])[0]
        pre, attn, mlp, post = (A[(l, s)] for s in sites)
        assert torch.allclose(pre + attn + mlp, post, atol=1e-4)


def test_gemma_occlusion_scan_and_tiled_refusal(gemma, iwb, tmp_path, monkeypatch):
    from intr_wrkbnch.core import visacts
    r = iwb.run("occlusion_scan", prompt=PROMPT, block=4)
    assert r.plots and r.text
    picture((80, 80)).save(tmp_path / "a.png")                       # an anyres processor: (pictures, tiles, C, H, W) / more rows
    for shape in ((1, 3, 3, 4, 4), (5, 3, 4, 4)):
        monkeypatch.setattr(visacts, "_processor", lambda s=shape: lambda **_: {"pixel_values": torch.zeros(s)})
        with pytest.raises(ValueError, match="several tiles"):
            list(visacts.encoded_batches([("a", tmp_path / "a.png")]))


def test_failed_load_leaves_a_clean_no_model_state(gemma, iwb, gemma_dir, monkeypatch):
    """A load that fails after the old model was unloaded to make room: 'no model', no crash."""
    from fastapi.testclient import TestClient
    from transformers import AutoModelForImageTextToText
    from intr_wrkbnch import server
    S = gemma
    real = AutoModelForImageTextToText.from_pretrained

    def from_pretrained(*a, **k):
        m = real(*a, **k)

        def to(*_a, **_k):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        m.to = to
        return m
    with monkeypatch.context() as mp:
        mp.setattr(AutoModelForImageTextToText, "from_pretrained", from_pretrained)
        mp.setattr(torch.cuda, "mem_get_info", lambda *a: (0, 0))
        mp.setattr(torch.cuda, "is_available", lambda: False)
        v = S.image_version
        with pytest.raises(ValueError, match="already unloaded"):
            S.load(gemma_dir, "cuda", "float32")
    assert S.model is None and S.info() == {"loaded": False}
    assert S.image is None and S.image_name is None and S._ph_cache is None and S.image_version > v
    client = TestClient(server.app, raise_server_exceptions=False)
    for url, code in (("/api/model/image", 404), ("/api/model/vis_resid", 400), ("/api/model/structure", 400)):
        res = client.get(url)
        assert res.status_code == code, (url, res.status_code, res.text[:200])
    iwb.run("load_model", source=gemma_dir, device="cpu", dtype="float32")        # and loading works again
    assert S.model is not None and S.image is None and S.info()["image"] is None


# ------------------------------------------------------------------ Qwen2.5-VL (merge-unit order + attention windows)
def test_picking_another_patch_does_not_run_the_tower_again(gemma, monkeypatch):
    from intr_wrkbnch import server
    from intr_wrkbnch.core import visacts
    server._VIS_RESID_CACHE.clear(); server._VIS_RESID_ACTS.clear()
    calls, real = [], visacts.run_active
    monkeypatch.setattr(visacts, "run_active", lambda *a, **k: calls.append(1) or real(*a, **k))
    first, other = server.model_vis_resid(patch="0,0"), server.model_vis_resid(patch="1,2")
    assert len(calls) == 1 and first["vectors"][1]["b64"] != other["vectors"][1]["b64"]
    server.model_vis_resid(patch="0,0", use_stack=False)          # other conditions: a new run
    assert len(calls) == 2


def test_qwen_vis_resid_is_in_picture_order(qwen):
    from intr_wrkbnch import server
    from intr_wrkbnch.core import visacts
    S = qwen
    extra = S._image_enc()[0]
    _, h, w = extra["image_grid_thw"][0].tolist()
    assert w > h and h >= 4
    view = visacts.encoder_view(S.image)
    assert view.size == (w * 14, h * 14) and _diff(view, S.image) < 4
    with torch.no_grad():
        emb = S.vision_tower.patch_embed(extra["pixel_values"])              # processor order: 2x2 units, units row-major
        merged = S.model.get_image_features(pixel_values=extra["pixel_values"], image_grid_thw=extra["image_grid_thw"]).pooler_output[0]
    want = torch.zeros(h, w, emb.shape[-1])
    i = 0
    for ur in range(h // 2):
        for uc in range(w // 2):
            for dr in range(2):
                for dc in range(2):
                    want[2 * ur + dr, 2 * uc + dc] = emb[i]
                    i += 1
    A, grid = visacts.run_active([(0, "vis_resid_pre"), (1, "vis_resid_post"), (0, "proj_out")])
    assert grid == (h, w)
    assert torch.allclose(A[(0, "vis_resid_pre")], want.reshape(h * w, -1), atol=1e-5)
    assert torch.allclose(A[(0, "proj_out")], merged, atol=1e-5)
    server._VIS_RESID_CACHE.clear(); server._VIS_RESID_ACTS.clear()
    r = server.model_vis_resid(patch="")
    assert r["grid"] == [h, w] and r["proj_grid"] == [h // 2, w // 2] == list(S.image_grid())


def test_qwen_block_order_and_adds_after(qwen):
    from intr_wrkbnch.core.structure import structure
    s = structure()
    assert [m["name"] for m in s["vision"]["modules"]] == ["norm1", "attn", "norm2", "mlp"]
    assert s["vision"]["adds_after"] == ["attn", "mlp"]
    assert s["layers"][0]["adds_after"] == ["self_attn", "mlp"]


def test_a_short_read_waits_for_another_but_a_job_answers_busy(gemma):
    """Residuals ask for two things at once: the second must wait for the first, not report a job that does not exist."""
    import threading, time, types
    from fastapi import HTTPException
    from intr_wrkbnch import server
    def hold(sec, started):
        with gemma.lock:
            started.set(); time.sleep(sec)
    for job in (False, True):
        started = threading.Event()
        t = threading.Thread(target=hold, args=(1.5, started)); t.start(); started.wait()
        if job:
            server.JOBS["t"] = types.SimpleNamespace(status="running")
        try:
            if job:
                with pytest.raises(HTTPException) as e:
                    with server._model_free(wait=0.1):
                        pass
                assert e.value.status_code == 503
            else:
                with server._model_free(wait=0.1):
                    pass
        finally:
            server.JOBS.pop("t", None); t.join()


# ------------------------------------------------------------------ SAE / transcoder data from pictures with different grids
MIXED = [(160, 64), (64, 128), (80, 80)]


@pytest.fixture(params=["gemma", "qwen", "qwen3"])
def tower(request):
    return request.getfixturevalue(request.param)


def _save(folder, images):
    folder.mkdir(exist_ok=True)
    out = []
    for i, im in enumerate(images):
        im.save(folder / f"p{i}.png")
        out.append((f"p{i}.png", folder / f"p{i}.png"))
    return out


def _grid_of_picture(iwb, S, img):
    from intr_wrkbnch.core import visacts
    iwb.set_image(img)
    return visacts.patch_grid(S._image_enc()[0])


def test_batch_capture_equals_one_by_one(tower, iwb, tmp_path, monkeypatch):
    from intr_wrkbnch.core import visacts
    S = tower
    imgs = [picture(s) for s in MIXED]
    files = _save(tmp_path / "mixed", imgs)
    keys = [(1, "vis_resid_post"), (1, "vis_mlp_in"), (1, "vis_mlp_out"), (0, "proj_out")]
    single, grids = [], []
    for im in imgs:
        iwb.set_image(im)
        A, grid = visacts.run_active(keys)
        single.append(A)
        grids.append(grid)
    assert len(set(grids)) == 3
    encs = list(visacts.encoded_batches(files))
    assert len(encs) == 1 and encs[0]["grids"] == grids                  # one real batch of three shapes
    got = visacts.capture(encs[0], keys)
    for j, (h, w) in enumerate(grids):
        for k in keys:
            assert got[k][j].shape == single[j][k].shape, k
            assert torch.allclose(got[k][j], single[j][k], atol=1e-4), (k, j)
        assert len(got[keys[0]][j]) == h * w > len(got[(0, "proj_out")][j])
    for sources in (keys[:3], keys[3:]):
        X, R, info = visacts.collect(files, sources)
        assert info["grid"] is None and len(info["grids"]) == 3
        for j in range(3):
            rows = R[:, 0] == j
            assert R[rows, 1].tolist() == list(range(int(rows.sum()))) == list(range(info["grids"][j][0] * info["grids"][j][1]))
            for si, k in enumerate(sources):
                assert torch.equal(X[rows, si], got[k][j].half()) or torch.allclose(X[rows, si].float(), got[k][j], atol=1e-2)
    with pytest.raises(ValueError, match="different patch counts"):
        visacts.collect(files, [(1, "vis_resid_post"), (0, "proj_out")])
    # the patch budget: batches limited by patches give the same data; per_image and max_patches respect each picture's size
    monkeypatch.setattr(visacts, "BATCH_PATCHES", 1)
    assert len(list(visacts.encoded_batches(files))) == 3
    X1, R1, _ = visacts.collect(files, keys[:3])
    X8, R8, _ = visacts.collect(files, keys[:3], per_image=5)
    assert torch.equal(R8[:, 0], torch.arange(3, dtype=torch.int32).repeat_interleave(5))
    for row, (i, p) in enumerate(R8.tolist()):
        assert torch.equal(X8[row], X1[(R1[:, 0] == i) & (R1[:, 1] == p)][0])
    X2, R2, info = visacts.collect(files, keys[:1], max_patches=30)
    assert len(X2) == 30 and R2[:, 0].bincount().tolist() == [10, 10, 10] and info["n_images"] == 3
    assert all(p < info["grids"][i][0] * info["grids"][i][1] for i, p in R2.tolist())


def test_collect_refs_point_at_the_right_row_and_column(tower, iwb, tmp_path):
    """Ground truth that does not go through our own reordering: the patch embedding (vis_resid_pre of block 0) sees only its own
    patch, so a picture that differs from a white one in ONE patch must differ in exactly that (row, col)."""
    from intr_wrkbnch.core import visacts
    S = tower
    ps = visacts.patch_dims()[0]
    images, marks, shapes = [], [], []
    for size in ((168, 56), (56, 112)):
        for _ in range(4):                                           # find a size the processor leaves alone
            h, w = _grid_of_picture(iwb, S, Image.new("RGB", size, "white"))
            if size == (w * ps, h * ps):
                break
            size = (w * ps, h * ps)
        assert size == (w * ps, h * ps) and h != w
        white = Image.new("RGB", size, "white")
        r, c = 1, w - 2
        marked = white.copy()
        ImageDraw.Draw(marked).rectangle((c * ps, r * ps, (c + 1) * ps - 1, (r + 1) * ps - 1), fill=(0, 0, 0))
        images += [marked, white]
        marks.append((r, c))
        shapes.append((h, w))
    X, R, info = visacts.collect(_save(tmp_path / "marks", images), [(0, "vis_resid_pre")])
    assert info["grids"] == [shapes[0]] * 2 + [shapes[1]] * 2
    for n, ((r, c), (h, w)) in enumerate(zip(marks, shapes)):
        diff = (X[R[:, 0] == 2 * n, 0].float() - X[R[:, 0] == 2 * n + 1, 0].float()).norm(dim=-1)
        hit = (diff > 0.1 * diff.max()).nonzero().squeeze(-1)
        assert [divmod(int(R[R[:, 0] == 2 * n, 1][p]), w) for p in hit] == [(r, c)]


def test_sae_transcoder_features_and_graph_on_mixed_grids(tower, iwb, tmp_path):
    import json
    import math
    from pathlib import Path
    from intr_wrkbnch.core import db, visacts
    S = tower
    images = [picture(s) for s in MIXED] + [picture(s).transpose(Image.ROTATE_180) for s in MIXED] + \
             [picture(s).transpose(Image.FLIP_LEFT_RIGHT) for s in MIXED]
    files = _save(tmp_path / "train", images)
    name = f"mixed_{S.model.config.model_type}"
    iwb.run("dataset_images", files=",".join(str(p) for _, p in files), name=name)
    grid_by_name = {n: _grid_of_picture(iwb, S, visacts.load_image(p))
                    for n, p in __import__("intr_wrkbnch.core.datasets", fromlist=["x"]).image_files(name)}
    assert len(set(grid_by_name.values())) == 3

    saes = []
    for layer in (0, 1):
        a = iwb.run("collect_activations", dataset=name, layer=layer, site="vis_resid_post", drop_outlier_patches=False)
        assert "differ per picture" in a.text and a.data["grid"] is None
        saved = json.loads((Path(db.get_artifact(a.artifacts[0])["path"]) / "texts.json").read_text())
        assert [tuple(g) for g in saved["grids"]] == [grid_by_name[n] for n, _ in saved["images"]]
        assert a.data["n_rows"] == sum(h * w for h, w in saved["grids"])
        s = iwb.run("train_sae", acts=a.artifacts[0], expansion=2, k=4, epochs=2, batch=256, device="cpu")
        saes.append(s.artifacts[0])

    def check_show(table):
        hint = table["patch_show"]
        assert table["rows"] and hint["image_px"] is None and hint["patch_px"] == visacts.patch_dims()[0]
        for row in table["rows"]:
            pic, r, c = row[hint["image_col"]], row[hint["row_col"]], row[hint["col_col"]]
            assert hint["grids"][pic] == list(grid_by_name[pic]) and r < grid_by_name[pic][0] and c < grid_by_name[pic][1]

    b = iwb.run("feature_browser", sae=saes[1], acts=a.artifacts[0], k=5)
    check_show(b.table)
    assert b.plots and "picture" in b.plots[0]["layout"]["title"]["text"]
    # every panel is drawn on its own picture's grid
    lay, heat = b.plots[0]["layout"], [t for t in b.plots[0]["data"] if t["type"] == "heatmap"]
    for i, note in enumerate(lay["annotations"]):
        assert (len(heat[i]["z"]), len(heat[i]["z"][0])) == grid_by_name[note["text"].split("<br>")[0]]
    check_show(iwb.run("sae_feature_report", sae=saes[1], dataset=name, n=3, examples=3).table)
    g = iwb.run("feature_graph", src_sae=saes[0], dst_sae=saes[1], dataset=name, max_texts=9, n_src=3, n_dst=3)
    assert any(abs(row[2]) > 0 for row in g.table["rows"])

    t = iwb.run("train_transcoder", layer=1, in_site="vis_mlp_in", out_site="vis_mlp_out", dataset=name, n_texts=9, expansion=2,
                k=4, steps=30, batch=256, confirm=True)
    assert t.data["n_heldout_images"] >= 2 and t.data["rel_err_replace"] > 0 and t.data["rel_err_zero_mlp"] > 0
    assert all(math.isfinite(t.data[k]) for k in ("rel_err_replace", "rel_err_zero_mlp", "heldout_explained_variance"))
    check_show(iwb.run("transcoder_features", transcoder=t.artifacts[0], dataset=name, n=3, examples=3).table)


def test_patch_activations_draws_vision_blocks_in_picture_order(tower, iwb):
    """Every family: the tool's values are the block's patches row by row, the same as the neuron view reads them."""
    from intr_wrkbnch.core import visacts
    r = iwb.run("patch_activations", prompt="<image>\nHi", chat=False, site="vis_mlp_neurons", layer=0, unit=3)
    want = visacts.unit_run([(0, "vis_mlp_neurons")], {(0, "vis_mlp_neurons")})
    v = want["A"][(0, "vis_mlp_neurons")][:, 3].float()
    assert tuple(r.data["grid"]) == tuple(want["grid"]) and len(r.data["values"]) == len(v)
    assert torch.allclose(torch.tensor(r.data["values"]), v, atol=2e-3)


def test_patch_trajectory_every_family(tower, iwb):
    """Flattened-patch towers, merged grids: paths exist in both halves, over the vision grid."""
    d = iwb.run("patch_trajectory", prompt="<image>\nHi", chat=False, patches="0,0; 0-1,0-1").data
    R, C = d["grid"]
    assert len(d["paths"]) == 2 and d["paths"][1]["patches"] == [[0, 0], [0, 1], [1, 0], [1, 1]]
    for p in d["paths"]:
        assert len(p["vis"]) == len(d["vis_levels"]) == 3 and len(p["lm"]) == len(p["lens"]) == len(d["lm_layers"]) == 3
        assert np.isfinite(p["vis"]).all() and np.isfinite(p["lm"]).all()
