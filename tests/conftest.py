"""pytest fixtures for the vision-language tests: a tiny random LLaVA built in a temp dir (no downloads).

The tiny model borrows the cached Qwen/Qwen3-0.6B tokenizer; the tests are skipped if that is not in the HF cache.
Run:  .venv\\Scripts\\python -m pytest tests/test_vlm.py -q   (the other files in tests/ are scripts, not pytest tests)
"""
import os
import sys
import tempfile

_DATA = tempfile.mkdtemp(prefix="wb_test_data_")
os.environ.update(WB_MODE="local", WB_DATA=_DATA, WB_DEVICE="cpu", WB_AUTOLOAD="0", HF_HUB_OFFLINE="1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

GRID = 4                  # 56 px image / 14 px patches
TOK = "Qwen/Qwen3-0.6B"


def _build_tiny_llava(out: str):
    """Same recipe as make_tiny_llava.py: CLIP(2 blocks, d=64) -> LLaVA projector -> Qwen3(28 layers, d=64), random weights."""
    import torch
    from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, LlavaConfig,
                              LlavaForConditionalGeneration, LlavaProcessor, Qwen3Config)
    tok = AutoTokenizer.from_pretrained(TOK)
    tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    img_id = tok.convert_tokens_to_ids("<image>")
    ip = CLIPImageProcessor(size={"shortest_edge": 56}, crop_size={"height": 56, "width": 56})
    proc = LlavaProcessor(image_processor=ip, tokenizer=tok, patch_size=14, vision_feature_select_strategy="default",
                          num_additional_image_tokens=1, chat_template=tok.chat_template)
    v = CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         image_size=56, patch_size=14)
    t = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=28, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, vocab_size=len(tok), tie_word_embeddings=False)
    c = LlavaConfig(vision_config=v, text_config=t, image_token_id=img_id, vision_feature_select_strategy="default",
                    vision_feature_layer=-2)
    torch.manual_seed(0)
    m = LlavaForConditionalGeneration(c)
    m.save_pretrained(out)
    proc.save_pretrained(out)


@pytest.fixture(scope="session")
def tiny_llava_dir(tmp_path_factory):
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except Exception as e:
        pytest.skip(f"{TOK} tokenizer is not in the local HF cache ({type(e).__name__})")
    out = tmp_path_factory.mktemp("tiny_llava")
    _build_tiny_llava(str(out))
    return out


@pytest.fixture(scope="session")
def test_image(tmp_path_factory):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (80, 60), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((20, 10, 60, 50), fill=(220, 20, 20))
    d.rectangle((0, 0, 20, 20), fill=(20, 20, 220))
    p = tmp_path_factory.mktemp("img") / "circle.png"
    img.save(p)
    return p


@pytest.fixture(scope="session")
def iwb():
    import interpretability_workbench as m
    m.use_local()
    return m


@pytest.fixture(scope="module")               # per file: another file may have loaded another model since
def vlm(tiny_llava_dir, test_image, iwb):
    """The tiny LLaVA loaded into the workbench session (float32, cpu) with the test image set."""
    info = iwb.run("load_model", source=str(tiny_llava_dir), device="cpu", dtype="float32").data
    iwb.set_image(str(test_image))
    from intr_wrkbnch.core.session import SESSION
    assert SESSION.model is not None
    return {"info": info, "session": SESSION}


@pytest.fixture(autouse=True)
def _clean_stack():
    yield
    try:
        from intr_wrkbnch.core.hooks import STACK
        STACK.clear()
    except Exception:
        pass
