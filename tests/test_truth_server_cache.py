"""Cached server views must not answer for another picture."""
from truth_common import SESSION, iwb


def test_a_new_picture_is_not_answered_from_the_old_cache(vlm):
    from PIL import Image
    from intr_wrkbnch import server
    old = SESSION.image
    ask = lambda: server.model_site_out(layer=0, site="attn_out", prompt="<image> a", use_stack=False, chat=False)["b64"]
    try:
        SESSION.set_image(Image.new("RGB", (56, 56), (255, 0, 0)))
        first = ask()
        SESSION.set_image(Image.new("RGB", (56, 56), (0, 0, 255)))
        assert ask() != first
    finally:
        SESSION.set_image(old)
