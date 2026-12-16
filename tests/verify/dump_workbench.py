"""Step 1 of the verification: run the workbench's own tools on Qwen3-0.6B and save their raw numbers.

Run with the project's environment:   .venv\\Scripts\\python tests/verify/dump_workbench.py out.pt
Step 2 (compare_transformer_lens.py) recomputes the same numbers with TransformerLens and compares.
CPU + float32 on purpose, so that differences come from the implementations and not from low precision.
"""
import shutil
import sys
from pathlib import Path

import torch
import transformers
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import intr_wrkbnch.tools  # noqa: E402,F401  (registers the tools)
from intr_wrkbnch.core import db  # noqa: E402
from intr_wrkbnch.core.hooks import STACK, Intervention  # noqa: E402
from intr_wrkbnch.core.session import SESSION  # noqa: E402
from intr_wrkbnch.tools import circuits as C  # noqa: E402
from intr_wrkbnch.tools import inspect_tools as I  # noqa: E402
from intr_wrkbnch.tools import sae_tools as S  # noqa: E402
from intr_wrkbnch.tools import stack as ST  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = ["The capital of France is", "When Mary and John went to the store, John gave a drink to", "2 + 2 ="]
CLEAN, CORRUPT = "The Eiffel Tower is in the city of", "The Colosseum is in the city of"
TARGET, FOIL = " Paris", " Rome"
LAYER = 14


class Ctx:
    job = None
    stack = STACK

    def log(self, msg):
        pass

    def progress(self, it, **kw):
        return tqdm(it, desc=kw.get("desc"), total=kw.get("total"), leave=False)


def logits(prompt, extra=None):
    enc = SESSION.encode(prompt)
    with torch.no_grad(), STACK.run(use_stack=True, extra=extra, prompt_len=enc["input_ids"].shape[1]):
        return SESSION.model(**enc).logits[0].float().cpu()


def main(out_path: str):
    SESSION.load(MODEL, device="cpu", dtype="float32")
    ctx, out = Ctx(), {"model": MODEL, "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                       "prompts": PROMPTS, "clean": CLEAN, "corrupt": CORRUPT, "target": TARGET, "foil": FOIL, "layer": LAYER}
    out["ids"] = {p: SESSION.encode(p)["input_ids"][0].tolist() for p in PROMPTS + [CLEAN, CORRUPT]}
    out["logits"] = {p: logits(p) for p in PROMPTS}

    print("logit lens, attention, layer statistics")
    out["lens"], out["attention"], out["stats"] = {}, {}, {}
    for p in PROMPTS:
        r = I.logit_lens(I.LensIn(prompt=p, use_stack=False), ctx)
        out["lens"][p] = {"top1_p": r["plots"][0]["data"][0]["z"], "last_top": r["data"]["last_top"]}
        out["attention"][p] = {}
        for layer in (0, LAYER, 27):
            r = I.attention(I.AttnIn(prompt=p, layer=layer, use_stack=False), ctx)
            out["attention"][p][layer] = [f["data"][0]["z"] for f in r["plots"]]          # first 16 heads
        r = I.layer_stats(I.StatsIn(prompt=p, use_stack=False), ctx)
        out["stats"][p] = r["data"]

    print("activation patching")
    base = dict(clean=CLEAN, corrupt=CORRUPT, target=TARGET, foil=FOIL, use_stack=False)
    out["patching"] = {site: C.activation_patching(C.PatchIn(site=site, **base), ctx)["data"]
                       for site in ("resid_post", "attn_out", "mlp_out")}
    out["attribution"] = C.attribution_patching(C.AttrPatchIn(verify_top=0, **base), ctx)["data"]

    print("head ablation scan, neuron attribution")
    circ = dict(prompt=CLEAN, target=TARGET, foil=FOIL, use_stack=False)
    out["heads"] = C.head_ablation_scan(C.HeadScanIn(**circ), ctx)["data"]
    out["neurons"] = C.neuron_attribution(C.NeuronIn(**circ), ctx)["data"]

    print("stack edits")
    torch.manual_seed(0)
    d, hd = SESSION.d_model, SESSION.head_dim
    vec = torch.randn(d) * 0.5
    edits = {
        "add vector": Intervention("add", LAYER, "resid_post", "all", {"vector": vec, "coef": 4.0}),
        "remove direction": Intervention("ablate_dir", LAYER, "resid_post", "all", {"vector": vec}),
        "zero neurons": Intervention("zero", LAYER, "mlp_neurons", "all", {"dims": list(range(0, 400, 3))}),
        "ablate heads": Intervention("ablate_heads", LAYER, "attn_heads", "all", {"heads": [0, 5], "mode": "zero"}),
    }
    out["vector"] = vec
    out["edits"] = {name: logits(CLEAN, [iv]) for name, iv in edits.items()}
    STACK.clear()
    ST.stack_weight_edit(ST.WeightEditIn(param=f"model.layers.{LAYER}.mlp.down_proj.weight", edits="3,7,2.5; 100,11,-4"), ctx)
    out["edits"]["weight edit"] = logits(CLEAN)
    STACK.clear()
    ST.stack_weight_mask(ST.WeightMaskIn(param=f"model.layers.{LAYER}.self_attn.o_proj.weight", threshold=0.02), ctx)
    out["edits"]["weight prune"] = logits(CLEAN)
    STACK.clear()
    ST.stack_bypass(ST.BypassIn(layers=str(LAYER), part="mlp"), ctx)
    out["edits"]["skip MLP"] = logits(CLEAN)
    STACK.clear()
    out["edits"]["removed again"] = logits(CLEAN)
    out["unedited"] = logits(CLEAN)
    out["head_dim"] = hd

    print("collected activations (the SAE training data)")
    r = S.collect_activations(S.CollectIn(dataset="country_capitals", layer=LAYER, site="resid_post", max_texts=40,
                                          name="verify_tmp"), ctx)
    aid = r["artifacts"][0]
    a = S.load_acts(aid)
    out["acts"] = {"x": a["acts"].float(), "text_idx": a["text_idx"], "token_idx": a["token_idx"], "token_id": a["token_id"],
                   "ids": a["ids"], "layer": LAYER}
    folder = Path(db.get_artifact(aid)["path"])
    db.q("DELETE FROM artifacts WHERE id=?", (aid,))
    shutil.rmtree(folder if folder.is_dir() else folder.parent, ignore_errors=True)

    torch.save(out, out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1])
