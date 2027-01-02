"""A virtual edge between two SAEs that read the same tensor is exact: compare it with the measured change."""
import json
from pathlib import Path

import torch
from truth_common import SESSION, STACK, iwb, load


def _sae(layer, site, scale, seed):
    from intr_wrkbnch.core import db
    from intr_wrkbnch.core.sae import SAE
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(32, 8, generator=g)
    sae = SAE(W, torch.full((8,), 5.0), torch.randn(8, 32, generator=g), torch.zeros(32),
              {"input_scale": scale, "layer": layer, "site": site})
    aid = db.add_artifact(f"s{seed}", "sae", SESSION.source, {"layer": layer, "site": site}, "")
    folder = db.artifact_dir("sae") / str(aid)
    sae.save(folder)
    db.q("UPDATE artifacts SET path=? WHERE id=?", (str(folder), aid))
    return aid, sae


def test_a_virtual_edge_is_the_target_change_per_unit_of_the_source():
    load()
    from intr_wrkbnch.core import db
    (a, src), (b, dst) = _sae(1, "resid_post", 2.0, 1), _sae(2, "resid_pre", 7.0, 2)
    r = iwb.run("feature_graph", src_sae=a, dst_sae=b, method="virtual", prompts="The cat sat on the mat", n_src=3, n_dst=3)
    g = json.loads((Path(db.get_artifact(r.artifacts[0])["path"]) / "graph.json").read_text())
    x = torch.randn(32)
    for i, f in enumerate(g["src_feats"]):
        moved = dst.encode_pre(x + src.decoder_dir(f)) - dst.encode_pre(x)
        torch.testing.assert_close(torch.tensor(g["W"][i]), moved[g["dst_feats"]].detach(), atol=1e-4, rtol=1e-4)
    STACK.clear()
