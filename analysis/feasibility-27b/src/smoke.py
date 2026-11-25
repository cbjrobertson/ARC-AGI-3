"""Smoke test of lm_generic on one model: structure, hidden-state indexing, logits agreement, 20k-token timing."""
import json, sys, time
import numpy as np, torch
from tokens import patch_cmlib
H, common = patch_cmlib()
import lm_generic as L

mid, rev = sys.argv[1], sys.argv[2]
out = {"model": mid, "revision": rev}
m = L.load(mid, rev)
core, emb, layers, norm, head = L.parts(m)
out["n_blocks"] = len(layers); out["d_model"] = emb.weight.shape[1]
out["layer_types"] = getattr(getattr(m.config, "text_config", m.config), "layer_types", None)
xs = H.wing().sample(512, np.random.default_rng(0))
ids = common.make_input(xs, "A", 2)
r = L.run(m, ids)
with torch.no_grad():
    o = m(input_ids=ids.cuda()[None], output_hidden_states=True, use_cache=False)
hs = o.hidden_states
lp_ref = torch.log_softmax(o.logits[0].float(), -1)[:, torch.tensor(common.GATHER_IDS).cuda()].cpu()
out["n_hidden_states"] = len(hs)
out["logp_maxabs_diff"] = float((r["logp"] - lp_ref).abs().max())
diffs = []
for row in range(len(layers) + 1):
    a = r["acts"][row].float(); b = hs[row][0].float().cpu()
    diffs.append(round(float((a - b).norm() / b.norm()), 5))
out["hook_vs_hidden_states_reldiff"] = diffs
post = norm(r["acts"][len(layers)].cuda().to(torch.bfloat16)).float().cpu()
out["last_hs_vs_postnorm_reldiff"] = float((post - hs[-1][0].float().cpu()).norm() / hs[-1][0].float().cpu().norm())
del o, hs; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
xs = H.wing().sample(20000, np.random.default_rng(1)); ids = common.make_input(xs, "A", 2)
rows = [0] + list(range(4, len(layers) + 1, 4))
t0 = time.time(); r = L.run(m, ids, rows=rows, keep=np.arange(15000, 20000)); torch.cuda.synchronize()
out["t20k_s"] = time.time() - t0; out["peak_gib_20k"] = torch.cuda.max_memory_allocated() / 2**30
p = H.wing().next_probs(H.wing().beliefs(xs)[:20000])
mt = common.lm_metrics(r["logp"], p, "A", 2)
out["kl_restr_15k_20k"] = float(mt["kl_restr"][15000:].mean()); out["off_alpha_15k_20k"] = float(mt["off_alpha_mass"][15000:].mean())
print(json.dumps(out, indent=1))
