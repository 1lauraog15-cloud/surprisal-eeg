"""D18, exploratory (not in the plan): where does ΔS come from on the musical test sets, by interval size?
Interval x matched models (the primary cell). Output: results/d18/d18_explore_intervals.csv"""
import json

import numpy as np
import pandas as pd

import d18_intervals as M
import d_evaluate as E

split = json.loads((M.D.ROOT / "results" / "d" / "d2_split.json").read_text())
lengths = M.western_lengths(split)
sets = E.test_sets(split)
rows = []
for seed in M.SEEDS:
    models = {c: M.load_model("interval_matched", c, seed) for c in M.CORPORA}
    for t in ["Western", "Flamenco automatic", "Flamenco manual", "Same 20, automatic"]:
        for k, ch in M.as_chunks(sets[t], t, True, lengths).items():
            sf, iv = M.score(models["flamenco"], ch, "interval")
            sw, _ = M.score(models["western"], ch, "interval")
            rows.append(pd.DataFrame(dict(seed=seed, test=t, sequence=k, interval=iv, dS=sf - sw)))
d = pd.concat(rows)
d["interval_type"] = pd.cut(d.interval.abs(), E.INTERVAL_BINS, labels=E.INTERVAL_TYPES)
out = []
for (t, seed), g in d.groupby(["test", "seed"]):
    tot = g.dS.sum()
    for it, h in g.groupby("interval_type", observed=True):
        out.append(dict(test=t, seed=seed, interval_type=it, share_of_notes=len(h) / len(g),
                        dS_mean=h.dS.mean(), share_of_total_dS=h.dS.sum() / tot))
    nr = g[g.interval != 0]
    out.append(dict(test=t, seed=seed, interval_type="ALL without repetitions", share_of_notes=len(nr) / len(g),
                    dS_mean=nr.dS.mean(), share_of_total_dS=nr.dS.sum() / tot))
o = pd.DataFrame(out)
o.to_csv(M.OUT / "d18_explore_intervals.csv", index=False, float_format="%.4f")
# same-corpus wins per sequence if repetitions are left out
w = d[d.interval != 0].groupby(["test", "seed", "sequence"]).dS.mean().reset_index()
w["win"] = np.where(w.test == "Western", w.dS > 0, w.dS < 0)
with pd.option_context("display.width", 200, "display.max_rows", 200):
    print(o[o.seed == 2026].round(3).to_string(index=False))
    print("\nWins per sequence without repetitions:")
    print(w.groupby(["test", "seed"]).win.agg(["sum", "size"]).to_string())
