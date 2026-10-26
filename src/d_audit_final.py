"""Block D, final audit: checks the register decomposition on Bach and its stability across
seeds, and the cross-prediction matrix, using only outputs that are already saved.

It loads and trains no model: it reads results/d/d8_bach_notes.csv (per-note surprisal of the
6 frozen GRUs), d6_matrix.csv, d6_specificity.csv, d2_split.json and the source data.

Usage:  python src/d_audit_final.py
Output: results/d/d10_register_audit.csv, d10_seed_stability.csv
"""
import json

import numpy as np
import pandas as pd

import d_audit as A
import nn_data as D

OUT = D.ROOT / "results" / "d"
SEEDS = [2026, 2027, 2028]


def augmented_support(seqs):
    """Pitches seen after the −6..+5 augmentation, and whether they form a range without gaps."""
    obs = {int(p) + k for s in seqs for p in s for k in range(-6, 6)}
    return obs, obs == set(range(min(obs), max(obs) + 1))


def main():
    split = json.loads((OUT / "d2_split.json").read_text())
    b = pd.read_csv(OUT / "d8_bach_notes.csv")
    bach = D.load_test()

    # 1. the same 7,839 notes, aligned with the pieces
    n_bach = sum(len(v[0]) for v in bach.values())
    aligned = all((b[b.piece == k].pitch.to_numpy() == v[0]).all() for k, v in bach.items())
    print(f"Notes in d8_bach_notes: {len(b)}; in the Bach MIDI files: {n_bach}; pitches aligned: {aligned}")
    assert len(b) == n_bach and aligned and b.notna()[[f"dS_{s}" for s in SEEDS]].all().all()

    # 2. definition of the common support: min–max range or the set of pitches actually seen?
    c100, _ = A.load_flamenco()
    west = D.load_train()
    obs_f, contig_f = augmented_support([c100[k].pitch.values for k in split["flamenco"]["train"]])
    obs_w, contig_w = augmented_support([west[k][0] for k in split["western"]["train"]])
    lo, hi = split["common_support"]
    inter = obs_f & obs_w
    print(f"Saved support (range): {lo}–{hi}. Pitches seen after augmentation: flamenco "
          f"{min(obs_f)}–{max(obs_f)}, no gaps = {contig_f}; Western {min(obs_w)}–{max(obs_w)}, no gaps = "
          f"{contig_w}; intersection {min(inter)}–{max(inter)}, same as the range = {inter == set(range(lo, hi + 1))}")
    in_obs = b.pitch.isin(inter)
    assert (in_obs == b.common_support).all(), "the range and the observed set disagree"

    fp = np.concatenate([c100[k].pitch.values for k in split["flamenco"]["train"]])
    c_lo, c_hi = (int(np.percentile(fp, q)) for q in (1, 99))
    groups = {"all Bach": np.ones(len(b), bool), "common support": b.common_support.to_numpy(),
              "outside support": ~b.common_support.to_numpy(),
              f"flamenco core ({c_lo}–{c_hi})": b.pitch.between(c_lo, c_hi).to_numpy(),
              f"edge ({c_hi + 1}–{hi})": b.pitch.between(c_hi + 1, hi).to_numpy()}

    # 3. decomposition by group and seed: N, mean, sum, signed and absolute share
    rows = []
    for s in SEEDS:
        d = b[f"dS_{s}"].to_numpy()
        for g, m in groups.items():
            rows.append(dict(seed=s, group=g, notes=int(m.sum()), S_western=b[f"S_western_{s}"][m].mean(),
                             S_flamenco=b[f"S_flamenco_{s}"][m].mean(), dS_mean=d[m].mean(), dS_sum=d[m].sum(),
                             share_signed=d[m].sum() / d.sum(), share_absolute=np.abs(d[m]).sum() / np.abs(d).sum()))
    ra = pd.DataFrame(rows)
    ra.to_csv(OUT / "d10_register_audit.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print("\n" + ra.round(3).to_string(index=False))
    for s, g in ra.groupby("seed"):            # the weighted means give back the overall mean
        parts = g[g.group.isin(["common support", "outside support"])]
        parts3 = g[g.group.str.startswith(("flamenco core", "edge", "outside"))]
        tot = g[g.group == "all Bach"].iloc[0]
        print(f"seed {s}: weighted mean (support + outside) = {(parts.notes * parts.dS_mean).sum() / parts.notes.sum():.4f}, "
              f"(core + edge + outside) = {(parts3.notes * parts3.dS_mean).sum() / parts3.notes.sum():.4f}, "
              f"overall = {tot.dS_mean:.4f}")

    # 4. stability across seeds (compact table)
    piv = ra.pivot(index="seed", columns="group", values="dS_mean")
    st = pd.DataFrame({"S_western_Bach": ra[ra.group == "all Bach"].set_index("seed").S_western,
                       "S_flamenco_Bach": ra[ra.group == "all Bach"].set_index("seed").S_flamenco,
                       "dS_global": piv["all Bach"], "dS_common_support": piv["common support"],
                       "share_outside_signed": ra[ra.group == "outside support"].set_index("seed").share_signed,
                       "dS_core": piv[[c for c in piv if c.startswith("flamenco core")][0]]})
    st.to_csv(OUT / "d10_seed_stability.csv", float_format="%.4f")
    print("\nStability across seeds:\n" + st.round(3).to_string())

    # 5. cross matrix by seed and per-sequence specificity (already computed in d_evaluate.py)
    mx = pd.read_csv(OUT / "d6_matrix.csv")
    tests = ["Western", "Flamenco automatic", "Flamenco manual"]
    print("\nCross matrix (bits/note) and winner for each seed:")
    for s in SEEDS:
        m = mx[mx.seed == s].pivot(index="test", columns="model", values="bits").loc[tests]
        print(f"  {s}: " + "; ".join(f"{t}: wes {r.Western:.3f}, fla {r.Flamenco:.3f} -> "
                                     f"{'Western' if r.Western < r.Flamenco else 'flamenco'}"
                                     for t, r in m.iterrows()))
    sp = pd.read_csv(OUT / "d6_specificity.csv")
    sp = sp[sp.test.isin(tests)]
    print("\nSequences where the model trained on the same corpus wins:")
    for _, r in sp.iterrows():
        own = r.sequences_dS_positive if r.test == "Western" else r.sequences - r.sequences_dS_positive
        print(f"  seed {r.seed} {r.test}: {int(own)}/{int(r.sequences)} (mean ΔS per sequence {r.dS_mean:+.3f})")

    # 6. units of the flamenco test set: singers
    tr = pd.read_csv(OUT / "d2_split_tracks.csv")
    m2m = A.meta(A.RAW / "cante2midi" / "cante2midi_meta.xml", "musicBrainz")
    print(f"\nAutomatic flamenco test: {(tr.set == 'test').sum()} tracks from {tr.singer[tr.set == 'test'].nunique()} "
          f"singers; manual test: 20 recordings from {m2m.artist.str.lower().nunique()} singers")


if __name__ == "__main__":
    main()
