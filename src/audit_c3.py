"""C3 audit: robustness of the pitch result of the augmented GRU (frozen, seed 2026).

Trains and selects nothing: it reuses the surprisal already computed and the B3 pipeline
(same features, lags, nested λ and piece-wise validation).
1. Leaving out each piece (its 3 repetitions; removed from both training and test):
   d of AO+Mp(GRU) against AO, against AO+Mp(IDyOMpy) and against AO+Mp(IDyOM).
2. Leaving out each subject: group d with the remaining 19.
3. Per piece (descriptive): the GRU's advantage over IDyOMpy in each test piece, next to how
   much their pitch surprisal differs in that piece.
4. Rhythm of seed 2026 without audio7 (to document how much it depends on that piece).

Usage:  python src/audit_c3.py
Output: results/nn/c3_leave_one_piece.csv, c3_leave_one_subject.csv, c3_per_piece.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import features as F
import run_trf_surprisal as R
import trf

OUT = F.ROOT / "results" / "nn"
PITCH_SOURCES = {"GRU": "nn_aug", "IDyOMpy": "idyompy", "IDyOM": "lisp_m20"}


def dz(x):
    return x.mean() / x.std(ddof=1)


def main():
    stim = F.load_stim()
    pieces, lags = F.trial_pieces(stim), trf.lag_samples()
    feats = F.acoustic_features(stim)
    for name, src in PITCH_SOURCES.items():
        f = R.build_features(stim, src)[0]
        feats.update({f"S_p_{name}": f["S_p"], f"H_p_{name}": f["H_p"]})
        if name == "GRU":
            feats.update({"S_o_GRU": f["S_o"], "H_o_GRU": f["H_o"]})
    models = {"AO": R.ACOUSTIC, **{n: R.ACOUSTIC + [f"S_p_{n}", f"H_p_{n}"] for n in PITCH_SOURCES},
              "GRU_rhythm": R.ACOUSTIC + ["S_o_GRU", "H_o_GRU"]}

    full, lopo = [], []
    for s in range(1, 21):
        eegs, _ = F.load_eeg(s)
        for m, cols in models.items():
            st = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
            r = trf.crossval(st)[0].mean(1)                    # r per test piece (mean over channels)
            full += [dict(subject=s, model=m, piece=p + 1, r=v) for p, v in enumerate(r)]
            for out in range(10):                              # without the piece: neither trained on nor tested
                keep = np.flatnonzero(st.groups != out)
                sub = trf.Stats(st.XtX[keep], st.XtY[keep], st.yy[keep], st.groups[keep])
                lopo.append(dict(subject=s, model=m, left_out=out + 1, r=trf.crossval(sub)[0].mean()))
        print(f"sub{s:02d} done", flush=True)
    full, lopo = pd.DataFrame(full), pd.DataFrame(lopo)

    # check: the mean over pieces reproduces B3/B5
    w = full.groupby(["subject", "model"]).r.mean().unstack()
    ref = pd.read_csv(F.ROOT / "results" / "b3_trf_surprisal_nn_aug.csv").pivot(index="subject", columns="model",
                                                                               values="r_mean")
    print("reproduces C2 (AO, AO+Mp of the GRU):", np.allclose(w["AO"], ref["AO"], atol=1e-6),
          np.allclose(w["GRU"], ref["AO+Mp"], atol=1e-6))

    comps = [("GRU", "AO"), ("GRU", "IDyOMpy"), ("GRU", "IDyOM"), ("GRU_rhythm", "AO")]
    rows = []
    for out, g in lopo.groupby("left_out"):
        wl = g.pivot(index="subject", columns="model", values="r")
        for a, b in comps:
            d = wl[a] - wl[b]
            rows.append(dict(left_out_piece=f"audio{out}", comparison=f"{a} − {b}", d=dz(d), improved=int((d > 0).sum()),
                             p=wilcoxon(d).pvalue))
    lp = pd.DataFrame(rows)
    lp.to_csv(OUT / "c3_leave_one_piece.csv", index=False, float_format="%.4f")
    print("\nLeaving out each piece: range of d (and of subjects improving) across the 10 versions")
    for c, g in lp.groupby("comparison", sort=False):
        print(f"  {c:18s} d {g.d.min():+.2f} to {g.d.max():+.2f} | subjects {g.improved.min()}-{g.improved.max()}/20 | "
              f"max p {g.p.max():.4f} | lowest d without: {g.loc[g.d.idxmin(), 'left_out_piece']}")

    rows = []
    for a, b in comps:
        d = w[a] - w[b]
        ds = [dz(d.drop(s)) for s in d.index]
        rows.append(dict(comparison=f"{a} − {b}", d_full=dz(d), d_min=min(ds), d_max=max(ds),
                         subject_lowering_most=int(d.index[int(np.argmin(ds))])))
    ls = pd.DataFrame(rows)
    ls.to_csv(OUT / "c3_leave_one_subject.csv", index=False, float_format="%.4f")
    print("\nLeaving out each subject:\n" + ls.round(2).to_string(index=False))

    # per piece (descriptive), and pitch-surprisal disagreement in that piece
    pp = full.pivot_table(index=["subject", "piece"], columns="model", values="r").reset_index()
    pp["GRU_minus_IDyOMpy"] = pp["GRU"] - pp["IDyOMpy"]
    pp["GRU_minus_AO"] = pp["GRU"] - pp["AO"]
    per = pp.groupby("piece").agg(advantage_over_IDyOMpy=("GRU_minus_IDyOMpy", "mean"),
                                  subjects_GRU_better=("GRU_minus_IDyOMpy", lambda x: int((x > 0).sum())),
                                  gain_over_AO=("GRU_minus_AO", "mean"))
    tabs = {n: F.note_tables("largeWestern", stim=stim, files=R.SOURCES[s]) for n, s in
            [("GRU", "nn_aug"), ("IDyOMpy", "idyompy")]}
    per["surprisal_disagreement_bits"] = [np.abs(tabs["GRU"][p].S_p - tabs["IDyOMpy"][p].S_p).mean() for p in range(10)]
    per.index = [f"audio{p}" for p in per.index]
    per.to_csv(OUT / "c3_per_piece.csv", float_format="%.5f")
    print("\nPer piece (mean of 20 subjects):\n" + per.round(4).to_string())
    print(f"correlation (10 pieces) between surprisal disagreement and EEG advantage: "
          f"r = {np.corrcoef(per.surprisal_disagreement_bits, per.advantage_over_IDyOMpy)[0, 1]:+.2f} (descriptive)")


if __name__ == "__main__":
    main()
