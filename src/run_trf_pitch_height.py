"""D17: does the pitch-surprise gain survive a pitch-height control in the baseline?

Same pipeline as B3 (src/run_trf_surprisal.py): nested validation leaving out whole pieces,
a single ridge penalty, the same lags. Two pitch-height controls are added to the baseline:
  H  very high / very low notes (above the 90th / below the 10th percentile of all notes),
     two binary impulse regressors, as in Kern et al. (2022)       <- primary
  P  the MIDI pitch of each note, centred, as impulse heights       <- secondary
Models: AO, AO+Mp, AOH, AOH+Mp, AOP, AOP+Mp, AOH+M.
Surprisal sources: IDyOMpy (primary), the original IDyOM (lisp_m20), the augmented GRU (nn_aug).

Usage:  python src/run_trf_pitch_height.py [subjects ...]
Output: results/d17_pitch_height.csv  (r per subject, source and model)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import features as F
import trf
from run_trf_surprisal import ACOUSTIC, SOURCES, fit

SOURCES_D17 = ["idyompy", "lisp_m20", "nn_aug"]
MP = ["S_p", "H_p"]
MODELS = {
    "AO": ACOUSTIC,
    "AO+Mp": ACOUSTIC + MP,
    "AOH": ACOUSTIC + ["high", "low"],
    "AOH+Mp": ACOUSTIC + ["high", "low"] + MP,
    "AOP": ACOUSTIC + ["pitch_c"],
    "AOP+Mp": ACOUSTIC + ["pitch_c"] + MP,
    "AOH+M": ACOUSTIC + ["high", "low"] + F.MELODIC,
}
OUT = F.ROOT / "results"


def height_features(tables, lengths):
    """Impulses for very high / very low notes and for the centred pitch."""
    allp = np.concatenate([t["pitch"].to_numpy(float) for t in tables])
    hi, lo, mu = np.percentile(allp, 90), np.percentile(allp, 10), allp.mean()
    tabs = []
    for t in tables:
        t = t.copy()
        p = t["pitch"].to_numpy(float)
        t["high"], t["low"], t["pitch_c"] = (p > hi).astype(float), (p < lo).astype(float), p - mu
        tabs.append(t)
    raw = F.impulses(tabs, lengths, names=["high", "low", "pitch_c"])
    return F.normalize(raw), dict(p90=hi, p10=lo, mean=mu,
                                  n_high=int((allp > hi).sum()), n_low=int((allp < lo).sum()), n=len(allp))


def dz(d):
    return d.mean() / d.std(ddof=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", type=int)
    args = ap.parse_args()
    subjects = args.subjects or list(range(1, 21))

    stim = F.load_stim()
    pieces, lags, lengths = F.trial_pieces(stim), trf.lag_samples(), F.n_samples(stim)
    acoustic = F.acoustic_features(stim)
    feats_by_source = {}
    for src in SOURCES_D17:
        tables = F.note_tables("largeWestern", stim=stim, files=SOURCES[src])
        height, info = height_features(tables, lengths)
        feats_by_source[src] = {**acoustic, **F.normalize(F.impulses(tables, lengths)), **height}
    print("pitch-height thresholds:", info, flush=True)

    rows = []
    for s in subjects:
        eegs, _ = F.load_eeg(s)
        for src, feats in feats_by_source.items():
            for m, cols in MODELS.items():
                if src != "idyompy" and m in ("AO", "AOH", "AOP"):
                    continue                      # baselines do not depend on the source
                r = fit(feats, cols, eegs, pieces, lags)[0].mean()
                rows.append(dict(subject=s, source=src, model=m, r_mean=r))
        print(f"sub{s:02d} done", flush=True)
    df = pd.DataFrame(rows)
    base = df[df.source == "idyompy"]
    df = pd.concat([df] + [base[base.model.isin(["AO", "AOH", "AOP"])].assign(source=src)
                           for src in SOURCES_D17 if src != "idyompy"])
    df.to_csv(OUT / "d17_pitch_height.csv", index=False, float_format="%.6f")
    summarize(df)


def summarize(df):
    print("\nEffect sizes over 20 listeners (dz; one-sided Wilcoxon ΔR > 0):")
    for src in SOURCES_D17:
        w = df[df.source == src].pivot(index="subject", columns="model", values="r_mean")
        for a, b in [("AO+Mp", "AO"), ("AOH+Mp", "AOH"), ("AOP+Mp", "AOP"), ("AOH+M", "AOH"), ("AOH", "AO"), ("AOP", "AO")]:
            if a in w and b in w:
                d = w[a] - w[b]
                print(f"  {src:9s} {a:7s} vs {b:4s}: dz = {dz(d):+.2f}; mean ΔR = {d.mean():+.4f}; "
                      f">0 in {(d > 0).sum()}/{len(d)}; p = {wilcoxon(d, alternative='greater').pvalue:.3f}")
    gain = {}
    for src in SOURCES_D17:
        w = df[df.source == src].pivot(index="subject", columns="model", values="r_mean")
        gain[src] = {"AO": w["AO+Mp"] - w["AO"], "AOH": w["AOH+Mp"] - w["AOH"]}
    print("\nDissociation (pitch gain of the augmented GRU minus another source, per listener):")
    for other in ("idyompy", "lisp_m20"):
        for b in ("AO", "AOH"):
            d = gain["nn_aug"][b] - gain[other][b]
            print(f"  nn_aug − {other:8s} over {b:3s}: better in {(d > 0).sum()}/{len(d)}; dz = {dz(d):+.2f}")


if __name__ == "__main__":
    main()
