"""A4: baseline TRF for the 20 subjects, with a permutation-based chance level.

For each subject and feature set (features.FEATURE_SETS):
- real r: nested cross-validation leaving out one piece at a time (src/trf.py).
- Null: N_PERM random pairings EEG(piece p) <-> stimulus(another piece), with no piece keeping
  its own stimulus. EVERYTHING is repeated, including the choice of λ.
- p per subject = (1 + number of nulls >= real) / (1 + N_PERM).
Main measure (decided before looking at the data): mean r over the 64 channels.

Usage:  python src/run_trf_baseline.py
Output: results/a4_trf_baseline.csv   (one row per subject and feature set)
        results/a4_trf_baseline.npz   (r per channel and TRF weights, for the figures)
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import features
import trf

N_SUBJECTS, N_PERM, SEED = 20, 100, 2026
OUT = features.ROOT / "results"


def run_subject(s, feats, pieces, lags):
    rng = np.random.default_rng([SEED, s])          # each subject gets its own seed
    eegs, names = features.load_eeg(s)
    rows, extra = [], {}
    for fs_name, cols in features.FEATURE_SETS.items():
        pairs = trf.pair_stats(features.stack(feats, cols), eegs, lags)
        real = trf.permuted_stats(pairs, pieces, np.arange(features.N_PIECES), pieces)
        r, lams, W = trf.crossval(real)
        null = np.array([
            trf.crossval(trf.permuted_stats(pairs, pieces,
                                            trf.random_derangement(features.N_PIECES, rng),
                                            pieces))[0].mean()
            for _ in range(N_PERM)])
        r_mean = r.mean()
        rows.append(dict(subject=s, features=fs_name, r_mean=r_mean,
                         null_mean=null.mean(), null_p95=np.percentile(null, 95),
                         p_perm=(1 + (null >= r_mean).sum()) / (1 + N_PERM),
                         lambda_median=np.median(lams)))
        extra[f"r_{fs_name}"] = r.mean(0)                                 # [channels]
        extra[f"w_{fs_name}"] = trf.weights_by_lag(W, len(cols), lags)    # [lags x features x channels]
        extra[f"null_{fs_name}"] = null
    return rows, extra, names


def main():
    subjects = [int(a) for a in sys.argv[1:]] or range(1, N_SUBJECTS + 1)
    stim = features.load_stim()
    feats, pieces = features.acoustic_features(stim), features.trial_pieces(stim)
    lags = trf.lag_samples()

    rows, per_subject = [], []
    for s in subjects:
        r, extra, names = run_subject(s, feats, pieces, lags)
        rows += r
        per_subject.append(extra)
        print(f"sub{s:02d}: " + " | ".join(f"{x['features']} r={x['r_mean']:.3f} (p={x['p_perm']:.2f})"
                                          for x in r), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a4_trf_baseline.csv", index=False, float_format="%.5f")
    np.savez(OUT / "a4_trf_baseline.npz", subjects=np.array(list(subjects)), ch_names=np.array(names),
             lags_ms=lags * 1000 / trf.FS,
             **{k: np.stack([e[k] for e in per_subject]) for k in per_subject[0]})

    print("\nSummary across subjects (mean r over 64 channels):")
    wide = df.pivot(index="subject", columns="features", values="r_mean")
    for fs_name in features.FEATURE_SETS:
        d = df[df.features == fs_name]
        stat = wilcoxon(d.r_mean, d.null_mean, alternative="greater")
        print(f"  {fs_name:11s} median r = {d.r_mean.median():.3f} (null {d.null_mean.median():+.4f}); "
              f"subjects with p<0.05: {(d.p_perm < 0.05).sum()}/{len(d)}; "
              f"Wilcoxon real > null: p = {stat.pvalue:.1e}")
    for a, b in [("env", "onsets"), ("env+onsets", "env"), ("env+onsets", "onsets")]:
        stat = wilcoxon(wide[a], wide[b])
        print(f"  {a} vs {b}: median difference = {(wide[a] - wide[b]).median():+.4f}, "
              f"Wilcoxon p = {stat.pvalue:.1e}")


if __name__ == "__main__":
    main()
