"""B3 (secondary): does the surprisal effect depend on the baseline and on how it is validated?

The design of Di Liberto et al. (2020) replicated next to ours:
- Models: A (envelope + derivative; the paper's baseline), A+M (the paper's comparison),
  A+O (= AO, our baseline) and A+O+M (our main comparison).
- Validation: 'piece' (leaves out one piece with its 3 repetitions; ours) and 'trial'
  (leaves out one trial, as in the paper: the other 2 repetitions of the same piece, with the
  same stimulus, stay in training). λ is always chosen by inner validation of the same kind.
No permutations: this is a descriptive sensitivity analysis.

Usage:  python src/run_trf_cv_scheme.py [subjects ...]
Output: results/b3_cv_scheme.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import features as F
import trf

A = ["env", "env_deriv"]
MODELS = {"A": A, "A+M": A + F.MELODIC, "A+O": A + ["onsets"], "A+O+M": A + ["onsets"] + F.MELODIC}
COMPARISONS = [("A+M", "A"), ("A+O", "A"), ("A+O+M", "A+O"), ("A+M", "A+O")]
OUT = F.ROOT / "results"


def main():
    subjects = [int(a) for a in sys.argv[1:]] or list(range(1, 21))
    stim = F.load_stim()
    pieces, lags = F.trial_pieces(stim), trf.lag_samples()
    feats = {**F.acoustic_features(stim), **F.melodic_features(stim)}

    rows = []
    for s in subjects:
        eegs, _ = F.load_eeg(s)
        for model, cols in MODELS.items():
            stats = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
            for scheme, groups in [("piece", pieces), ("trial", np.arange(len(eegs)))]:
                stats.groups = np.asarray(groups)
                rows.append(dict(subject=s, model=model, cv=scheme, r_mean=trf.crossval(stats)[0].mean()))
        print(f"sub{s:02d} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b3_cv_scheme.csv", index=False, float_format="%.6f")
    for scheme in ["piece", "trial"]:
        wide = df[df.cv == scheme].pivot(index="subject", columns="model", values="r_mean")
        print(f"\n{scheme.capitalize()}-wise validation: median r " +
              ", ".join(f"{m} {wide[m].median():.4f}" for m in MODELS))
        for a, b in COMPARISONS:
            d = wide[a] - wide[b]
            p = wilcoxon(d, alternative="greater").pvalue if len(d) > 1 else np.nan
            print(f"  {a:6s} vs {b:4s}: median ΔR = {d.median():+.4f}; ΔR > 0 in {(d > 0).sum()}/{len(d)}; "
                  f"Wilcoxon p = {p:.1e}")


if __name__ == "__main__":
    main()
