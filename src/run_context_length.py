"""B7: does the result change with IDyOMpy's context length (-m 5, 10, 20)?

Kern et al. (2022) found that the surprisal that best predicts brain activity uses a short
context (5-10 notes). Here, for each maximum order m (largeWestern corpus):
- music prediction: mean surprisal per note (S_p and S_o; lower means better prediction);
- EEG prediction: ΔR for AO -> AO+M and for AO -> AO+Mp (pitch only), piece-wise validation.
No permutations: this is a descriptive sensitivity analysis.

Usage:  python src/run_context_length.py   (needs run_idyompy.sh to have been run with each m)
Output: results/b7_context_length.csv
"""
import pandas as pd
from scipy.stats import wilcoxon

import features as F
import trf

ORDERS = [5, 10, 20]
ACOUSTIC = ["env", "env_deriv", "onsets"]
OUT = F.ROOT / "results"


def main():
    stim = F.load_stim()
    pieces, lags, lengths = F.trial_pieces(stim), trf.lag_samples(), F.n_samples(stim)
    feats = F.acoustic_features(stim)
    for m in ORDERS:
        tables = F.note_tables("largeWestern", max_order=m, stim=stim)
        allv = pd.concat(tables)
        print(f"m={m:2d}: mean surprisal per note S_p = {allv.S_p.mean():.3f} bits, S_o = {allv.S_o.mean():.3f} bits")
        feats.update({f"{k}_m{m}": v for k, v in F.normalize(F.impulses(tables, lengths)).items()})

    models = {"AO": ACOUSTIC}
    for m in ORDERS:
        models[f"AO+M_m{m}"] = ACOUSTIC + [f"{k}_m{m}" for k in F.MELODIC]
        models[f"AO+Mp_m{m}"] = ACOUSTIC + [f"S_p_m{m}", f"H_p_m{m}"]

    rows = []
    for s in range(1, 21):
        eegs, _ = F.load_eeg(s)
        for name, cols in models.items():
            stats = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
            rows.append(dict(subject=s, model=name, r_mean=trf.crossval(stats)[0].mean()))
        print(f"sub{s:02d} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b7_context_length.csv", index=False, float_format="%.6f")
    w = df.pivot(index="subject", columns="model", values="r_mean")
    print("\nImprovement over AO (piece-wise validation):")
    for m in ORDERS:
        for kind in ["AO+M", "AO+Mp"]:
            d = w[f"{kind}_m{m}"] - w["AO"]
            print(f"  m={m:2d} {kind:5s}: median ΔR = {d.median():+.4f}; mean {d.mean():+.4f}; "
                  f"improves in {(d > 0).sum()}/20; Wilcoxon p = {wilcoxon(d, alternative='greater').pvalue:.2f}; "
                  f"d = {d.mean() / d.std(ddof=1):+.2f}")


if __name__ == "__main__":
    main()
