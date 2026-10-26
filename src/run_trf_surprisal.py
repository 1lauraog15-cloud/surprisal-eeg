"""B3: does melodic surprisal improve the prediction of the EEG? (question 1)

Models (nested validation leaving out whole pieces, src/trf.py):
  O         onsets
  O+M       onsets + S_p, H_p, S_o, H_o
  AO        envelope, derivative, onsets                 <- main baseline
  AO+M      AO + S_p, H_p, S_o, H_o                      <- MAIN COMPARISON (fixed in advance)
  AO+Mp     AO + S_p, H_p           (pitch only)
  AO+Mo     AO + S_o, H_o           (onset timing only)
  AO+M_wb   AO+M with IDyOMpy trained without the chorales (sensitivity check, D1)
M = surprisal (S) and entropy (H) of pitch (p) and onset timing (o), from IDyOMpy (B1, B2).

Permutation control (main comparison only): the melodic values are shuffled among the notes of
each piece (the 4 measures together; note times do not change), with the SAME permutations for
every subject. For each one, ΔR = r(shuffled AO+M) - r(AO).
Group p = (1 + number of permutations with mean ΔR >= the real one) / (1 + N_PERM).

B5: --source changes ONLY the source of surprisal (the original IDyOM instead of IDyOMpy);
everything else is identical. --perm-models also repeats the shuffled control for AO+Mp and AO+Mo.

Usage:  python src/run_trf_surprisal.py [subjects ...] [--perm 100]
                [--source idyompy|lisp_m20|lisp_mnil|nn_aug|nn_noaug|...] [--perm-models AO+M AO+Mp AO+Mo]
Output: results/b3_trf_surprisal[_<source>].csv  (r per subject and model)
        results/b3_trf_surprisal[_<source>].npz  (r per channel, AO+M weights, null ΔR)
        (no suffix only with the default options, which reproduce B3)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import features as F
import trf

ACOUSTIC = ["env", "env_deriv", "onsets"]
MODELS = {
    "O": ["onsets"],
    "O+M": ["onsets"] + F.MELODIC,
    "AO": ACOUSTIC,
    "AO+M": ACOUSTIC + F.MELODIC,
    "AO+Mp": ACOUSTIC + ["S_p", "H_p"],
    "AO+Mo": ACOUSTIC + ["S_o", "H_o"],
    "AO+M_wb": ACOUSTIC + [f"{m}_wb" for m in F.MELODIC],
}
COMPARISONS = [("AO+M", "AO"), ("O+M", "O"), ("AO+Mp", "AO"), ("AO+Mo", "AO"), ("AO+M_wb", "AO")]
SEED = 2026
OUT = F.ROOT / "results"
LISP = F.ROOT / "data" / "derived" / "idyom_lisp"
SOURCES = {"idyompy": None,                                        # B1 (default)
           **{f"lisp_{r}": {vp: LISP / f"lisp_{vp}_{r}.pickle" for vp in ("pitch", "length")}
              for r in ("m20", "mnil", "m20_ltm")},                 # original IDyOM (B5); _ltm = LTM only
           "idyompy_ltm": {vp: F.IDYOMPY / f"diag_{vp}_m20_ltm.pickle" for vp in ("pitch", "length")},
           **{f"nn_{c}{s}": {vp: F.ROOT / "data" / "derived" / "nn" / f"nn_{c}{s}_{vp}.pickle"
                             for vp in ("pitch", "length")}
              for c in ("noaug", "aug") for s in ("", "_s2027", "_s2028")}}   # frozen GRU (Block C)


def build_features(stim, source="idyompy"):
    feats = F.acoustic_features(stim)
    lengths = F.n_samples(stim)
    tables = F.note_tables("largeWestern", stim=stim, files=SOURCES[source])
    raw = F.impulses(tables, lengths)
    feats.update(F.normalize(raw))
    if source == "idyompy":
        wb = F.normalize(F.impulses(F.note_tables("largeWestern_wt_bach", stim=stim), lengths))
        feats.update({f"{k}_wb": v for k, v in wb.items()})
    return feats, tables, lengths, raw


def fit(feats, cols, eegs, pieces, lags):
    stats = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
    return trf.crossval(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--source", choices=list(SOURCES), default="idyompy")
    ap.add_argument("--perm-models", nargs="+", default=["AO+M"], choices=["AO+M", "AO+Mp", "AO+Mo"])
    ap.add_argument("subjects", nargs="*", type=int)
    args = ap.parse_args()
    subjects = args.subjects or list(range(1, 21))
    default = args.source == "idyompy" and args.perm_models == ["AO+M"]
    suffix = "" if default else f"_{args.source}"
    models = {m: c for m, c in MODELS.items() if args.source == "idyompy" or m != "AO+M_wb"}

    stim = F.load_stim()
    pieces, lags = F.trial_pieces(stim), trf.lag_samples()
    feats, tables, lengths, raw = build_features(stim, args.source)
    rng = np.random.default_rng(SEED)        # same permutations for every subject
    perms = [[rng.permutation(len(t)) for t in tables] for _ in range(args.perm)]

    rows, r_ch, w_main = [], [], []
    null = {m: [] for m in args.perm_models}
    for s in subjects:
        eegs, names = F.load_eeg(s)
        res = {m: fit(feats, cols, eegs, pieces, lags) for m, cols in models.items()}
        for m, (r, lams, _) in res.items():
            rows.append(dict(subject=s, model=m, r_mean=r.mean(), lambda_median=np.median(lams)))
        r_ch.append(np.stack([res[m][0].mean(0) for m in models]))
        w_main.append(trf.weights_by_lag(res["AO+M"][2], len(MODELS["AO+M"]), lags))

        base = res["AO"][0].mean()
        d_null = {m: [] for m in args.perm_models}
        for order in perms:
            shuffled = {**feats, **F.normalize(F.impulses(tables, lengths, order=order), ref=raw)}
            for m in args.perm_models:
                d_null[m].append(fit(shuffled, MODELS[m], eegs, pieces, lags)[0].mean() - base)
        for m in args.perm_models:
            null[m].append(d_null[m])
        d_real = res["AO+M"][0].mean() - base
        nd = np.array(d_null.get("AO+M", []))
        p_s = (1 + (nd >= d_real).sum()) / (1 + len(nd)) if len(nd) else np.nan
        print(f"sub{s:02d}: AO r={base:.4f} | AO+M r={res['AO+M'][0].mean():.4f} | "
              f"ΔR={d_real:+.4f} (p perm={p_s:.2f})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"b3_trf_surprisal{suffix}.csv", index=False, float_format="%.6f")
    nulls = {f"null_delta{'' if m == 'AO+M' else '_' + m.split('+')[1]}": np.array(v) for m, v in null.items()}
    np.savez(OUT / f"b3_trf_surprisal{suffix}.npz", subjects=np.array(subjects), models=np.array(list(models)),
             ch_names=np.array(names), lags_ms=lags * 1000 / trf.FS, r_channels=np.stack(r_ch),
             features_main=np.array(MODELS["AO+M"]), w_main=np.stack(w_main), **nulls)
    summarize(df, {m: np.array(v) for m, v in null.items()}, subjects)


def summarize(df, nulls, subjects):
    wide = df.pivot(index="subject", columns="model", values="r_mean")
    print("\nComparisons (ΔR = difference in r, mean over 64 channels; one-sided Wilcoxon ΔR > 0):")
    for a, b in [c for c in COMPARISONS if c[0] in wide]:
        d = wide[a] - wide[b]
        p = wilcoxon(d, alternative="greater").pvalue if len(d) > 1 else np.nan
        print(f"  {a:8s} vs {b:3s}: median ΔR = {d.median():+.4f}; ΔR > 0 in {(d > 0).sum()}/{len(d)}; "
              f"Wilcoxon p = {p:.1e}")
    for m, null in nulls.items():
        if not null.size:
            continue
        d = (wide[m] - wide["AO"]).to_numpy()
        p_group = (1 + (null.mean(0) >= d.mean()).sum()) / (1 + null.shape[1])
        print(f"\n{m} vs AO: real mean ΔR = {d.mean():+.4f}; mean ΔR with shuffled surprisal = "
              f"{null.mean():+.4f} (95th percentile: {np.percentile(null.mean(0), 95):+.4f}); "
              f"group p = {p_group:.3f}")
        keep = np.array(subjects) != 2
        if keep.sum() < len(keep):
            p_g2 = (1 + (null[keep].mean(0) >= d[keep].mean()).sum()) / (1 + null.shape[1])
            print(f"  without subject 2: mean ΔR = {d[keep].mean():+.4f}; group p = {p_g2:.3f}")


if __name__ == "__main__":
    main()
