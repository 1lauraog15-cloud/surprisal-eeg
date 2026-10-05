"""B3: ¿mejora el surprisal melódico la predicción del EEG? (pregunta 1)

Modelos (validación anidada dejando fuera piezas, src/trf.py):
  O         onsets
  O+M       onsets + S_p, H_p, S_o, H_o
  AO        envolvente, derivada, onsets                 <- línea base principal
  AO+M      AO + S_p, H_p, S_o, H_o                      <- COMPARACIÓN PRINCIPAL (decidida antes)
  AO+Mp     AO + S_p, H_p           (solo altura)
  AO+Mo     AO + S_o, H_o           (solo momento de inicio)
  AO+M_wb   AO+M con IDyOMpy entrenado sin corales (sensibilidad, D1)
M = sorpresa (S) y entropía (H) de altura (p) y de inicio (o), de IDyOMpy (B1, B2).

Control por permutación (solo la comparación principal): se barajan los valores melódicos
entre las notas de cada pieza (las 4 medidas juntas; los tiempos de las notas no cambian),
con las MISMAS permutaciones en todos los sujetos. Para cada una, ΔR = r(AO+M barajado) − r(AO).
p de grupo = (1 + nº de permutaciones con ΔR medio >= el real) / (1 + N_PERM).

Uso:    python src/run_trf_surprisal.py [--perm 100] [sujetos ...]
Salida: results/b3_trf_surprisal.csv  (r por sujeto y modelo)
        results/b3_trf_surprisal.npz  (r por canal, pesos de AO+M, ΔR nulos)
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


def build_features(stim):
    feats = F.acoustic_features(stim)
    lengths = F.n_samples(stim)
    tables = F.note_tables("largeWestern", stim=stim)
    raw = F.impulses(tables, lengths)
    feats.update(F.normalize(raw))
    wb = F.normalize(F.impulses(F.note_tables("largeWestern_wt_bach", stim=stim), lengths))
    feats.update({f"{k}_wb": v for k, v in wb.items()})
    return feats, tables, lengths, raw


def fit(feats, cols, eegs, pieces, lags):
    stats = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
    return trf.crossval(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("subjects", nargs="*", type=int)
    args = ap.parse_args()
    subjects = args.subjects or list(range(1, 21))

    stim = F.load_stim()
    pieces, lags = F.trial_pieces(stim), trf.lag_samples()
    feats, tables, lengths, raw = build_features(stim)
    rng = np.random.default_rng(SEED)        # mismas permutaciones para todos los sujetos
    perms = [[rng.permutation(len(t)) for t in tables] for _ in range(args.perm)]

    rows, r_ch, w_main, null = [], [], [], []
    for s in subjects:
        eegs, names = F.load_eeg(s)
        res = {m: fit(feats, cols, eegs, pieces, lags) for m, cols in MODELS.items()}
        for m, (r, lams, _) in res.items():
            rows.append(dict(subject=s, model=m, r_mean=r.mean(), lambda_median=np.median(lams)))
        r_ch.append(np.stack([res[m][0].mean(0) for m in MODELS]))
        w_main.append(trf.weights_by_lag(res["AO+M"][2], len(MODELS["AO+M"]), lags))

        base = res["AO"][0].mean()
        d_null = []
        for order in perms:
            shuffled = F.normalize(F.impulses(tables, lengths, order=order), ref=raw)
            d_null.append(fit({**feats, **shuffled}, MODELS["AO+M"], eegs, pieces, lags)[0].mean() - base)
        null.append(d_null)
        d_real = res["AO+M"][0].mean() - base
        p_s = (1 + (np.array(d_null) >= d_real).sum()) / (1 + len(d_null)) if d_null else np.nan
        print(f"sub{s:02d}: AO r={base:.4f} | AO+M r={res['AO+M'][0].mean():.4f} | "
              f"ΔR={d_real:+.4f} (p perm={p_s:.2f})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b3_trf_surprisal.csv", index=False, float_format="%.6f")
    np.savez(OUT / "b3_trf_surprisal.npz", subjects=np.array(subjects), models=np.array(list(MODELS)),
             ch_names=np.array(names), lags_ms=lags * 1000 / trf.FS, r_channels=np.stack(r_ch),
             features_main=np.array(MODELS["AO+M"]), w_main=np.stack(w_main), null_delta=np.array(null))
    summarize(df, np.array(null), subjects)


def summarize(df, null, subjects):
    wide = df.pivot(index="subject", columns="model", values="r_mean")
    print("\nComparaciones (ΔR = diferencia de r, media de 64 canales; Wilcoxon unilateral ΔR > 0):")
    for a, b in COMPARISONS:
        d = wide[a] - wide[b]
        p = wilcoxon(d, alternative="greater").pvalue if len(d) > 1 else np.nan
        print(f"  {a:8s} vs {b:3s}: mediana ΔR = {d.median():+.4f}; ΔR > 0 en {(d > 0).sum()}/{len(d)}; "
              f"Wilcoxon p = {p:.1e}")
    if null.size:
        d = (wide["AO+M"] - wide["AO"]).to_numpy()
        p_group = (1 + (null.mean(0) >= d.mean()).sum()) / (1 + null.shape[1])
        print(f"\nPRINCIPAL AO+M vs AO: ΔR medio real = {d.mean():+.4f}; ΔR medio con surprisal barajado = "
              f"{null.mean():+.4f} (percentil 95: {np.percentile(null.mean(0), 95):+.4f}); "
              f"p de grupo = {p_group:.3f}")
        keep = np.array(subjects) != 2
        if keep.sum() < len(keep):
            p_g2 = (1 + (null[keep].mean(0) >= d[keep].mean()).sum()) / (1 + null.shape[1])
            print(f"  sin el sujeto 2: ΔR medio = {d[keep].mean():+.4f}; p de grupo = {p_g2:.3f}")


if __name__ == "__main__":
    main()
