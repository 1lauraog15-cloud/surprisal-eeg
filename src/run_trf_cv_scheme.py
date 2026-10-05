"""B3 (secundario): ¿depende el efecto del surprisal de la línea base y de cómo se valida?

Réplica del diseño de Di Liberto et al. (2020) frente al nuestro:
- Modelos: A (envolvente + derivada; la línea base del artículo), A+M (su comparación),
  A+O (= AO, nuestra línea base) y A+O+M (nuestra comparación principal).
- Validación: 'pieza' (deja fuera una pieza con sus 3 repeticiones; la nuestra) y
  'trial' (deja fuera un trial, como el artículo: las otras 2 repeticiones de la misma
  pieza, con el mismo estímulo, quedan en el entrenamiento). λ se elige siempre con
  validación interna del mismo tipo.
Sin permutaciones: es un análisis descriptivo de sensibilidad.

Uso:    python src/run_trf_cv_scheme.py [sujetos ...]
Salida: results/b3_cv_scheme.csv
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
            for scheme, groups in [("pieza", pieces), ("trial", np.arange(len(eegs)))]:
                stats.groups = np.asarray(groups)
                rows.append(dict(subject=s, model=model, cv=scheme, r_mean=trf.crossval(stats)[0].mean()))
        print(f"sub{s:02d} hecho", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b3_cv_scheme.csv", index=False, float_format="%.6f")
    for scheme in ["pieza", "trial"]:
        wide = df[df.cv == scheme].pivot(index="subject", columns="model", values="r_mean")
        print(f"\nValidación por {scheme}: mediana r " +
              ", ".join(f"{m} {wide[m].median():.4f}" for m in MODELS))
        for a, b in COMPARISONS:
            d = wide[a] - wide[b]
            p = wilcoxon(d, alternative="greater").pvalue if len(d) > 1 else np.nan
            print(f"  {a:6s} vs {b:4s}: mediana ΔR = {d.median():+.4f}; ΔR > 0 en {(d > 0).sum()}/{len(d)}; "
                  f"Wilcoxon p = {p:.1e}")


if __name__ == "__main__":
    main()
