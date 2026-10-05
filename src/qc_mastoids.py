"""Control de calidad de las mastoides (referencia de todos los canales).

Si una mastoide tiene mal contacto, su ruido pasa a los 64 canales al re-referenciar.
Para cada sujeto y trial, con el mismo filtro 1-8 Hz que el preprocesado:
- ratio_L / ratio_R: desviación típica de cada mastoide / mediana de la de los canales
  del cuero cabelludo (antes de re-referenciar).
- corr_LR: correlación entre las dos mastoides (están cerca: debería ser alta).
Se marca un trial si alguna ratio > 3 o corr_LR < 0,5 (umbrales nuestros, no del artículo).

Uso:    python src/qc_mastoids.py
Salida: results/qc_mastoids.csv
"""
import numpy as np
import pandas as pd

import preprocess as pp

RATIO_MAX, CORR_MIN = 3.0, 0.5


def main():
    rows = []
    for s in range(1, 21):
        eeg = pp.load_mat(pp.CND / f"dataSub{s}.mat")["eeg"]
        for tr in range(len(eeg.data)):
            x = np.hstack([eeg.data[tr], eeg.extChan.data[tr]]).astype(np.float64) * pp.UV_PER_UNIT
            x = pp.bandpass(x - x.mean(0))
            pad = eeg.paddingStartSample
            x = x[pad:len(x) - pad]                       # sin el relleno
            sd = x.std(0)
            scalp = np.median(sd[:64])
            rows.append(dict(subject=s, trial=tr, ratio_L=sd[64] / scalp, ratio_R=sd[65] / scalp,
                             corr_LR=np.corrcoef(x[:, 64], x[:, 65])[0, 1]))
        print(f"sub{s:02d} hecho", flush=True)

    df = pd.DataFrame(rows)
    df["flag"] = (df[["ratio_L", "ratio_R"]].max(1) > RATIO_MAX) | (df.corr_LR < CORR_MIN)
    df.to_csv(pp.ROOT / "results" / "qc_mastoids.csv", index=False, float_format="%.3f")
    summary = df.groupby("subject").agg(ratio_L=("ratio_L", "median"), ratio_R=("ratio_R", "median"),
                                        corr_LR=("corr_LR", "median"), trials_flag=("flag", "sum"))
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
