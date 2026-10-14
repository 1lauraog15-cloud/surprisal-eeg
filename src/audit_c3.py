"""Auditoría C3: robustez del resultado de altura de la GRU con aumento (congelada, semilla 2026).

No entrena nada ni elige nada: reutiliza el surprisal ya calculado y el pipeline de B3
(mismos rasgos, retardos, λ anidado y validación por piezas).
1. Dejando fuera cada pieza (las 3 repeticiones; se quita del entrenamiento y del test):
   d de AO+Mp(GRU) frente a AO, a AO+Mp(IDyOMpy) y a AO+Mp(IDyOM).
2. Dejando fuera cada sujeto: d de grupo con los 19 restantes.
3. Por pieza (descriptivo): ventaja de la GRU sobre IDyOMpy en cada pieza de test, junto con
   cuánto difieren sus surprisal de altura en esa pieza.
4. Ritmo de la semilla 2026 sin audio7 (para documentar su dependencia de esa pieza).

Uso:    python src/audit_c3.py
Salida: results/nn/c3_leave_one_piece.csv, c3_leave_one_subject.csv, c3_per_piece.csv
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
              "GRU_ritmo": R.ACOUSTIC + ["S_o_GRU", "H_o_GRU"]}

    full, lopo = [], []
    for s in range(1, 21):
        eegs, _ = F.load_eeg(s)
        for m, cols in models.items():
            st = trf.stats_by_piece(F.stack(feats, cols), eegs, pieces, lags)
            r = trf.crossval(st)[0].mean(1)                    # r por pieza de test (media de canales)
            full += [dict(subject=s, model=m, pieza=p + 1, r=v) for p, v in enumerate(r)]
            for out in range(10):                              # sin la pieza: ni entrena ni se evalúa
                keep = np.flatnonzero(st.groups != out)
                sub = trf.Stats(st.XtX[keep], st.XtY[keep], st.yy[keep], st.groups[keep])
                lopo.append(dict(subject=s, model=m, sin_pieza=out + 1, r=trf.crossval(sub)[0].mean()))
        print(f"sub{s:02d} hecho", flush=True)
    full, lopo = pd.DataFrame(full), pd.DataFrame(lopo)

    # comprobación: la media de las piezas reproduce B3/B5
    w = full.groupby(["subject", "model"]).r.mean().unstack()
    ref = pd.read_csv(F.ROOT / "results" / "b3_trf_surprisal_nn_aug.csv").pivot(index="subject", columns="model",
                                                                               values="r_mean")
    print("reproduce C2 (AO, AO+Mp de la GRU):", np.allclose(w["AO"], ref["AO"], atol=1e-6),
          np.allclose(w["GRU"], ref["AO+Mp"], atol=1e-6))

    comps = [("GRU", "AO"), ("GRU", "IDyOMpy"), ("GRU", "IDyOM"), ("GRU_ritmo", "AO")]
    rows = []
    for out, g in lopo.groupby("sin_pieza"):
        wl = g.pivot(index="subject", columns="model", values="r")
        for a, b in comps:
            d = wl[a] - wl[b]
            rows.append(dict(sin_pieza=f"audio{out}", comparacion=f"{a} − {b}", d=dz(d), mejora=int((d > 0).sum()),
                             p=wilcoxon(d).pvalue))
    lp = pd.DataFrame(rows)
    lp.to_csv(OUT / "c3_leave_one_piece.csv", index=False, float_format="%.4f")
    print("\nDejando fuera cada pieza: rango de d (y de sujetos que mejoran) en las 10 versiones")
    for c, g in lp.groupby("comparacion", sort=False):
        print(f"  {c:18s} d {g.d.min():+.2f} a {g.d.max():+.2f} | sujetos {g.mejora.min()}–{g.mejora.max()}/20 | "
              f"p máx {g.p.max():.4f} | la que más baja d: {g.loc[g.d.idxmin(), 'sin_pieza']}")

    rows = []
    for a, b in comps:
        d = w[a] - w[b]
        ds = [dz(d.drop(s)) for s in d.index]
        rows.append(dict(comparacion=f"{a} − {b}", d_completo=dz(d), d_min=min(ds), d_max=max(ds),
                         sujeto_que_mas_baja=int(d.index[int(np.argmin(ds))])))
    ls = pd.DataFrame(rows)
    ls.to_csv(OUT / "c3_leave_one_subject.csv", index=False, float_format="%.4f")
    print("\nDejando fuera cada sujeto:\n" + ls.round(2).to_string(index=False))

    # por pieza (descriptivo) y desacuerdo de surprisal de altura en esa pieza
    pp = full.pivot_table(index=["subject", "pieza"], columns="model", values="r").reset_index()
    pp["GRU_menos_IDyOMpy"] = pp["GRU"] - pp["IDyOMpy"]
    pp["GRU_menos_AO"] = pp["GRU"] - pp["AO"]
    per = pp.groupby("pieza").agg(ventaja_sobre_IDyOMpy=("GRU_menos_IDyOMpy", "mean"),
                                  sujetos_GRU_mejor=("GRU_menos_IDyOMpy", lambda x: int((x > 0).sum())),
                                  ganancia_sobre_AO=("GRU_menos_AO", "mean"))
    tabs = {n: F.note_tables("largeWestern", stim=stim, files=R.SOURCES[s]) for n, s in
            [("GRU", "nn_aug"), ("IDyOMpy", "idyompy")]}
    per["desacuerdo_surprisal_bits"] = [np.abs(tabs["GRU"][p].S_p - tabs["IDyOMpy"][p].S_p).mean() for p in range(10)]
    per.index = [f"audio{p}" for p in per.index]
    per.to_csv(OUT / "c3_per_piece.csv", float_format="%.5f")
    print("\nPor pieza (media de 20 sujetos):\n" + per.round(4).to_string())
    print(f"correlación (10 piezas) entre desacuerdo de surprisal y ventaja en EEG: "
          f"r = {np.corrcoef(per.desacuerdo_surprisal_bits, per.ventaja_sobre_IDyOMpy)[0, 1]:+.2f} (descriptivo)")


if __name__ == "__main__":
    main()
