"""Bloque C, pregunta C2 y disociación: ¿predecir mejor la música = predecir mejor el EEG?

Junta, para IDyOM (Lisp, contexto 20), IDyOMpy y las dos GRU congeladas (semilla 2026):
- predicción de la música: sorpresa media por nota en las 10 piezas (bits; C1);
- ganancia en el EEG sobre AO (envolvente + onsets) con el pipeline de B3, sin cambios:
  altura (Mp), ritmo (Mo) y las cuatro medidas (M); control con surprisal barajado;
- comparaciones pareadas entre fuentes (sujeto a sujeto) y estabilidad entre semillas.

Uso:    python src/compare_c.py   (tras evaluate_nn.py y run_trf_surprisal.py con cada fuente)
Salida: results/nn/c2_eeg.csv, c2_pairwise.csv, results/figures/c_disociacion.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SOURCES = {"IDyOM": ("_lisp_m20", "IDyOM"), "IDyOMpy": ("_idyompy", "IDyOMpy"),
           "GRU sin aumento": ("_nn_noaug", "GRU sin aumento"), "GRU con aumento": ("_nn_aug", "GRU con aumento")}
GAINS = {"Mp": ("AO+Mp", "altura"), "Mo": ("AO+Mo", "ritmo"), "M": ("AO+M", "las cuatro")}


def gains(suffix):
    w = pd.read_csv(RES / f"b3_trf_surprisal{suffix}.csv").pivot(index="subject", columns="model", values="r_mean")
    return {k: (w[m] - w["AO"]) for k, (m, _) in GAINS.items()}


def main():
    music = pd.read_csv(RES / "nn" / "c1_music_prediction.csv").pivot_table(
        index="modelo", columns="viewpoint", values="bits")
    rows, G = [], {}
    for name, (suffix, mname) in SOURCES.items():
        G[name] = gains(suffix)
        z = np.load(RES / f"b3_trf_surprisal{suffix}.npz")
        for k, (m, lab) in GAINS.items():
            d = G[name][k]
            null = z["null_delta" + ("" if k == "M" else f"_{k}")]
            real = d.loc[z["subjects"]].to_numpy()
            rows.append(dict(fuente=name, medidas=lab, musica_altura_bits=music.loc[mname, "pitch"],
                             musica_ritmo_bits=music.loc[mname, "length"], mediana_dR=d.median(), media_dR=d.mean(),
                             sujetos_mejoran=int((d > 0).sum()), p_wilcoxon=wilcoxon(d, alternative="greater").pvalue,
                             d=d.mean() / d.std(ddof=1), media_barajado=null.mean(),
                             p_grupo_barajado=(1 + (null.mean(0) >= real.mean()).sum()) / (1 + null.shape[1]),
                             d_real_vs_barajado=(real - null.mean(1)).mean() / (real - null.mean(1)).std(ddof=1)))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "nn" / "c2_eeg.csv", index=False, float_format="%.4f")
    print(t.round(4).to_string(index=False))

    pw = []
    for a, b in [("GRU con aumento", "IDyOMpy"), ("GRU sin aumento", "IDyOM"), ("GRU con aumento", "IDyOM"),
                 ("IDyOMpy", "IDyOM"), ("GRU con aumento", "GRU sin aumento")]:
        for k, (_, lab) in GAINS.items():
            x = G[a][k] - G[b][k]
            pw.append(dict(a=a, b=b, medidas=lab, media=x.mean(), mediana=x.median(), a_mejor=int((x > 0).sum()),
                           p_bilateral=wilcoxon(x).pvalue))
    pw = pd.DataFrame(pw)
    pw.to_csv(RES / "nn" / "c2_pairwise.csv", index=False, float_format="%.4f")
    print("\nDiferencia de ganancia en el EEG entre fuentes (sujeto a sujeto; Wilcoxon bilateral):")
    print(pw.round(4).to_string(index=False))
    figure(t, G)


def figure(t, G):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    colors = {"IDyOM": "#0b0b0b", "IDyOMpy": "#898781", "GRU sin aumento": "#eb6834", "GRU con aumento": "#2a78d6"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for ax, k, col, lab in [(axes[0], "Mp", "musica_altura_bits", "Altura"), (axes[1], "Mo", "musica_ritmo_bits", "Ritmo")]:
        ax.axhline(0, color="#c3c2b7", lw=1)
        for name in SOURCES:
            r = t[(t.fuente == name) & (t.medidas == GAINS[k][1])].iloc[0]
            g = G[name][k]
            ax.errorbar(r[col], g.mean(), yerr=g.std(ddof=1) / np.sqrt(len(g)), fmt="o", ms=8, color=colors[name],
                        capsize=3, lw=1.5, label=name)
        ax.invert_xaxis()
        ax.set_xlabel("Sorpresa media en Bach (bits); a la derecha, mejor")
        ax.set_ylabel("Ganancia en el EEG sobre AO (ΔR medio ± ET)")
        ax.set_title(lab, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Predecir mejor la música no implica predecir mejor el EEG", x=0.01, ha="left", fontsize=11)
    fig.savefig(RES / "figures" / "c_disociacion.png", dpi=200)


if __name__ == "__main__":
    main()
