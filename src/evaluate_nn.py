"""Bloque C, pregunta C1: la red congelada frente a IDyOMpy e IDyOM en las 10 piezas de Bach.

Solo se ejecuta después de train_nn.py (modelos y selección ya fijados, D11). Nada de aquí
cambia la red. Pasos:
1. Surprisal y entropía por nota de las GRU elegidas (y de las otras semillas, para estabilidad);
   se guardan en el formato de B1 para el pipeline del EEG. Ritmo: 1.ª nota = 0 (D7).
2. Predicción de la música: sorpresa media por nota (bits) por pieza; Wilcoxon pareado (10 piezas).
3. Acuerdo nota a nota con IDyOMpy e IDyOM (Pearson, Spearman).
4. Desacuerdos: ¿se concentran en el registro agudo, las repeticiones, los saltos grandes,
   los intervalos raros o el principio de las piezas?

Uso:    python src/evaluate_nn.py
Salida: data/derived/nn/nn_<cond>[_s<semilla>]_<pitch|length>.pickle
        results/nn/c1_music_prediction.csv, c1_agreement.csv, c1_disagreements.csv
        results/figures/c_*.png
"""
import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr, wilcoxon

import nn_data as D
from nn_model import VOCAB, SeqGRU, surprisal

NN, RES = D.ROOT / "data" / "derived" / "nn", D.ROOT / "results"
IDYOMPY, LISP = D.ROOT / "data" / "derived" / "idyompy", D.ROOT / "data" / "derived" / "idyom_lisp"
PIECES = [f"audio{k}" for k in range(1, 11)]
STREAM_VP = {"pitch": "pitch", "rhythm": "length"}        # nombre del flujo -> nombre en B1
REFERENCES = {                                             # surprisal ya calculado en B1/B5
    "IDyOMpy": IDYOMPY / "largeWestern_{vp}_m20.pickle",
    "IDyOMpy sin aumento": IDYOMPY / "diag_{vp}_m20_noaug.pickle",
    "IDyOMpy solo LTM": IDYOMPY / "diag_{vp}_m20_ltm.pickle",
    "IDyOMpy sin aumento, solo LTM": IDYOMPY / "diag_{vp}_m20_noaug_ltm.pickle",
    "IDyOM": LISP / "lisp_{vp}_m20.pickle",
    "IDyOM solo LTM": LISP / "lisp_{vp}_m20_ltm.pickle",
}
CAP = 40.0                                                 # IDyOMpy con p = 0 (D5): 40 bits, como en B5


def load_model(stream, cond, hidden, seed):
    ck = torch.load(RES / "nn" / "models" / f"{stream}_{cond}_h{hidden}_s{seed}.pt")   # congelados
    m = SeqGRU(VOCAB[stream], hidden=hidden)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def nn_results(test, selection):
    """dict (condición, semilla) -> {vp: {pieza: [IC, H]}}, y los guarda como pickles."""
    out = {}
    for cond in ["noaug", "aug"]:
        for seed in [2026, 2027, 2028]:
            res = {}
            for stream, vp in STREAM_VP.items():
                m = load_model(stream, cond, selection[f"{stream}_{cond}"]["hidden"], seed)
                res[vp] = {}
                for name, (p, i) in test.items():
                    if stream == "pitch":
                        ic, h = surprisal(m, p)
                    else:
                        ic, h = (np.concatenate([[0.0], v]) for v in surprisal(m, i[1:]))
                    res[vp][name] = [list(map(float, ic)), list(map(float, h))]
                tag = f"nn_{cond}" + ("" if seed == 2026 else f"_s{seed}")
                with open(NN / f"{tag}_{vp}.pickle", "wb") as f:
                    pickle.dump(res[vp], f)
            out[(cond, seed)] = res
    return out


def per_note(res_vp, vp):
    """Vector de IC de todas las notas (en ritmo, sin la 1.ª nota de cada pieza)."""
    s = 1 if vp == "length" else 0
    return np.concatenate([np.minimum(np.asarray(res_vp[n][0], float)[s:], CAP) for n in PIECES])


def per_piece(res_vp, vp):
    s = 1 if vp == "length" else 0
    return np.array([np.minimum(np.asarray(res_vp[n][0], float)[s:], CAP).mean() for n in PIECES])


def main():
    selection = json.loads((RES / "nn" / "selection.json").read_text())
    test = D.load_test()
    for n in PIECES:                                          # mismo orden de notas que el EEG
        assert (test[n][0] == pd.read_csv(D.ROOT / "data" / "derived" / "notes" / f"{n}.csv").pitch).all()
    nn = nn_results(test, selection)
    refs = {name: {vp: pickle.load(open(str(path).format(vp=vp), "rb")) for vp in STREAM_VP.values()}
            for name, path in REFERENCES.items()}
    models = {"GRU sin aumento": nn[("noaug", 2026)], "GRU con aumento": nn[("aug", 2026)], **refs}

    # 1) predicción de la música
    rows = []
    for vp in STREAM_VP.values():
        for name, res in models.items():
            for piece, v in zip(PIECES, per_piece(res[vp], vp)):
                rows.append(dict(viewpoint=vp, modelo=name, pieza=piece, bits=v))
        for cond in ["noaug", "aug"]:
            for seed in [2027, 2028]:
                for piece, v in zip(PIECES, per_piece(nn[(cond, seed)][vp], vp)):
                    rows.append(dict(viewpoint=vp, modelo=f"GRU {'con' if cond == 'aug' else 'sin'} aumento s{seed}",
                                     pieza=piece, bits=v))
    mp = pd.DataFrame(rows)
    mp.to_csv(RES / "nn" / "c1_music_prediction.csv", index=False, float_format="%.4f")
    print("Sorpresa media por nota (media de las 10 piezas, bits):")
    print(mp.pivot_table(index="modelo", columns="viewpoint", values="bits").round(3).to_string())
    pairs = [("GRU sin aumento", "IDyOM"), ("GRU sin aumento", "IDyOM solo LTM"),
             ("GRU sin aumento", "IDyOMpy sin aumento"), ("GRU sin aumento", "IDyOMpy sin aumento, solo LTM"),
             ("GRU con aumento", "IDyOMpy"), ("GRU con aumento", "IDyOMpy solo LTM"),
             ("GRU con aumento", "IDyOM"), ("GRU con aumento", "GRU sin aumento")]
    print("\nComparaciones pareadas (10 piezas; diferencia = GRU − referencia, negativo = la GRU predice mejor):")
    for vp in STREAM_VP.values():
        w = mp[mp.viewpoint == vp].pivot(index="pieza", columns="modelo", values="bits")
        for a, b in pairs:
            d = w[a] - w[b]
            print(f"  {vp:6s} {a} vs {b}: media {d.mean():+.3f} bits; GRU mejor en {(d < 0).sum()}/10; "
                  f"Wilcoxon p = {wilcoxon(d).pvalue:.3f}")

    # 2) acuerdo nota a nota
    ag = []
    for vp in STREAM_VP.values():
        for a in ["GRU sin aumento", "GRU con aumento"]:
            for b in ["IDyOMpy", "IDyOM", "IDyOM solo LTM", "GRU sin aumento"]:
                if a == b:
                    continue
                x, y = per_note(models[a][vp], vp), per_note(models[b][vp], vp)
                ag.append(dict(viewpoint=vp, a=a, b=b, pearson=pearsonr(x, y)[0], spearman=spearmanr(x, y)[0]))
    ag = pd.DataFrame(ag)
    ag.to_csv(RES / "nn" / "c1_agreement.csv", index=False, float_format="%.3f")
    print("\nAcuerdo nota a nota:\n" + ag.round(3).to_string(index=False))

    disagreements(models, test)
    figures(models, mp)


def disagreements(models, test):
    """Diferencia GRU − IDyOM nota a nota, según rasgos de la nota (descriptivo)."""
    corpus = D.load_train()
    train_ioi = np.concatenate([i[1:] for _, i in corpus.values()])
    ioi_freq = {v: c / len(train_ioi) for v, c in zip(*np.unique(train_ioi, return_counts=True))}
    rows = []
    for name, (p, i) in test.items():
        for vp, (a, b) in [("pitch", ("GRU sin aumento", "IDyOM")), ("pitch", ("GRU con aumento", "IDyOMpy")),
                           ("length", ("GRU sin aumento", "IDyOM")), ("length", ("GRU con aumento", "IDyOMpy"))]:
            x = np.minimum(np.asarray(models[a][vp][name][0]), CAP)
            y = np.minimum(np.asarray(models[b][vp][name][0]), CAP)
            for k in range(1, len(p)):
                rows.append(dict(viewpoint=vp, comparacion=f"{a} − {b}", pieza=name, nota=k, dif=x[k] - y[k],
                                 agudo=p[k] >= 85, repetida=p[k] == p[k - 1],
                                 salto_grande=abs(int(p[k]) - int(p[k - 1])) > 7, principio=k < 20,
                                 intervalo_raro=ioi_freq.get(i[k], 0) < 0.01))
    df = pd.DataFrame(rows)
    feats = ["agudo", "repetida", "salto_grande", "principio", "intervalo_raro"]
    summ = []
    for (vp, comp), g in df.groupby(["viewpoint", "comparacion"]):
        big = g[g.dif.abs() > 2]
        for f in feats:
            summ.append(dict(viewpoint=vp, comparacion=comp, rasgo=f, pct_notas=100 * g[f].mean(),
                             pct_en_desacuerdos=100 * big[f].mean() if len(big) else np.nan,
                             dif_media_con=g[g[f]].dif.mean(), dif_media_sin=g[~g[f]].dif.mean(),
                             n_desacuerdos=len(big)))
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "nn" / "c1_disagreements.csv", index=False, float_format="%.3f")
    print("\nDesacuerdos (|dif| > 2 bits) según rasgos de la nota:")
    print(summ.round(2).to_string(index=False))


def figures(models, mp):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    # dispersión GRU frente a IDyOM / IDyOMpy
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 9), layout="constrained")
    for row, vp, lab in [(0, "pitch", "Altura"), (1, "length", "Ritmo")]:
        for col, (a, b) in enumerate([("GRU sin aumento", "IDyOM"), ("GRU con aumento", "IDyOMpy")]):
            ax = axes[row, col]
            x, y = per_note(models[b][vp], vp), per_note(models[a][vp], vp)
            lim = [0, max(x.max(), y.max()) * 1.03]
            ax.plot(lim, lim, color="#898781", lw=1)
            ax.scatter(x, y, s=5, alpha=0.25, lw=0, color="#2a78d6")
            ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
            ax.set_xlabel(f"{b} (bits)"), ax.set_ylabel(f"{a} (bits)")
            ax.set_title(f"{lab}: r = {pearsonr(x, y)[0]:.2f}", loc="left", fontsize=10)
    fig.suptitle("Surprisal nota a nota: red neuronal frente a IDyOM (línea gris = identidad)", x=0.01, ha="left")
    fig.savefig(RES / "figures" / "c_scatter_gru_vs_idyom.png", dpi=200)

    # predicción de la música por modelo (media de 10 piezas ± piezas)
    order = ["IDyOM", "IDyOM solo LTM", "IDyOMpy sin aumento", "IDyOMpy", "GRU sin aumento", "GRU con aumento"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, vp, lab in [(axes[0], "pitch", "Altura"), (axes[1], "length", "Ritmo")]:
        w = mp[mp.viewpoint == vp].pivot(index="pieza", columns="modelo", values="bits")[order]
        for j, m in enumerate(order):
            ax.scatter(np.full(10, j), w[m], s=14, color="#c3c2b7", zorder=2)
            ax.hlines(w[m].mean(), j - 0.3, j + 0.3, color="#2a78d6" if "GRU" in m else "#0b0b0b", lw=2.5, zorder=3)
        ax.set_xticks(range(len(order)), [o.replace(" ", "\n", 1) for o in order], fontsize=8)
        ax.set_ylabel("Sorpresa media por nota (bits; menos = mejor)"), ax.set_title(lab, loc="left")
    fig.suptitle("Predicción de las 10 piezas de Bach (puntos = piezas; raya = media)", x=0.01, ha="left")
    fig.savefig(RES / "figures" / "c_music_prediction.png", dpi=200)

    # curvas de entrenamiento de los modelos elegidos
    curves = pd.read_csv(RES / "nn" / "curves.csv")
    sel = json.loads((RES / "nn" / "selection.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), layout="constrained", sharey=False)
    for ax, key in zip(axes, ["pitch_noaug", "pitch_aug", "rhythm_noaug", "rhythm_aug"]):
        c = curves[curves.tag == f"{key}_h{sel[key]['hidden']}_s2026"]
        ax.plot(c.epoch, c.train_bits, color="#898781", label="entrenamiento")
        ax.plot(c.epoch, c.val_bits, color="#2a78d6", label="validación")
        ax.axvline(c.loc[c.val_bits.idxmin(), "epoch"], color="#c3c2b7", lw=1)
        ax.set_title(f"{key} (h{sel[key]['hidden']}, s2026)", fontsize=9, loc="left"), ax.set_xlabel("época")
    axes[0].set_ylabel("bits por evento"), axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(RES / "figures" / "c_training_curves.png", dpi=200)


if __name__ == "__main__":
    main()
