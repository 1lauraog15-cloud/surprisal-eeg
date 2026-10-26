"""Block C, question C1: the frozen networks versus IDyOMpy and IDyOM on the 10 Bach pieces.

Runs only after train_nn.py (models and selection already fixed, D11). Nothing here changes the
networks. Steps:
1. Note-level surprisal and entropy of the selected GRUs (and of the other seeds, for stability),
   saved in the B1 format for the EEG pipeline. Rhythm: first note = 0 (D7).
2. Music prediction: mean surprisal per note (bits) per piece; paired Wilcoxon (10 pieces).
3. Note-by-note agreement with IDyOMpy and IDyOM (Pearson, Spearman).
4. Disagreements: are they concentrated in the high register, repeated notes, large leaps, rare
   intervals or the beginning of the pieces?

Usage:  python src/evaluate_nn.py
Output: data/derived/nn/nn_<cond>[_s<seed>]_<pitch|length>.pickle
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
STREAM_VP = {"pitch": "pitch", "rhythm": "length"}        # stream name -> name used in B1
REFERENCES = {                                             # surprisal already computed in B1/B5
    "IDyOMpy": IDYOMPY / "largeWestern_{vp}_m20.pickle",
    "IDyOMpy no augmentation": IDYOMPY / "diag_{vp}_m20_noaug.pickle",
    "IDyOMpy LTM only": IDYOMPY / "diag_{vp}_m20_ltm.pickle",
    "IDyOMpy no augmentation, LTM only": IDYOMPY / "diag_{vp}_m20_noaug_ltm.pickle",
    "IDyOM": LISP / "lisp_{vp}_m20.pickle",
    "IDyOM LTM only": LISP / "lisp_{vp}_m20_ltm.pickle",
}
CAP = 40.0                                                 # IDyOMpy notes with p = 0 (D5): 40 bits, as in B5
GRU_NO, GRU_AUG = "GRU no augmentation", "GRU with augmentation"


def load_model(stream, cond, hidden, seed):
    ck = torch.load(RES / "nn" / "models" / f"{stream}_{cond}_h{hidden}_s{seed}.pt")   # frozen
    m = SeqGRU(VOCAB[stream], hidden=hidden)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def nn_results(test, selection):
    """dict (condition, seed) -> {vp: {piece: [IC, H]}}, also saved as pickles."""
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
    """IC of every note (for rhythm, without the first note of each piece)."""
    s = 1 if vp == "length" else 0
    return np.concatenate([np.minimum(np.asarray(res_vp[n][0], float)[s:], CAP) for n in PIECES])


def per_piece(res_vp, vp):
    s = 1 if vp == "length" else 0
    return np.array([np.minimum(np.asarray(res_vp[n][0], float)[s:], CAP).mean() for n in PIECES])


def main():
    selection = json.loads((RES / "nn" / "selection.json").read_text())
    test = D.load_test()
    for n in PIECES:                                          # same note order as the EEG pipeline
        assert (test[n][0] == pd.read_csv(D.ROOT / "data" / "derived" / "notes" / f"{n}.csv").pitch).all()
    nn = nn_results(test, selection)
    refs = {name: {vp: pickle.load(open(str(path).format(vp=vp), "rb")) for vp in STREAM_VP.values()}
            for name, path in REFERENCES.items()}
    models = {GRU_NO: nn[("noaug", 2026)], GRU_AUG: nn[("aug", 2026)], **refs}

    # 1) music prediction
    rows = []
    for vp in STREAM_VP.values():
        for name, res in models.items():
            for piece, v in zip(PIECES, per_piece(res[vp], vp)):
                rows.append(dict(viewpoint=vp, model=name, piece=piece, bits=v))
        for cond in ["noaug", "aug"]:
            for seed in [2027, 2028]:
                for piece, v in zip(PIECES, per_piece(nn[(cond, seed)][vp], vp)):
                    rows.append(dict(viewpoint=vp, model=f"{GRU_AUG if cond == 'aug' else GRU_NO} s{seed}",
                                     piece=piece, bits=v))
    mp = pd.DataFrame(rows)
    mp.to_csv(RES / "nn" / "c1_music_prediction.csv", index=False, float_format="%.4f")
    print("Mean surprisal per note (mean of the 10 pieces, bits):")
    print(mp.pivot_table(index="model", columns="viewpoint", values="bits").round(3).to_string())
    pairs = [(GRU_NO, "IDyOM"), (GRU_NO, "IDyOM LTM only"),
             (GRU_NO, "IDyOMpy no augmentation"), (GRU_NO, "IDyOMpy no augmentation, LTM only"),
             (GRU_AUG, "IDyOMpy"), (GRU_AUG, "IDyOMpy LTM only"),
             (GRU_AUG, "IDyOM"), (GRU_AUG, GRU_NO)]
    print("\nPaired comparisons (10 pieces; difference = GRU minus reference, negative = the GRU predicts better):")
    for vp in STREAM_VP.values():
        w = mp[mp.viewpoint == vp].pivot(index="piece", columns="model", values="bits")
        for a, b in pairs:
            d = w[a] - w[b]
            print(f"  {vp:6s} {a} vs {b}: mean {d.mean():+.3f} bits; GRU better in {(d < 0).sum()}/10; "
                  f"Wilcoxon p = {wilcoxon(d).pvalue:.3f}")

    # 2) note-by-note agreement
    ag = []
    for vp in STREAM_VP.values():
        for a in [GRU_NO, GRU_AUG]:
            for b in ["IDyOMpy", "IDyOM", "IDyOM LTM only", GRU_NO]:
                if a == b:
                    continue
                x, y = per_note(models[a][vp], vp), per_note(models[b][vp], vp)
                ag.append(dict(viewpoint=vp, a=a, b=b, pearson=pearsonr(x, y)[0], spearman=spearmanr(x, y)[0]))
    ag = pd.DataFrame(ag)
    ag.to_csv(RES / "nn" / "c1_agreement.csv", index=False, float_format="%.3f")
    print("\nNote-by-note agreement:\n" + ag.round(3).to_string(index=False))

    disagreements(models, test)
    figures(models, mp)


def disagreements(models, test):
    """Note-by-note GRU minus IDyOM difference, by properties of the note (descriptive)."""
    corpus = D.load_train()
    train_ioi = np.concatenate([i[1:] for _, i in corpus.values()])
    ioi_freq = {v: c / len(train_ioi) for v, c in zip(*np.unique(train_ioi, return_counts=True))}
    rows = []
    for name, (p, i) in test.items():
        for vp, (a, b) in [("pitch", (GRU_NO, "IDyOM")), ("pitch", (GRU_AUG, "IDyOMpy")),
                           ("length", (GRU_NO, "IDyOM")), ("length", (GRU_AUG, "IDyOMpy"))]:
            x = np.minimum(np.asarray(models[a][vp][name][0]), CAP)
            y = np.minimum(np.asarray(models[b][vp][name][0]), CAP)
            for k in range(1, len(p)):
                rows.append(dict(viewpoint=vp, comparison=f"{a} − {b}", piece=name, note=k, diff=x[k] - y[k],
                                 high=p[k] >= 85, repeated=p[k] == p[k - 1],
                                 large_leap=abs(int(p[k]) - int(p[k - 1])) > 7, beginning=k < 20,
                                 rare_interval=ioi_freq.get(i[k], 0) < 0.01))
    df = pd.DataFrame(rows)
    feats = ["high", "repeated", "large_leap", "beginning", "rare_interval"]
    summ = []
    for (vp, comp), g in df.groupby(["viewpoint", "comparison"]):
        big = g[g["diff"].abs() > 2]
        for f in feats:
            summ.append(dict(viewpoint=vp, comparison=comp, feature=f, pct_notes=100 * g[f].mean(),
                             pct_in_disagreements=100 * big[f].mean() if len(big) else np.nan,
                             mean_diff_with=g[g[f]]["diff"].mean(), mean_diff_without=g[~g[f]]["diff"].mean(),
                             n_disagreements=len(big)))
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "nn" / "c1_disagreements.csv", index=False, float_format="%.3f")
    print("\nDisagreements (|diff| > 2 bits) by note property:")
    print(summ.round(2).to_string(index=False))


def figures(models, mp):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    # scatter: GRU versus IDyOM / IDyOMpy
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 9), layout="constrained")
    for row, vp, lab in [(0, "pitch", "Pitch"), (1, "length", "Rhythm")]:
        for col, (a, b) in enumerate([(GRU_NO, "IDyOM"), (GRU_AUG, "IDyOMpy")]):
            ax = axes[row, col]
            x, y = per_note(models[b][vp], vp), per_note(models[a][vp], vp)
            lim = [0, max(x.max(), y.max()) * 1.03]
            ax.plot(lim, lim, color="#898781", lw=1)
            ax.scatter(x, y, s=5, alpha=0.25, lw=0, color="#2a78d6")
            ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
            ax.set_xlabel(f"{b} (bits)"), ax.set_ylabel(f"{a} (bits)")
            ax.set_title(f"{lab}: r = {pearsonr(x, y)[0]:.2f}", loc="left", fontsize=10)
    fig.suptitle("Note-level surprisal: neural network versus IDyOM (grey line = identity)", x=0.01, ha="left")
    fig.savefig(RES / "figures" / "c_scatter_gru_vs_idyom.png", dpi=200)

    # music prediction by model (mean of 10 pieces, with the pieces)
    order = ["IDyOM", "IDyOM LTM only", "IDyOMpy no augmentation", "IDyOMpy", GRU_NO, GRU_AUG]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, vp, lab in [(axes[0], "pitch", "Pitch"), (axes[1], "length", "Rhythm")]:
        w = mp[mp.viewpoint == vp].pivot(index="piece", columns="model", values="bits")[order]
        for j, m in enumerate(order):
            ax.scatter(np.full(10, j), w[m], s=14, color="#c3c2b7", zorder=2)
            ax.hlines(w[m].mean(), j - 0.3, j + 0.3, color="#2a78d6" if "GRU" in m else "#0b0b0b", lw=2.5, zorder=3)
        ax.set_xticks(range(len(order)), [o.replace(" ", "\n", 1) for o in order], fontsize=8)
        ax.set_ylabel("Mean surprisal per note (bits; lower = better)"), ax.set_title(lab, loc="left")
    fig.suptitle("Prediction of the 10 Bach pieces (dots = pieces; line = mean)", x=0.01, ha="left")
    fig.savefig(RES / "figures" / "c_music_prediction.png", dpi=200)

    # training curves of the selected models
    curves = pd.read_csv(RES / "nn" / "curves.csv")
    sel = json.loads((RES / "nn" / "selection.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), layout="constrained", sharey=False)
    for ax, key in zip(axes, ["pitch_noaug", "pitch_aug", "rhythm_noaug", "rhythm_aug"]):
        c = curves[curves.tag == f"{key}_h{sel[key]['hidden']}_s2026"]
        ax.plot(c.epoch, c.train_bits, color="#898781", label="training")
        ax.plot(c.epoch, c.val_bits, color="#2a78d6", label="validation")
        ax.axvline(c.loc[c.val_bits.idxmin(), "epoch"], color="#c3c2b7", lw=1)
        ax.set_title(f"{key} (h{sel[key]['hidden']}, s2026)", fontsize=9, loc="left"), ax.set_xlabel("epoch")
    axes[0].set_ylabel("bits per event"), axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(RES / "figures" / "c_training_curves.png", dpi=200)


if __name__ == "__main__":
    main()
