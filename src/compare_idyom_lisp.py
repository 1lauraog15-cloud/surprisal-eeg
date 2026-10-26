"""B5: the original IDyOM (Lisp) versus IDyOMpy, note by note and as a predictor of the music.

1. Converts IDyOM's output (src/idyom_lisp/run_idyom.lisp) to the B1 format
   (pickle: piece -> [IC per note, entropy per note]), so the EEG pipeline reads it the same way.
   Rhythm: as in IDyOMpy (D7), the first note of each piece has no interval -> IC = H = 0.
2. Note-by-note agreement (pitch and rhythm separately): Pearson, Spearman, MAE, RMSE and % of
   notes with |difference| > 1 and > 2 bits. For rhythm the first note of each piece is excluded.
   IDyOMpy's IC is the one used for the EEG (with the p = 0 notes clipped, D5).
3. Music prediction: mean surprisal per note (cross-entropy, bits) per piece.
4. Largest disagreements, with causes checked using variants that switch off one difference:
   IDyOMpy without data augmentation, and the long-term model alone in both implementations.

Usage:  python src/compare_idyom_lisp.py
Output: data/derived/idyom_lisp/lisp_<vp>_m<order>[_ltm].pickle
        results/b5_agreement.csv, b5_music_prediction.csv, b5_top_disagreements.csv
        results/figures/b5_*.png
"""
import pickle
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

import features as F

LISP = F.ROOT / "data" / "derived" / "idyom_lisp"
RES, FIG = F.ROOT / "results", F.ROOT / "results" / "figures"
VP = {"pitch": "cpitch", "length": "bioi"}                 # IDyOMpy -> IDyOM
PIECES = [f"audio{p}" for p in range(1, 11)]
PY_VARIANTS = {"B1": "largeWestern_{vp}_m20", "diag": "diag_{vp}_m20", "_noaug": "diag_{vp}_m20_noaug",
               "_ltm": "diag_{vp}_m20_ltm", "_noaug_ltm": "diag_{vp}_m20_noaug_ltm"}


def lisp_to_pickle(vp, run):
    """run = 'm20', 'mnil' or 'm20_ltm'. Returns the dict and saves it in the B1 format."""
    t = VP[vp]
    d = pd.read_csv(glob(str(LISP / "out" / run / f"2-{t}-{t}-*.dat"))[0], sep=" ")
    out = {}
    for name in PIECES:
        x = d[d["melody.name"] == name].sort_values("note.id")
        ic, h = x[f"{t}.ic"].to_numpy(float).copy(), x[f"{t}.entropy"].to_numpy(float).copy()
        if vp == "length":
            ic[0], h[0] = 0.0, 0.0
        out[name] = [list(ic), list(h)]
    with open(LISP / f"lisp_{vp}_{run}.pickle", "wb") as f:
        pickle.dump(out, f)
    return out


def load_py(tag):
    with open(F.IDYOMPY / f"{tag}.pickle", "rb") as f:
        return pickle.load(f)


def flat(res, k, vp, clip=True):
    """IC (k=0) or entropy (k=1) of all notes; for rhythm, without the first note of each piece."""
    v = [np.asarray(res[n][k], float)[(1 if vp == "length" else 0):] for n in PIECES]
    v = np.concatenate(v)
    if clip and k == 0:
        v = np.minimum(v, v[v < F.IC_ZERO_P].max())          # same as for the EEG (D5)
    return v


def agreement(a, b):
    d = a - b
    return dict(pearson=pearsonr(a, b)[0], spearman=spearmanr(a, b)[0], MAE=np.abs(d).mean(),
                RMSE=np.sqrt((d ** 2).mean()), mean_a=a.mean(), mean_b=b.mean(),
                pct_gt1=100 * (np.abs(d) > 1).mean(), pct_gt2=100 * (np.abs(d) > 2).mean(), n=len(a))


def main():
    lisp = {(vp, run): lisp_to_pickle(vp, run) for vp in VP for run in ["m20", "mnil", "m20_ltm"]}
    py = {(vp, v): load_py(f.format(vp=vp)) for vp in VP for v, f in PY_VARIANTS.items()}

    # 0) the diagnostic script reproduces B1 exactly
    for vp in VP:
        same = all(np.allclose(py[(vp, "B1")][n][k], py[(vp, "diag")][n][k]) for n in PIECES for k in (0, 1))
        print(f"diagnostic run reproduces B1 ({vp}): {same}")

    # 1) note-by-note agreement
    pairs = [("IDyOMpy (B1)", "B1", "IDyOM m20", "m20"),            # main comparison
             ("IDyOMpy (B1)", "B1", "IDyOM unbounded", "mnil"),
             ("IDyOMpy no augmentation", "_noaug", "IDyOM m20", "m20"),
             ("IDyOMpy LTM only", "_ltm", "IDyOM LTM only", "m20_ltm"),
             ("IDyOMpy no augmentation, LTM only", "_noaug_ltm", "IDyOM LTM only", "m20_ltm")]
    rows = []
    for vp in VP:
        for la, pv, lb, lr in pairs:
            for k, meas in [(0, "IC"), (1, "entropy")]:
                rows.append(dict(viewpoint=vp, measure=meas, a=la, b=lb,
                                 **agreement(flat(py[(vp, pv)], k, vp), flat(lisp[(vp, lr)], k, vp))))
        rows.append(dict(viewpoint=vp, measure="IC", a="IDyOM m20", b="IDyOM unbounded",
                         **agreement(flat(lisp[(vp, "m20")], 0, vp), flat(lisp[(vp, "mnil")], 0, vp))))
    ag = pd.DataFrame(rows)
    ag.to_csv(RES / "b5_agreement.csv", index=False, float_format="%.4f")
    print(ag[ag.measure == "IC"].round(3).to_string(index=False))

    # 2) music prediction: mean surprisal per note and piece
    mp = []
    for vp in VP:
        for name in PIECES:
            s = slice(1, None) if vp == "length" else slice(None)
            raw = np.asarray(py[(vp, "B1")][name][0])[s]
            mp.append(dict(viewpoint=vp, piece=name,
                           IDyOMpy=np.minimum(raw, F.IC_ZERO_P).mean(),          # without the 52-bit p = 0 values
                           IDyOMpy_p0=int((raw >= F.IC_ZERO_P).sum()),
                           IDyOM_m20=np.mean(lisp[(vp, "m20")][name][0][s]),
                           IDyOM_unbounded=np.mean(lisp[(vp, "mnil")][name][0][s])))
    mp = pd.DataFrame(mp)
    mp.to_csv(RES / "b5_music_prediction.csv", index=False, float_format="%.4f")
    for vp in VP:
        x = mp[mp.viewpoint == vp]
        print(f"\nMean surprisal per note ({vp}): IDyOMpy {x.IDyOMpy.mean():.3f}, IDyOM m20 {x.IDyOM_m20.mean():.3f}, "
              f"IDyOM unbounded {x.IDyOM_unbounded.mean():.3f} bits; IDyOM m20 better in "
              f"{(x.IDyOM_m20 < x.IDyOMpy).sum()}/10 pieces (Wilcoxon p = {wilcoxon(x.IDyOM_m20, x.IDyOMpy).pvalue:.3f})")

    # 3) largest disagreements and their checked causes
    top = []
    for vp in VP:
        t = VP[vp]
        d = pd.read_csv(glob(str(LISP / "out" / "m20" / f"2-{t}-{t}-*.dat"))[0], sep=" ")
        for name in PIECES:
            x = d[d["melody.name"] == name].sort_values("note.id").reset_index(drop=True)
            raw = np.asarray(py[(vp, "B1")][name][0])
            ic = {key: np.asarray(src[key][name][0]) for src, key in
                  [(lisp, (vp, "m20")), (py, (vp, "_noaug")), (py, (vp, "_ltm")), (lisp, (vp, "m20_ltm"))]}
            df = pd.DataFrame(dict(viewpoint=vp, piece=name, note=np.arange(len(x)), pitch=x.cpitch,
                                   bioi=x.bioi, IDyOMpy=np.minimum(raw, 14.0), IDyOMpy_p0=raw >= F.IC_ZERO_P,
                                   IDyOM=ic[(vp, "m20")], py_noaug=ic[(vp, "_noaug")],
                                   py_ltm=ic[(vp, "_ltm")], lisp_ltm=ic[(vp, "m20_ltm")],
                                   order_ltm=x[f"{t}.order.ltm.{t}"], order_stm=x[f"{t}.order.stm.{t}"],
                                   weight_ltm=x[f"{t}.weight.ltm"]))
            top.append(df.iloc[1:] if vp == "length" else df)
    top = pd.concat(top, ignore_index=True)
    top["diff"] = top.IDyOMpy - top.IDyOM
    top["cause"] = top.apply(cause, axis=1)
    big = top[np.abs(top["diff"]) > 2]
    print("\nNotes with |diff| > 2 bits, by checked cause:")
    print(big.groupby(["viewpoint", "cause"]).size().to_string())
    worst = top.reindex(top["diff"].abs().sort_values(ascending=False).index).groupby("viewpoint").head(15)
    worst.to_csv(RES / "b5_top_disagreements.csv", index=False, float_format="%.3f")
    print(worst[["viewpoint", "piece", "note", "pitch", "bioi", "IDyOMpy", "IDyOM", "py_noaug",
                 "py_ltm", "lisp_ltm", "order_ltm", "order_stm", "cause"]].round(2).to_string(index=False))

    figures(py, lisp)


def cause(r):
    """Checked label for a disagreement: the difference that, switched off on its own, reduces it to
    less than half (checked in this order: p = 0, data augmentation, STM/combination)."""
    if r.IDyOMpy_p0:
        return "p = 0 in IDyOMpy (D5)"
    d = abs(r.IDyOMpy - r.IDyOM)
    if abs(r.py_noaug - r.IDyOM) < d / 2:
        return "IDyOMpy data augmentation"
    if abs(r.py_ltm - r.lisp_ltm) < d / 2:
        return "STM / LTM-STM combination"
    return "not resolved by switching off a single difference"


def figures(py, lisp):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, vp, lab in [(axes[0], "pitch", "Pitch"), (axes[1], "length", "Rhythm (inter-onset interval)")]:
        a, b = flat(py[(vp, "B1")], 0, vp), flat(lisp[(vp, "m20")], 0, vp)
        lim = [0, max(a.max(), b.max()) * 1.03]
        ax.plot(lim, lim, color="#898781", lw=1, zorder=1)
        ax.scatter(b, a, s=6, color="#2a78d6", alpha=0.25, lw=0, zorder=2)
        ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
        ax.set_xlabel("Original IDyOM, m = 20 (bits)"), ax.set_ylabel("IDyOMpy (bits)")
        ax.set_title(f"{lab}: r = {pearsonr(a, b)[0]:.2f}, Spearman = {spearmanr(a, b)[0]:.2f}",
                     loc="left", fontsize=10)
    fig.suptitle("Note-level surprisal: IDyOMpy versus the original IDyOM (grey line = identity)",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "b5_scatter_idyompy_vs_idyom.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, vp, lab in [(axes[0], "pitch", "Pitch"), (axes[1], "length", "Rhythm")]:
        a, b = flat(py[(vp, "B1")], 0, vp), flat(lisp[(vp, "m20")], 0, vp)
        bins = np.linspace(0, max(a.max(), b.max()), 40)
        ax.hist(b, bins=bins, color="#eb6834", alpha=0.6, label="Original IDyOM (m = 20)")
        ax.hist(a, bins=bins, color="#2a78d6", alpha=0.6, label="IDyOMpy")
        ax.set_xlabel("Surprisal (bits)"), ax.set_ylabel("Number of notes"), ax.set_title(lab, loc="left")
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(FIG / "b5_distributions.png", dpi=200)


if __name__ == "__main__":
    main()
