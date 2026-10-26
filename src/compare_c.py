"""Block C, question C2 and the dissociation: does predicting the music better mean predicting the EEG better?

Brings together, for IDyOM (Lisp, context 20), IDyOMpy and the two frozen GRUs (seed 2026):
- music prediction: mean surprisal per note on the 10 pieces (bits; C1);
- EEG gain over AO (envelope + onsets) with the unchanged B3 pipeline: pitch (Mp), rhythm (Mo)
  and all four measures (M); shuffled-surprisal control;
- paired comparisons between sources (subject by subject) and stability across seeds.

Usage:  python src/compare_c.py   (after evaluate_nn.py and run_trf_surprisal.py with each source)
Output: results/nn/c2_eeg.csv, c2_pairwise.csv, results/figures/c_dissociation.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GRU_NO, GRU_AUG = "GRU no augmentation", "GRU with augmentation"
SOURCES = {"IDyOM": ("_lisp_m20", "IDyOM"), "IDyOMpy": ("_idyompy", "IDyOMpy"),
           GRU_NO: ("_nn_noaug", GRU_NO), GRU_AUG: ("_nn_aug", GRU_AUG)}
GAINS = {"Mp": ("AO+Mp", "pitch"), "Mo": ("AO+Mo", "rhythm"), "M": ("AO+M", "all four")}


def gains(suffix):
    w = pd.read_csv(RES / f"b3_trf_surprisal{suffix}.csv").pivot(index="subject", columns="model", values="r_mean")
    return {k: (w[m] - w["AO"]) for k, (m, _) in GAINS.items()}


def main():
    music = pd.read_csv(RES / "nn" / "c1_music_prediction.csv").pivot_table(
        index="model", columns="viewpoint", values="bits")
    rows, G = [], {}
    for name, (suffix, mname) in SOURCES.items():
        G[name] = gains(suffix)
        z = np.load(RES / f"b3_trf_surprisal{suffix}.npz")
        for k, (m, lab) in GAINS.items():
            d = G[name][k]
            null = z["null_delta" + ("" if k == "M" else f"_{k}")]
            real = d.loc[z["subjects"]].to_numpy()
            rows.append(dict(source=name, measures=lab, music_pitch_bits=music.loc[mname, "pitch"],
                             music_rhythm_bits=music.loc[mname, "length"], median_dR=d.median(), mean_dR=d.mean(),
                             subjects_improved=int((d > 0).sum()), p_wilcoxon=wilcoxon(d, alternative="greater").pvalue,
                             d=d.mean() / d.std(ddof=1), mean_shuffled=null.mean(),
                             p_group_shuffled=(1 + (null.mean(0) >= real.mean()).sum()) / (1 + null.shape[1]),
                             d_real_vs_shuffled=(real - null.mean(1)).mean() / (real - null.mean(1)).std(ddof=1)))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "nn" / "c2_eeg.csv", index=False, float_format="%.4f")
    print(t.round(4).to_string(index=False))

    pw = []
    for a, b in [(GRU_AUG, "IDyOMpy"), (GRU_NO, "IDyOM"), (GRU_AUG, "IDyOM"),
                 ("IDyOMpy", "IDyOM"), (GRU_AUG, GRU_NO)]:
        for k, (_, lab) in GAINS.items():
            x = G[a][k] - G[b][k]
            pw.append(dict(a=a, b=b, measures=lab, mean=x.mean(), median=x.median(), a_better=int((x > 0).sum()),
                           p_two_sided=wilcoxon(x).pvalue))
    pw = pd.DataFrame(pw)
    pw.to_csv(RES / "nn" / "c2_pairwise.csv", index=False, float_format="%.4f")
    print("\nDifference in EEG gain between sources (subject by subject; two-sided Wilcoxon):")
    print(pw.round(4).to_string(index=False))
    figure(t, G)


def figure(t, G):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    colors = {"IDyOM": "#0b0b0b", "IDyOMpy": "#898781", GRU_NO: "#eb6834", GRU_AUG: "#2a78d6"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for ax, k, col, lab in [(axes[0], "Mp", "music_pitch_bits", "Pitch"), (axes[1], "Mo", "music_rhythm_bits", "Rhythm")]:
        ax.axhline(0, color="#c3c2b7", lw=1)
        for name in SOURCES:
            r = t[(t.source == name) & (t.measures == GAINS[k][1])].iloc[0]
            g = G[name][k]
            ax.errorbar(r[col], g.mean(), yerr=g.std(ddof=1) / np.sqrt(len(g)), fmt="o", ms=8, color=colors[name],
                        capsize=3, lw=1.5, label=name)
        ax.invert_xaxis()
        ax.set_xlabel("Mean surprisal on Bach (bits); further right = better")
        ax.set_ylabel("EEG gain over AO (mean ΔR ± SEM)")
        ax.set_title(lab, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Predicting the music better does not imply predicting the EEG better", x=0.01, ha="left", fontsize=11)
    fig.savefig(RES / "figures" / "c_dissociation.png", dpi=200)


if __name__ == "__main__":
    main()
