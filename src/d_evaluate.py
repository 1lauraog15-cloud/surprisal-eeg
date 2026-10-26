"""Block D, D5–D9: evaluation of the frozen Western and flamenco GRUs (D14).

Runs only after d_train.py; nothing here changes the models.
1. Prediction matrix (D6): mean surprisal per note (bits) of each model on each test set:
   Western (without the near-duplicates, and also with them), flamenco automatic (12 tracks),
   flamenco manual (cante2midi, 20) and Bach (complete, and restricted to the common pitch support).
   Transcription control (D7): the same 20 cante2midi recordings with their automatic cante100
   transcription (none of them is in the training set).
2. Corpus specificity: ΔS = S_flamenco − S_western per sequence; Wilcoxon against 0 on each
   test set and Mann-Whitney between the Western test and each flamenco test (interaction).
3. Bach note by note (D8): ΔS against register, interval, repetition and pitch class; variance
   of ΔS explained by register and by interval. Interval profile of each corpus (D5).
4. Examples (D9) chosen with the rule fixed in D14, and the two figures.

Usage:  python src/d_evaluate.py
Output: results/d/d6_*.csv, d8_*.csv, d9_examples.csv, results/figures/d_*.png
"""
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

import d_audit as A
import nn_data as D
from nn_model import VOCAB, SeqGRU, surprisal

OUT, FIG = D.ROOT / "results" / "d", D.ROOT / "results" / "figures"
MODELS = OUT / "models"
SEEDS, MAIN = [2026, 2027, 2028], 2026
CORPORA = {"western": "Western", "flamenco": "Flamenco"}
COLORS = {"western": "#2a78d6", "flamenco": "#eb6834"}
N_EXAMPLES, MIN_GAP = 8, 8
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
INTERVAL_BINS = [-0.5, 0.5, 2.5, 4.5, 7.5, 12.5, 99]
INTERVAL_TYPES = ["repetition", "step (1–2)", "third (3–4)", "fourth/fifth (5–7)", "sixth to octave (8–12)",
                  "> octave"]


def note_name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def load_model(corpus, seed):
    path = MODELS / f"{corpus}_h128_s{seed}.pt"
    manifest = json.loads((MODELS / "MANIFEST.json").read_text())["sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name], "model file has changed"
    ck = torch.load(path)
    m = SeqGRU(VOCAB["pitch"], hidden=ck["hidden"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def test_sets(split):
    c100, c2m = A.load_flamenco()
    west = D.load_train()
    shared = list(pd.read_csv(OUT / "d1_overlap.csv").cante100)
    dups = set(split["near_duplicates_excluded"].get("western", []))
    wt = split["western"]["test"]
    return {"Western": {k: west[k][0] for k in wt if k not in dups},
            "Western (with near-duplicates)": {k: west[k][0] for k in wt},
            "Flamenco automatic": {k: c100[k].pitch.values.astype(int) for k in split["flamenco"]["test"]},
            "Flamenco manual": {k: v.pitch.values.astype(int) for k, v in c2m.items()},
            "Same 20, automatic": {k: c100[k].pitch.values.astype(int) for k in shared},
            "Bach": {k: v[0] for k, v in D.load_test().items()}}


def score_all(sets):
    """dict (corpus, seed) -> dict test -> dict sequence -> IC per note."""
    out = {}
    for corpus in CORPORA:
        for seed in SEEDS:
            m = load_model(corpus, seed)
            out[(corpus, seed)] = {t: {k: surprisal(m, p)[0] for k, p in seqs.items()} for t, seqs in sets.items()}
    return out


def matrix(S, sets, lo, hi):
    rows = []
    bach_in = {k: (p >= lo) & (p <= hi) for k, p in sets["Bach"].items()}
    for (corpus, seed), res in S.items():
        for t, seqs in res.items():
            rows.append(dict(model=CORPORA[corpus], seed=seed, test=t, notes=sum(map(len, seqs.values())),
                             bits=np.concatenate(list(seqs.values())).mean()))
        ic = np.concatenate([res["Bach"][k][bach_in[k]] for k in sets["Bach"]])
        rows.append(dict(model=CORPORA[corpus], seed=seed, test="Bach (common support)", notes=len(ic), bits=ic.mean()))
    return pd.DataFrame(rows)


def specificity(S, seed):
    """ΔS per sequence (mean per note) on each test set, and the corpus-specificity contrasts."""
    d = {t: pd.Series({k: (S[("flamenco", seed)][t][k] - S[("western", seed)][t][k]).mean()
                       for k in S[("western", seed)][t]}) for t in S[("western", seed)]}
    rows = []
    for t, x in d.items():
        rows.append(dict(seed=seed, test=t, sequences=len(x), dS_mean=x.mean(), dS_median=x.median(),
                         sequences_dS_positive=int((x > 0).sum()),
                         p_wilcoxon=wilcoxon(x).pvalue if len(x) > 5 else np.nan))
    for t in ["Flamenco automatic", "Flamenco manual"]:
        rows.append(dict(seed=seed, test=f"interaction: Western vs {t}",
                         dS_mean=d["Western"].mean() - d[t].mean(),
                         p_mannwhitney=mannwhitneyu(d["Western"], d[t]).pvalue))
    return pd.DataFrame(rows)


def bach_notes(S, sets, lo, hi):
    rows = []
    for k, p in sets["Bach"].items():
        for i, x in enumerate(p):
            r = dict(piece=k, note=i, pitch=int(x), name=note_name(int(x)), pitch_class=NAMES[x % 12],
                     interval=int(x - p[i - 1]) if i else np.nan, common_support=bool(lo <= x <= hi),
                     context=" ".join(note_name(int(q)) for q in p[max(0, i - 5):i]))
            for c in CORPORA:
                for s in SEEDS:
                    r[f"S_{c}_{s}"] = float(S[(c, s)]["Bach"][k][i])
            for s in SEEDS:
                r[f"dS_{s}"] = r[f"S_flamenco_{s}"] - r[f"S_western_{s}"]
            rows.append(r)
    b = pd.DataFrame(rows)
    b["dS"] = b[f"dS_{MAIN}"]
    b["abs_interval"] = b.interval.abs()
    b["interval_type"] = pd.cut(b.abs_interval, INTERVAL_BINS, labels=INTERVAL_TYPES)
    b["direction"] = pd.Categorical(np.sign(b.interval).map({1: "up", -1: "down", 0: "repetition"}),
                                    ["up", "down", "repetition"])
    return b


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - res.var() / y.var()


def onehot(s):
    return pd.get_dummies(s.astype(str), drop_first=True).to_numpy(float)


def register_vs_interval(b):
    """Variance of ΔS (Bach notes that have an interval) explained by register, interval and both."""
    rows = []
    for label, g in [("Bach all", b), ("Bach common support", b[b.common_support])]:
        g = g.dropna(subset=["interval"])
        y = g.dS.to_numpy()
        reg, itv = onehot(g.pitch), np.column_stack([onehot(g.interval.clip(-12, 12))])
        rho, p = spearmanr(g.pitch, g.dS)
        rows.append(dict(notes=label, n=len(g), dS_mean=y.mean(), spearman_pitch=rho, p_spearman=p,
                         R2_register=r2(y, reg), R2_interval=r2(y, itv), R2_both=r2(y, np.hstack([reg, itv])),
                         spearman_abs_interval=spearmanr(g.abs_interval, g.dS)[0]))
    return pd.DataFrame(rows)


def register_bands(b, split):
    """Exploratory (not planned in D14): ΔS by register band. Core = percentiles 1–99 of the
    flamenco training set without augmentation; edge = the rest of the common support; outside =
    beyond the common support."""
    c100, _ = A.load_flamenco()
    fp = np.concatenate([c100[k].pitch.values for k in split["flamenco"]["train"]])
    c_lo, c_hi = (int(np.percentile(fp, q)) for q in (1, 99))
    lo, hi = split["common_support"]
    band = np.select([b.pitch.between(c_lo, c_hi), b.pitch.between(lo, hi)],
                     [f"flamenco core ({note_name(c_lo)}–{note_name(c_hi)})", "edge of common support"],
                     "outside common support")
    total = b.dS.sum()
    rows = []
    for name, g in b.assign(band=band).groupby("band", sort=False):
        rows.append(dict(band=name, notes=len(g), **{f"dS_{s}": g[f"dS_{s}"].mean() for s in SEEDS},
                         share_of_total_dS=g.dS.sum() / total))
        if name.startswith("flamenco core"):
            core = g.dropna(subset=["interval"])
    t = core.groupby("interval_type", observed=True).dS.agg(["mean", "size"])
    return pd.DataFrame(rows), t, core, (c_lo, c_hi)


def interval_profiles(split):
    c100, _ = A.load_flamenco()
    west = D.load_train()
    corp = {"Western (train)": [west[k][0] for k in split["western"]["train"]],
            "Flamenco (train)": [c100[k].pitch.values for k in split["flamenco"]["train"]],
            "Bach": [v[0] for v in D.load_test().values()]}
    rows = []
    for name, seqs in corp.items():
        iv = np.abs(np.concatenate([np.diff(s) for s in seqs]))
        cats = pd.cut(iv, INTERVAL_BINS, labels=INTERVAL_TYPES)
        rows.append(dict(corpus=name, intervals=len(iv),
                         **pd.Series(cats).value_counts(normalize=True, sort=False).to_dict(),
                         mean_abs_interval=iv.mean()))
    return pd.DataFrame(rows)


def examples(b):
    """D9: notes inside the common support, with ΔS of the same sign in all 3 seeds, largest |ΔS|
    (seed 2026), at least MIN_GAP notes apart within a piece."""
    signs = np.sign(b[[f"dS_{s}" for s in SEEDS]])
    cand = b[b.common_support & (signs.nunique(axis=1) == 1)].reindex(
        b.dS.abs().sort_values(ascending=False).index).dropna(subset=["dS"])
    chosen = []
    for i, r in cand.iterrows():
        if all(r.piece != c.piece or abs(r.note - c.note) >= MIN_GAP for c in chosen):
            chosen.append(r)
        if len(chosen) == N_EXAMPLES:
            break
    return pd.DataFrame(chosen)


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "axes.edgecolor": "#898781", "xtick.color": "#52514c", "ytick.color": "#52514c"})


def figure_matrix(mx, b, lo, hi, nucleus):
    style()
    tests = ["Western", "Flamenco automatic", "Flamenco manual", "Bach", "Bach (common support)"]
    labels = ["Western", "Flamenco\nautomatic", "Flamenco\nmanual", "Bach\n(all)", "Bach\n(common support)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for j, (c, name) in enumerate(CORPORA.items()):
        g = mx[mx.model == name]
        x = np.arange(len(tests)) + (j - 0.5) * 0.22
        main = [g[(g.test == t) & (g.seed == MAIN)].bits.iloc[0] for t in tests]
        lo_, hi_ = ([g[g.test == t].bits.agg(f) for t in tests] for f in ["min", "max"])
        ax.vlines(x, lo_, hi_, color=COLORS[c], lw=2)
        ax.plot(x, main, "o", ms=8, color=COLORS[c], mec="#fcfcfb", mew=1.5, label=f"{name} model")
    ax.set_xticks(range(len(tests)), labels)
    ax.set_xlabel("Test set")
    ax.set_ylabel("Mean pitch surprisal (bits/note)")
    ax.set_title("Mean surprisal on each test set", loc="left", fontsize=10.5)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e9e8e2", lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    g = b.groupby("pitch").agg(dS=("dS", "mean"), n=("dS", "size")).reset_index()
    g = g[g.n >= 10]
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.axvspan(nucleus[0] - 0.5, nucleus[1] + 0.5, color="#f1f0eb", lw=0)
    ax.axvspan(hi + 0.5, g.pitch.max() + 0.5, color="#dddcd5", lw=0)
    for x, txt in [(nucleus[0], "core of the\nflamenco corpus"), (hi + 1, "outside the\ncommon support")]:
        ax.text(x, 0.03, txt, transform=ax.get_xaxis_transform(), fontsize=8.5, color="#52514c", va="bottom")
    ax.plot(g.pitch, g.dS, "o-", color="#52514c", ms=4, lw=1.2)
    ticks = list(range(60, 96, 6))
    ax.set_xticks(ticks, [note_name(t) for t in ticks])
    ax.set_xlabel("Pitch of the Bach note")
    ax.set_ylabel("ΔS = S flamenco − S western (bits)")
    ax.set_title("ΔS on Bach by pitch (mean per pitch, ≥ 10 notes)", loc="left", fontsize=10.5)
    fig.suptitle("Same architecture, different training corpus (seed 2026; bars show the range over 3 seeds)",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "d_matrix_register.png", dpi=200)
    plt.close(fig)


def figure_example(b, ex, lo, hi, nucleus):
    """Bach excerpt around the first D9 example: the notes and the surprisal of both models."""
    style()
    top = ex.iloc[0]
    g = b[(b.piece == top.piece) & (b.note.between(top.note - 14, top.note + 14))]
    marks = ex[(ex.piece == top.piece) & ex.note.between(g.note.min(), g.note.max())]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 1.25]})
    a1.hlines(g.pitch, g.note - 0.38, g.note + 0.38, color="#0b0b0b", lw=4)
    for _, r in marks.iterrows():
        a1.add_patch(plt.Rectangle((r.note - 0.5, r.pitch - 1.6), 1, 3.2, fill=False, ec="#0b0b0b", lw=1, ls="--"))
    for y, txt in [(nucleus[1] + 0.5, "top of the flamenco core"), (hi + 0.5, "top of the common support")]:
        if g.pitch.min() - 2 < y < g.pitch.max() + 2:
            a1.axhline(y, color="#898781", lw=0.8, ls=":")
            a1.text(g.note.min() - 0.6, y, txt, fontsize=8, color="#52514c", va="bottom", ha="left")
    p_lo, p_hi = g.pitch.min(), g.pitch.max()
    ticks = [t for t in range(p_lo - p_lo % 2, p_hi + 2, 4)]
    a1.set_yticks(ticks, [note_name(t) for t in ticks])
    a1.set_title(f"Example picked by the D9 rule ({top.piece}, notes {g.note.min()}–{g.note.max()}): high notes "
                 "above the core of the flamenco register", loc="left", fontsize=10.5)
    for c, name in CORPORA.items():
        a2.plot(g.note, g[f"S_{c}_{MAIN}"], "o-", ms=5, lw=1.8, color=COLORS[c], label=f"{name} model")
    for _, r in marks.iterrows():
        a2.axvline(r.note, color="#c3c2b7", lw=1, ls="--", zorder=0)
    a2.set_ylabel("Surprisal (bits)")
    a2.set_xlabel("Note index in the piece")
    a2.set_title("Surprisal of each model on the same notes (seed 2026)", loc="left", fontsize=10.5)
    a2.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    a2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    a2.grid(axis="y", color="#e9e8e2", lw=0.8)
    fig.savefig(FIG / "d_bach_example.png", dpi=200)
    plt.close(fig)


def main():
    split = json.loads((OUT / "d2_split.json").read_text())
    lo, hi = split["common_support"]
    sets = test_sets(split)
    S = score_all(sets)

    mx = matrix(S, sets, lo, hi)
    mx.to_csv(OUT / "d6_matrix.csv", index=False, float_format="%.4f")
    piv = mx[mx.seed == MAIN].pivot(index="model", columns="test", values="bits")
    rng = mx.groupby(["model", "test"]).bits.agg(["min", "max"])
    print("D6. Mean pitch surprisal (bits/note), seed 2026:")
    with pd.option_context("display.width", 250):
        print(piv.round(3).to_string())
        print("range across seeds:\n" + rng.round(3).unstack(0).to_string())

    sp = pd.concat([specificity(S, s) for s in SEEDS])
    sp.to_csv(OUT / "d6_specificity.csv", index=False, float_format="%.4g")
    print("\nCorpus specificity (ΔS = S_flamenco − S_western per sequence):")
    with pd.option_context("display.width", 250):
        print(sp.round(4).to_string(index=False))

    b = bach_notes(S, sets, lo, hi)
    b.to_csv(OUT / "d8_bach_notes.csv", index=False, float_format="%.4f")
    stab = b[[f"dS_{s}" for s in SEEDS]].corr().round(3)
    print(f"\nD8. ΔS on Bach: mean {b.dS.mean():+.3f} bits; inside the common support "
          f"{b.dS[b.common_support].mean():+.3f}; outside {b.dS[~b.common_support].mean():+.3f} "
          f"(n = {(~b.common_support).sum()})")
    print("correlation of per-note ΔS between seeds:\n" + stab.to_string())
    rv = register_vs_interval(b)
    rv.to_csv(OUT / "d8_register_interval.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(rv.round(3).to_string(index=False))
    desc = []
    for col in ["interval_type", "direction", "pitch_class"]:
        for sub, g in [("all", b), ("common support", b[b.common_support])]:
            t = g.groupby(col, observed=True).dS.agg(["mean", "size"])
            if col == "pitch_class":
                t = t.reindex(NAMES)
            t = t.reset_index().rename(columns={col: "value"})
            desc.append(t.assign(variable=col, notes=sub))
    desc = pd.concat(desc)[["variable", "notes", "value", "mean", "size"]]
    desc.to_csv(OUT / "d8_by_category.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(desc[desc.notes == "common support"].round(3).to_string(index=False))

    rb, core_iv, core, nucleus = register_bands(b, split)
    rb.to_csv(OUT / "d8_register_bands.csv", index=False, float_format="%.4f")
    print("\nExploratory: ΔS by register band (Bach)\n" + rb.round(3).to_string(index=False))
    print(f"  core: R² register {r2(core.dS.to_numpy(), onehot(core.pitch)):.3f}, R² interval "
          f"{r2(core.dS.to_numpy(), onehot(core.interval.clip(-12, 12))):.3f}; ΔS by interval:\n"
          + core_iv.round(3).to_string())

    ip = interval_profiles(split)
    ip.to_csv(OUT / "d5_intervals.csv", index=False, float_format="%.4f")
    print("\nD5. Interval distribution (proportion):\n" + ip.round(3).to_string(index=False))

    ex = examples(b)
    ex["note"] = ex.note.astype(int)
    cols = ["piece", "note", "name", "interval", "context", f"S_western_{MAIN}", f"S_flamenco_{MAIN}", "dS"] + \
           [f"dS_{s}" for s in SEEDS]
    ex[cols].to_csv(OUT / "d9_examples.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 250):
        print("\nD9. Examples:\n" + ex[cols].round(2).to_string(index=False))

    figure_matrix(mx, b, lo, hi, nucleus)
    figure_example(b, ex, lo, hi, nucleus)


if __name__ == "__main__":
    main()
