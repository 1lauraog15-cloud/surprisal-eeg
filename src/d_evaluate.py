"""Bloque D, D5–D9: evaluación de las GRU congeladas occidental y flamenca (D14).

Solo se ejecuta después de d_train.py; nada de aquí cambia los modelos.
1. Matriz de predicción (D6): sorpresa media por nota (bits) de cada modelo en cada test:
   occidental (sin los casi-duplicados; también con ellos), flamenco automático (12 pistas),
   flamenco manual (cante2midi, 20) y Bach (completo y solo con soporte común de altura).
   Control de transcripción (D7): las mismas 20 grabaciones de cante2midi con su transcripción
   automática de cante100 (ninguna está en el entrenamiento).
2. Especificidad de corpus: ΔS = S_flamenco − S_occidental por secuencia; Wilcoxon contra 0
   en cada test y Mann-Whitney entre el test occidental y cada test flamenco (interacción).
3. Bach nota a nota (D8): ΔS frente a registro, intervalo, repetición y clase de altura;
   varianza de ΔS explicada por el registro y por el intervalo. Intervalos de cada corpus (D5).
4. Ejemplos (D9) con la regla fijada en D14, y las dos figuras.

Uso:    python src/d_evaluate.py
Salida: results/d/d6_*.csv, d8_*.csv, d9_examples.csv, results/figures/d_*.png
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
CORPORA = {"western": "Occidental", "flamenco": "Flamenco"}
COLORS = {"western": "#2a78d6", "flamenco": "#eb6834"}
N_EXAMPLES, MIN_GAP = 8, 8
NAMES = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]


def note_name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def load_model(corpus, seed):
    path = MODELS / f"{corpus}_h128_s{seed}.pt"
    manifest = json.loads((MODELS / "MANIFEST.json").read_text())["sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name], "modelo modificado"
    ck = torch.load(path)
    m = SeqGRU(VOCAB["pitch"], hidden=ck["hidden"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def test_sets(split):
    c100, c2m = A.load_flamenco()
    west = D.load_train()
    shared = list(pd.read_csv(OUT / "d1_overlap.csv").cante100)
    dups = set(split["near_duplicates_excluded"].get("occidental", []))
    wt = split["western"]["test"]
    return {"Occidental": {k: west[k][0] for k in wt if k not in dups},
            "Occidental (con casi-duplicados)": {k: west[k][0] for k in wt},
            "Flamenco automático": {k: c100[k].pitch.values.astype(int) for k in split["flamenco"]["test"]},
            "Flamenco manual": {k: v.pitch.values.astype(int) for k, v in c2m.items()},
            "Mismas 20, automática": {k: c100[k].pitch.values.astype(int) for k in shared},
            "Bach": {k: v[0] for k, v in D.load_test().items()}}


def score_all(sets):
    """dict (corpus, semilla) -> dict test -> dict secuencia -> IC por nota."""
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
            rows.append(dict(modelo=CORPORA[corpus], semilla=seed, test=t, notas=sum(map(len, seqs.values())),
                             bits=np.concatenate(list(seqs.values())).mean()))
        ic = np.concatenate([res["Bach"][k][bach_in[k]] for k in sets["Bach"]])
        rows.append(dict(modelo=CORPORA[corpus], semilla=seed, test="Bach (soporte común)", notas=len(ic), bits=ic.mean()))
    return pd.DataFrame(rows)


def specificity(S, seed):
    """ΔS por secuencia (media por nota) en cada test; contrastes de especificidad de corpus."""
    d = {t: pd.Series({k: (S[("flamenco", seed)][t][k] - S[("western", seed)][t][k]).mean()
                       for k in S[("western", seed)][t]}) for t in S[("western", seed)]}
    rows = []
    for t, x in d.items():
        rows.append(dict(semilla=seed, test=t, secuencias=len(x), dS_media=x.mean(), dS_mediana=x.median(),
                         secuencias_dS_positivo=int((x > 0).sum()),
                         p_wilcoxon=wilcoxon(x).pvalue if len(x) > 5 else np.nan))
    for t in ["Flamenco automático", "Flamenco manual"]:
        rows.append(dict(semilla=seed, test=f"interacción: Occidental vs {t}",
                         dS_media=d["Occidental"].mean() - d[t].mean(),
                         p_mannwhitney=mannwhitneyu(d["Occidental"], d[t]).pvalue))
    return pd.DataFrame(rows)


def bach_notes(S, sets, lo, hi):
    rows = []
    for k, p in sets["Bach"].items():
        for i, x in enumerate(p):
            r = dict(pieza=k, nota=i, altura=int(x), nombre=note_name(int(x)), clase=NAMES[x % 12],
                     intervalo=int(x - p[i - 1]) if i else np.nan, soporte_comun=bool(lo <= x <= hi),
                     contexto=" ".join(note_name(int(q)) for q in p[max(0, i - 5):i]))
            for c in CORPORA:
                for s in SEEDS:
                    r[f"S_{c}_{s}"] = float(S[(c, s)]["Bach"][k][i])
            for s in SEEDS:
                r[f"dS_{s}"] = r[f"S_flamenco_{s}"] - r[f"S_western_{s}"]
            rows.append(r)
    b = pd.DataFrame(rows)
    b["dS"] = b[f"dS_{MAIN}"]
    b["interv_abs"] = b.intervalo.abs()
    b["tipo_intervalo"] = pd.cut(b.interv_abs, [-0.5, 0.5, 2.5, 4.5, 7.5, 12.5, 99],
                                 labels=["repetición", "grado (1–2)", "tercera (3–4)", "4.ª–5.ª (5–7)",
                                         "6.ª–8.ª (8–12)", "> octava"])
    b["direccion"] = np.sign(b.intervalo).map({1: "asc.", -1: "desc.", 0: "repetición"})
    return b


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - res.var() / y.var()


def onehot(s):
    return pd.get_dummies(s.astype(str), drop_first=True).to_numpy(float)


def register_vs_interval(b):
    """Varianza de ΔS (notas de Bach con intervalo) explicada por registro, intervalo y ambos."""
    rows = []
    for label, g in [("Bach completo", b), ("Bach soporte común", b[b.soporte_comun])]:
        g = g.dropna(subset=["intervalo"])
        y = g.dS.to_numpy()
        reg, itv = onehot(g.altura), np.column_stack([onehot(g.intervalo.clip(-12, 12))])
        rho, p = spearmanr(g.altura, g.dS)
        rows.append(dict(notas=label, n=len(g), dS_media=y.mean(), spearman_altura=rho, p_spearman=p,
                         R2_registro=r2(y, reg), R2_intervalo=r2(y, itv), R2_ambos=r2(y, np.hstack([reg, itv])),
                         spearman_interv_abs=spearmanr(g.interv_abs, g.dS)[0]))
    return pd.DataFrame(rows)


def register_bands(b, split):
    """Exploratorio (no estaba en D14): ΔS por banda de registro. Núcleo = percentiles 1–99 del train
    flamenco sin aumento; borde = resto del soporte común; fuera = fuera del soporte común."""
    c100, _ = A.load_flamenco()
    fp = np.concatenate([c100[k].pitch.values for k in split["flamenco"]["train"]])
    c_lo, c_hi = (int(np.percentile(fp, q)) for q in (1, 99))
    lo, hi = split["common_support"]
    band = np.select([b.altura.between(c_lo, c_hi), b.altura.between(lo, hi)],
                     [f"núcleo flamenco ({note_name(c_lo)}–{note_name(c_hi)})", "borde del soporte común"],
                     "fuera del soporte común")
    total = b.dS.sum()
    rows = []
    for name, g in b.assign(banda=band).groupby("banda", sort=False):
        rows.append(dict(banda=name, notas=len(g), **{f"dS_{s}": g[f"dS_{s}"].mean() for s in SEEDS},
                         parte_del_dS_total=g.dS.sum() / total))
        if name.startswith("núcleo"):
            core = g.dropna(subset=["intervalo"])
    t = core.groupby("tipo_intervalo", observed=True).dS.agg(["mean", "size"])
    return pd.DataFrame(rows), t, core, (c_lo, c_hi)


def interval_profiles(split):
    c100, _ = A.load_flamenco()
    west = D.load_train()
    corp = {"Occidental (train)": [west[k][0] for k in split["western"]["train"]],
            "Flamenco (train)": [c100[k].pitch.values for k in split["flamenco"]["train"]],
            "Bach": [v[0] for v in D.load_test().values()]}
    rows = []
    for name, seqs in corp.items():
        iv = np.abs(np.concatenate([np.diff(s) for s in seqs]))
        cats = pd.cut(iv, [-0.5, 0.5, 2.5, 4.5, 7.5, 12.5, 99], labels=["repetición", "grado (1–2)", "tercera (3–4)",
                                                                        "4.ª–5.ª (5–7)", "6.ª–8.ª (8–12)", "> octava"])
        rows.append(dict(corpus=name, intervalos=len(iv),
                         **pd.Series(cats).value_counts(normalize=True, sort=False).to_dict(),
                         intervalo_abs_medio=iv.mean()))
    return pd.DataFrame(rows)


def examples(b):
    """D9: notas con soporte común, mismo signo de ΔS en las 3 semillas, mayor |ΔS| (semilla 2026),
    separadas al menos MIN_GAP notas dentro de la pieza."""
    signs = np.sign(b[[f"dS_{s}" for s in SEEDS]])
    cand = b[b.soporte_comun & (signs.nunique(axis=1) == 1)].reindex(
        b.dS.abs().sort_values(ascending=False).index).dropna(subset=["dS"])
    chosen = []
    for i, r in cand.iterrows():
        if all(r.pieza != c.pieza or abs(r.nota - c.nota) >= MIN_GAP for c in chosen):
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
    tests = ["Occidental", "Flamenco automático", "Flamenco manual", "Bach", "Bach (soporte común)"]
    labels = ["Occidental", "Flamenco\nautomático", "Flamenco\nmanual", "Bach\n(todo)", "Bach\n(soporte común)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for j, (c, name) in enumerate(CORPORA.items()):
        g = mx[mx.modelo == name]
        x = np.arange(len(tests)) + (j - 0.5) * 0.22
        main = [g[(g.test == t) & (g.semilla == MAIN)].bits.iloc[0] for t in tests]
        lo_, hi_ = ([g[g.test == t].bits.agg(f) for t in tests] for f in ["min", "max"])
        ax.vlines(x, lo_, hi_, color=COLORS[c], lw=2)
        ax.plot(x, main, "o", ms=8, color=COLORS[c], mec="#fcfcfb", mew=1.5, label=f"Modelo {name.lower()}")
    ax.set_xticks(range(len(tests)), labels)
    ax.set_xlabel("Conjunto de test")
    ax.set_ylabel("Sorpresa media de altura (bits/nota)")
    ax.set_title("Sorpresa media en cada test", loc="left", fontsize=10.5)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e9e8e2", lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    g = b.groupby("altura").agg(dS=("dS", "mean"), n=("dS", "size")).reset_index()
    g = g[g.n >= 10]
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.axvspan(nucleus[0] - 0.5, nucleus[1] + 0.5, color="#f1f0eb", lw=0)
    ax.axvspan(hi + 0.5, g.altura.max() + 0.5, color="#dddcd5", lw=0)
    for x, txt in [(nucleus[0], "núcleo del\ncorpus flamenco"), (hi + 1, "fuera del\nsoporte común")]:
        ax.text(x, 0.03, txt, transform=ax.get_xaxis_transform(), fontsize=8.5, color="#52514c", va="bottom")
    ax.plot(g.altura, g.dS, "o-", color="#52514c", ms=4, lw=1.2)
    ticks = list(range(60, 96, 6))
    ax.set_xticks(ticks, [note_name(t) for t in ticks])
    ax.set_xlabel("Altura de la nota de Bach")
    ax.set_ylabel("ΔS = S flamenco − S occidental (bits)")
    ax.set_title("ΔS en Bach según la altura (media por altura, ≥ 10 notas)", loc="left", fontsize=10.5)
    fig.suptitle("Misma arquitectura, distinto corpus de entrenamiento (semilla 2026; barras: rango de 3 semillas)",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "d_matriz_registro.png", dpi=200)
    plt.close(fig)


def figure_example(b, ex, lo, hi, nucleus):
    """Fragmento de Bach alrededor del primer ejemplo de D9: notas y sorpresa de los dos modelos."""
    style()
    top = ex.iloc[0]
    g = b[(b.pieza == top.pieza) & (b.nota.between(top.nota - 14, top.nota + 14))]
    marks = ex[(ex.pieza == top.pieza) & ex.nota.between(g.nota.min(), g.nota.max())]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 1.25]})
    a1.hlines(g.altura, g.nota - 0.38, g.nota + 0.38, color="#0b0b0b", lw=4)
    for _, r in marks.iterrows():
        a1.add_patch(plt.Rectangle((r.nota - 0.5, r.altura - 1.6), 1, 3.2, fill=False, ec="#0b0b0b", lw=1, ls="--"))
    for y, txt in [(nucleus[1] + 0.5, "techo del núcleo flamenco"), (hi + 0.5, "techo del soporte común")]:
        if g.altura.min() - 2 < y < g.altura.max() + 2:
            a1.axhline(y, color="#898781", lw=0.8, ls=":")
            a1.text(g.nota.min() - 0.6, y, txt, fontsize=8, color="#52514c", va="bottom", ha="left")
    p_lo, p_hi = g.altura.min(), g.altura.max()
    ticks = [t for t in range(p_lo - p_lo % 2, p_hi + 2, 4)]
    a1.set_yticks(ticks, [note_name(t) for t in ticks])
    a1.set_title(f"Ejemplo de la regla D9 ({top.pieza}, notas {g.nota.min()}–{g.nota.max()}): notas agudas, "
                 "por encima del núcleo del registro flamenco", loc="left", fontsize=10.5)
    for c, name in CORPORA.items():
        a2.plot(g.nota, g[f"S_{c}_{MAIN}"], "o-", ms=5, lw=1.8, color=COLORS[c], label=f"Modelo {name.lower()}")
    for _, r in marks.iterrows():
        a2.axvline(r.nota, color="#c3c2b7", lw=1, ls="--", zorder=0)
    a2.set_ylabel("Sorpresa (bits)")
    a2.set_xlabel("Nota de la pieza")
    a2.set_title("Sorpresa de cada modelo en esas mismas notas (semilla 2026)", loc="left", fontsize=10.5)
    a2.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    a2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    a2.grid(axis="y", color="#e9e8e2", lw=0.8)
    fig.savefig(FIG / "d_bach_ejemplo.png", dpi=200)
    plt.close(fig)


def main():
    split = json.loads((OUT / "d2_split.json").read_text())
    lo, hi = split["common_support"]
    sets = test_sets(split)
    S = score_all(sets)

    mx = matrix(S, sets, lo, hi)
    mx.to_csv(OUT / "d6_matrix.csv", index=False, float_format="%.4f")
    piv = mx[mx.semilla == MAIN].pivot(index="modelo", columns="test", values="bits")
    rng = mx.groupby(["modelo", "test"]).bits.agg(["min", "max"])
    print("D6. Sorpresa media de altura (bits/nota), semilla 2026:")
    with pd.option_context("display.width", 250):
        print(piv.round(3).to_string())
        print("rango entre semillas:\n" + rng.round(3).unstack(0).to_string())

    sp = pd.concat([specificity(S, s) for s in SEEDS])
    sp.to_csv(OUT / "d6_specificity.csv", index=False, float_format="%.4g")
    print("\nEspecificidad de corpus (ΔS = S_flamenco − S_occidental por secuencia):")
    with pd.option_context("display.width", 250):
        print(sp.round(4).to_string(index=False))

    b = bach_notes(S, sets, lo, hi)
    b.to_csv(OUT / "d8_bach_notes.csv", index=False, float_format="%.4f")
    stab = b[[f"dS_{s}" for s in SEEDS]].corr().round(3)
    print(f"\nD8. ΔS en Bach: media {b.dS.mean():+.3f} bits; con soporte común {b.dS[b.soporte_comun].mean():+.3f}; "
          f"fuera {b.dS[~b.soporte_comun].mean():+.3f} (n = {(~b.soporte_comun).sum()})")
    print("correlación de ΔS por nota entre semillas:\n" + stab.to_string())
    rv = register_vs_interval(b)
    rv.to_csv(OUT / "d8_register_interval.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(rv.round(3).to_string(index=False))
    desc = []
    for col in ["tipo_intervalo", "direccion", "clase"]:
        for sub, g in [("completo", b), ("soporte común", b[b.soporte_comun])]:
            t = g.groupby(col, observed=True).dS.agg(["mean", "size"])
            if col == "clase":
                t = t.reindex(NAMES)
            t = t.reset_index().rename(columns={col: "valor"})
            desc.append(t.assign(variable=col, notas=sub))
    desc = pd.concat(desc)[["variable", "notas", "valor", "mean", "size"]]
    desc.to_csv(OUT / "d8_by_category.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(desc[desc.notas == "soporte común"].round(3).to_string(index=False))

    rb, core_iv, core, nucleus = register_bands(b, split)
    rb.to_csv(OUT / "d8_register_bands.csv", index=False, float_format="%.4f")
    print("\nExploratorio: ΔS por banda de registro (Bach)\n" + rb.round(3).to_string(index=False))
    print(f"  núcleo: R² registro {r2(core.dS.to_numpy(), onehot(core.altura)):.3f}, R² intervalo "
          f"{r2(core.dS.to_numpy(), onehot(core.intervalo.clip(-12, 12))):.3f}; ΔS por intervalo:\n"
          + core_iv.round(3).to_string())

    ip = interval_profiles(split)
    ip.to_csv(OUT / "d5_intervals.csv", index=False, float_format="%.4f")
    print("\nD5. Distribución de intervalos (proporción):\n" + ip.round(3).to_string(index=False))

    ex = examples(b)
    ex["nota"] = ex.nota.astype(int)
    cols = ["pieza", "nota", "nombre", "intervalo", "contexto", f"S_western_{MAIN}", f"S_flamenco_{MAIN}", "dS"] + \
           [f"dS_{s}" for s in SEEDS]
    ex[cols].to_csv(OUT / "d9_examples.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 250):
        print("\nD9. Ejemplos:\n" + ex[cols].round(2).to_string(index=False))

    figure_matrix(mx, b, lo, hi, nucleus)
    figure_example(b, ex, lo, hi, nucleus)


if __name__ == "__main__":
    main()
