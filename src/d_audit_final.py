"""Bloque D, auditoría final: comprueba la descomposición por registro en Bach y su estabilidad
entre semillas, y la matriz de predicción cruzada, usando solo salidas ya guardadas.

No carga ni entrena ningún modelo: lee results/d/d8_bach_notes.csv (sorpresa por nota de las
6 GRU congeladas), d6_matrix.csv, d6_specificity.csv, d2_split.json y los datos de partida.

Uso:    python src/d_audit_final.py
Salida: results/d/d10_register_audit.csv, d10_seed_stability.csv
"""
import json

import numpy as np
import pandas as pd

import d_audit as A
import nn_data as D

OUT = D.ROOT / "results" / "d"
SEEDS = [2026, 2027, 2028]


def augmented_support(seqs):
    """Alturas observadas tras el aumento −6..+5 y si forman un rango sin huecos."""
    obs = {int(p) + k for s in seqs for p in s for k in range(-6, 6)}
    return obs, obs == set(range(min(obs), max(obs) + 1))


def main():
    split = json.loads((OUT / "d2_split.json").read_text())
    b = pd.read_csv(OUT / "d8_bach_notes.csv")
    bach = D.load_test()

    # 1. mismas 7.839 notas, alineadas con las piezas
    n_bach = sum(len(v[0]) for v in bach.values())
    aligned = all((b[b.pieza == k].altura.to_numpy() == v[0]).all() for k, v in bach.items())
    print(f"Notas en d8_bach_notes: {len(b)}; en las MIDI de Bach: {n_bach}; alturas alineadas: {aligned}")
    assert len(b) == n_bach and aligned and b.notna()[[f"dS_{s}" for s in SEEDS]].all().all()

    # 2. definición del soporte común: ¿rango mín–máx o conjunto observado?
    c100, _ = A.load_flamenco()
    west = D.load_train()
    obs_f, contig_f = augmented_support([c100[k].pitch.values for k in split["flamenco"]["train"]])
    obs_w, contig_w = augmented_support([west[k][0] for k in split["western"]["train"]])
    lo, hi = split["common_support"]
    inter = obs_f & obs_w
    print(f"Soporte guardado (rango): {lo}–{hi}. Alturas observadas tras el aumento: flamenco "
          f"{min(obs_f)}–{max(obs_f)} sin huecos = {contig_f}; occidental {min(obs_w)}–{max(obs_w)} sin huecos = "
          f"{contig_w}; intersección {min(inter)}–{max(inter)}, igual al rango = {inter == set(range(lo, hi + 1))}")
    in_obs = b.altura.isin(inter)
    assert (in_obs == b.soporte_comun).all(), "rango y conjunto observado no coinciden"

    fp = np.concatenate([c100[k].pitch.values for k in split["flamenco"]["train"]])
    c_lo, c_hi = (int(np.percentile(fp, q)) for q in (1, 99))
    groups = {"todo Bach": np.ones(len(b), bool), "soporte común": b.soporte_comun.to_numpy(),
              "fuera del soporte": ~b.soporte_comun.to_numpy(),
              f"núcleo flamenco ({c_lo}–{c_hi})": b.altura.between(c_lo, c_hi).to_numpy(),
              f"borde ({c_hi + 1}–{hi})": b.altura.between(c_hi + 1, hi).to_numpy()}

    # 3. descomposición por grupo y semilla: N, media, suma, aporte con signo y con valor absoluto
    rows = []
    for s in SEEDS:
        d = b[f"dS_{s}"].to_numpy()
        for g, m in groups.items():
            rows.append(dict(semilla=s, grupo=g, notas=int(m.sum()), S_occidental=b[f"S_western_{s}"][m].mean(),
                             S_flamenco=b[f"S_flamenco_{s}"][m].mean(), dS_media=d[m].mean(), dS_suma=d[m].sum(),
                             aporte_con_signo=d[m].sum() / d.sum(), aporte_absoluto=np.abs(d[m]).sum() / np.abs(d).sum()))
    ra = pd.DataFrame(rows)
    ra.to_csv(OUT / "d10_register_audit.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print("\n" + ra.round(3).to_string(index=False))
    for s, g in ra.groupby("semilla"):         # las medias ponderadas reproducen la media global
        parts = g[g.grupo.isin(["soporte común", "fuera del soporte"])]
        parts3 = g[g.grupo.str.startswith(("núcleo", "borde", "fuera"))]
        tot = g[g.grupo == "todo Bach"].iloc[0]
        print(f"semilla {s}: media ponderada (soporte + fuera) = {(parts.notas * parts.dS_media).sum() / parts.notas.sum():.4f}, "
              f"(núcleo + borde + fuera) = {(parts3.notas * parts3.dS_media).sum() / parts3.notas.sum():.4f}, "
              f"global = {tot.dS_media:.4f}")

    # 4. estabilidad entre semillas (tabla compacta)
    piv = ra.pivot(index="semilla", columns="grupo", values="dS_media")
    st = pd.DataFrame({"S_occidental_Bach": ra[ra.grupo == "todo Bach"].set_index("semilla").S_occidental,
                       "S_flamenco_Bach": ra[ra.grupo == "todo Bach"].set_index("semilla").S_flamenco,
                       "dS_global": piv["todo Bach"], "dS_soporte_comun": piv["soporte común"],
                       "aporte_fuera_con_signo": ra[ra.grupo == "fuera del soporte"].set_index("semilla").aporte_con_signo,
                       "dS_nucleo": piv[[c for c in piv if c.startswith("núcleo")][0]]})
    st.to_csv(OUT / "d10_seed_stability.csv", float_format="%.4f")
    print("\nEstabilidad entre semillas:\n" + st.round(3).to_string())

    # 5. matriz cruzada por semilla y especificidad por secuencia (ya calculadas en d_evaluate.py)
    mx = pd.read_csv(OUT / "d6_matrix.csv")
    tests = ["Occidental", "Flamenco automático", "Flamenco manual"]
    print("\nMatriz cruzada (bits/nota) y ganador por semilla:")
    for s in SEEDS:
        m = mx[mx.semilla == s].pivot(index="test", columns="modelo", values="bits").loc[tests]
        print(f"  {s}: " + "; ".join(f"{t}: occ {r.Occidental:.3f}, fla {r.Flamenco:.3f} -> "
                                     f"{'occidental' if r.Occidental < r.Flamenco else 'flamenco'}"
                                     for t, r in m.iterrows()))
    sp = pd.read_csv(OUT / "d6_specificity.csv")
    sp = sp[sp.test.isin(tests)]
    print("\nSecuencias en las que gana el modelo del propio corpus:")
    for _, r in sp.iterrows():
        own = r.secuencias_dS_positivo if r.test == "Occidental" else r.secuencias - r.secuencias_dS_positivo
        print(f"  semilla {r.semilla} {r.test}: {int(own)}/{int(r.secuencias)} (ΔS medio por secuencia {r.dS_media:+.3f})")

    # 6. unidades del test flamenco: cantaores
    tr = pd.read_csv(OUT / "d2_split_tracks.csv")
    m2m = A.meta(A.RAW / "cante2midi" / "cante2midi_meta.xml", "musicBrainz")
    print(f"\nTest flamenco automático: {(tr.set == 'test').sum()} pistas de {tr.singer[tr.set == 'test'].nunique()} "
          f"cantaores; test manual: 20 grabaciones de {m2m.artist.str.lower().nunique()} cantaores")


if __name__ == "__main__":
    main()
