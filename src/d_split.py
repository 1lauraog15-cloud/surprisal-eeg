"""Bloque D, D2: división flamenca por cantaor, corpus occidental igualado y comprobaciones previas.

Nada de aquí mira Bach para decidir (solo se informa de su rango) ni usa cante2midi para entrenar.
1. Flamenco: las 80 pistas de cante100 que no están en cante2midi (D1). Cada cantaor va entero a
   un solo conjunto (train, validación o test). Búsqueda aleatoria determinista (semilla 2026)
   de asignaciones de cantaores con ~12 pistas de test y ~8 de validación, quedándose con la
   que mejor reparte las familias de estilo (ver `score`).
2. Occidental: de las 804 melodías de entrenamiento de C, en un orden aleatorio fijo (semilla
   2026), melodías enteras hasta igualar las notas del train flamenco; las siguientes, hasta
   igualar las de validación. Test occidental = las 143 melodías de validación de C.
3. Comprobaciones: notas, rangos de altura antes y después del aumento (−6..+5), soporte común,
   y casi-duplicados entre test y entrenamiento (fragmento común exacto de intervalos que
   cubre ≥ 50 % de la secuencia de test).

Uso:    python src/d_split.py
Salida: results/d/d2_split.json, d2_split_tracks.csv, d2_near_duplicates.csv
"""
import json
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

import d_audit as A
import nn_data as D

SEED, N_TEST, N_VAL, N_ITER = 2026, 12, 8, 20000
DUP_FRAC = 0.5
ALIASES = {"juan peña": "juan peña el lebrijano"}          # mismo cantaor con dos nombres en los metadatos
OUT = D.ROOT / "results" / "d"


def singer(name):
    s = " ".join(name.lower().split())
    return ALIASES.get(s, s)


def score(fam_test, fam_val):
    """Menor es mejor: familias ausentes del test, familias con > 2 pistas de test,
    familias repetidas en validación."""
    missing = sum(fam_test.get(f, 0) == 0 for f in FAMILIES)
    crowded = sum(max(0, c - 2) for c in fam_test.values())
    return missing + crowded + (sum(fam_val.values()) - len(fam_val))


def split_flamenco(tracks):
    """tracks: DataFrame con key, singer, family, notes. Devuelve dict key -> conjunto."""
    rng = np.random.default_rng(SEED)
    singers = sorted(tracks.singer.unique())
    by_singer = {s: tracks[tracks.singer == s] for s in singers}
    best, best_key = None, None
    for _ in range(N_ITER):
        assign, n = {}, {"test": 0, "val": 0}
        for s in rng.permutation(singers):
            k = len(by_singer[s])
            if n["test"] < N_TEST and n["test"] + k <= N_TEST + 1:
                assign[s], n["test"] = "test", n["test"] + k
            elif n["val"] < N_VAL and n["val"] + k <= N_VAL + 1:
                assign[s], n["val"] = "val", n["val"] + k
            else:
                assign[s] = "train"
        if abs(n["test"] - N_TEST) + abs(n["val"] - N_VAL) > 1:
            continue
        sets = tracks.singer.map(assign)
        fam_t = tracks.family[sets == "test"].value_counts().to_dict()
        fam_v = tracks.family[sets == "val"].value_counts().to_dict()
        frac = tracks.notes[sets == "test"].sum() / tracks.notes.sum()
        key = (abs(n["test"] - N_TEST) + abs(n["val"] - N_VAL), score(fam_t, fam_v), round(abs(frac - 0.15), 3))
        if best_key is None or key < best_key:
            best, best_key = dict(zip(tracks.key, sets)), key
    return best, best_key


def match_notes(names, lengths, target, start=0):
    """Melodías enteras en el orden dado desde `start` hasta quedar lo más cerca posible de target."""
    total, k = 0, start
    while k < len(names) and total + lengths[names[k]] <= target:
        total += lengths[names[k]]
        k += 1
    if k < len(names) and (total + lengths[names[k]] - target) < (target - total):
        total += lengths[names[k]]
        k += 1
    return list(names[start:k]), total, k


def longest_run(a, b):
    """Fragmento común exacto más largo (en intervalos) entre dos secuencias de alturas."""
    ea, eb = ("".join(chr(1000 + int(x)) for x in np.diff(s)) for s in (a, b))
    return SequenceMatcher(None, ea, eb, autojunk=False).find_longest_match(0, len(ea), 0, len(eb)).size


def near_duplicates(test, ref, label):
    rows = []
    for name, p in test.items():
        n_iv = len(p) - 1
        run, other = max((longest_run(p, q), r) for r, q in ref.items())
        rows.append(dict(test_set=label, secuencia=name, intervalos=n_iv, fragmento_comun=run, con=other,
                         fraccion=run / max(n_iv, 1), casi_duplicado=run >= DUP_FRAC * n_iv))
    return rows


def main():
    global FAMILIES
    c100, c2m = A.load_flamenco()
    meta = A.meta(A.RAW / "cante100" / "cante100Meta.xml", "musicBrainzID")
    meta["key"] = list(c100)
    shared = set(pd.read_csv(OUT / "d1_overlap.csv").cante100)
    tr = meta[~meta.key.isin(shared)].copy()
    tr["singer"] = tr.artist.map(singer)
    tr["notes"] = [len(c100[k]) for k in tr.key]
    FAMILIES = sorted(tr.family.unique())
    assign, key = split_flamenco(tr)
    tr["set"] = tr.key.map(assign)
    print(f"Flamenco: {len(tr)} pistas, {tr.singer.nunique()} cantaores; criterio (desvío de tamaño, "
          f"reparto de familias, |fracción de notas de test − 0,15|) = {key}")
    for s in ["train", "val", "test"]:
        g = tr[tr.set == s]
        print(f"  {s:5s}: {len(g):2d} pistas, {g.notes.sum():5d} notas, {g.singer.nunique():2d} cantaores | "
              f"familias {g.family.value_counts().to_dict()}")
        if s != "train":
            print(f"         cantaores: {sorted(g.singer.unique())}")
    assert not (set(tr.singer[tr.set == "train"]) & set(tr.singer[tr.set != "train"]))
    tr[["key", "artist", "singer", "family", "notes", "set"]].to_csv(OUT / "d2_split_tracks.csv", index=False)

    # cantaores del test manual (cante2midi) que también están en el train flamenco
    m2m = A.meta(A.RAW / "cante2midi" / "cante2midi_meta.xml", "musicBrainz")
    man_singers = set(m2m.artist.map(singer))
    print(f"  cante2midi (test manual): {len(man_singers)} cantaores, {len(man_singers & set(tr.singer[tr.set == 'train']))} "
          f"también en el train flamenco (inevitable: son de las mismas antologías)")

    # occidental igualado por número de notas
    west = D.load_train()
    c_split = json.loads((D.ROOT / "results" / "nn" / "split.json").read_text())
    lengths = {k: len(v[0]) for k, v in west.items()}
    order = list(np.random.default_rng(SEED).permutation(sorted(c_split["train"])))
    f_train, f_val = (int(tr.notes[tr.set == s].sum()) for s in ["train", "val"])
    w_train, n_wt, k = match_notes(order, lengths, f_train)
    w_val, n_wv, _ = match_notes(order, lengths, f_val, start=k)
    w_test = sorted(c_split["val"])
    print(f"\nOccidental: train {len(w_train)} melodías, {n_wt} notas (flamenco {f_train}; dif. {n_wt - f_train:+d}) | "
          f"validación {len(w_val)} melodías, {n_wv} notas (flamenco {f_val}; dif. {n_wv - f_val:+d}) | "
          f"test {len(w_test)} melodías, {sum(lengths[n] for n in w_test)} notas")
    sub = pd.Series([n.split("_")[0] if "_" in n else "chor" for n in w_train]).value_counts()
    print(f"  subcorpus del train occidental: {sub.to_dict()}")

    # rangos antes y después del aumento; soporte común
    F = {k: c100[k].pitch.values for k in tr.key}
    W = {k: west[k][0] for k in west}
    rng_ = {}
    for name, seqs in [("flamenco train", [F[k] for k in tr.key[tr.set == "train"]]),
                       ("occidental train", [W[k] for k in w_train])]:
        allp = np.concatenate(seqs)
        rng_[name] = (int(allp.min()) - 6, int(allp.max()) + 5)
        print(f"{name}: original {allp.min()}–{allp.max()} (p1–p99 {np.percentile(allp, 1):.0f}–"
              f"{np.percentile(allp, 99):.0f}); con aumento {rng_[name][0]}–{rng_[name][1]}")
    common = (max(r[0] for r in rng_.values()), min(r[1] for r in rng_.values()))
    bp = np.concatenate([v[0] for v in D.load_test().values()])
    print(f"soporte común tras el aumento: {common[0]}–{common[1]}; notas de Bach dentro: "
          f"{((bp >= common[0]) & (bp <= common[1])).sum()}/{len(bp)} (solo se informa; no decide nada)")

    # casi-duplicados entre test y entrenamiento + validación
    f_ref = {k: F[k] for k in tr.key[tr.set != "test"]}
    w_ref = {k: W[k] for k in w_train + w_val}
    nd = pd.DataFrame(near_duplicates({k: W[k] for k in w_test}, w_ref, "occidental")
                      + near_duplicates({k: F[k] for k in tr.key[tr.set == "test"]}, f_ref, "flamenco automático")
                      + near_duplicates({k: v.pitch.values for k, v in c2m.items()}, f_ref, "flamenco manual"))
    nd.to_csv(OUT / "d2_near_duplicates.csv", index=False, float_format="%.3f")
    print("\nCasi-duplicados (fragmento común ≥ 50 % de la secuencia de test):")
    for s, g in nd.groupby("test_set", sort=False):
        print(f"  {s}: {g.casi_duplicado.sum()}/{len(g)}; fracción cubierta mediana {g.fraccion.median():.2f}, "
              f"máx. {g.fraccion.max():.2f}")

    (OUT / "d2_split.json").write_text(json.dumps(dict(
        seed=SEED, flamenco={s: sorted(tr.key[tr.set == s]) for s in ["train", "val", "test"]},
        flamenco_manual_test=sorted(c2m), western=dict(train=w_train, val=w_val, test=w_test),
        notes=dict(flamenco_train=f_train, flamenco_val=f_val, western_train=n_wt, western_val=n_wv),
        augmented_range={k: list(v) for k, v in rng_.items()}, common_support=list(common),
        near_duplicates_excluded={s: sorted(g.secuencia[g.casi_duplicado]) for s, g in nd.groupby("test_set")}),
        indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
