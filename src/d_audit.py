"""Bloque D, D1: auditoría de los datos de flamenco antes de entrenar nada.

Comprueba en cante100 (transcripción automática) y cante2midi (transcripción manual):
pistas, notas, rango de altura, notas por pista, valores inválidos, cuantización, problemas
de transcripción (solapes, notas muy cortas, saltos de octava) y si comparten grabaciones
(metadatos: ID de MusicBrainz, antología/CD/pista, intérprete y título). Para las grabaciones
compartidas compara las dos transcripciones nota a nota. Añade el corpus occidental y Bach
como referencia del rango de altura, con y sin el aumento por transposición de C (−6..+5).

Se leen los .notes / .notes.csv (texto) y no los .mid, que llevan un La4 añadido al principio
para alinear con el audio (README de cante100 y cante2midi).

Uso:    python src/d_audit.py
Salida: results/d/d1_corpora.csv, d1_overlap.csv
"""
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

import nn_data as D

RAW = D.ROOT / "data" / "raw" / "flamenco"
C100 = RAW / "cante100" / "cante100_automaticTranscription"
C2M = RAW / "cante2midi" / "cante2midi_groundTruth"
C2M_AUTO = RAW / "cante2midi" / "cante2midi_automaticTranscription"
OUT = D.ROOT / "results" / "d"
TOL = 0.05                                  # s, para emparejar notas entre transcripciones


def read_notes(path):
    """(inicio s, duración s, altura MIDI) en orden de inicio."""
    t = pd.read_csv(path, header=None, usecols=[0, 1, 2], names=["onset", "dur", "pitch"], skipinitialspace=True)
    return t.sort_values("onset", kind="stable").reset_index(drop=True)


def load_flamenco():
    c100 = {f.name.removesuffix(".notes.csv"): read_notes(f) for f in sorted(C100.glob("*.notes.csv"))}
    c2m = {f.name.removesuffix(".notes"): read_notes(f) for f in sorted(C2M.glob("*.notes"))}
    return c100, c2m


def meta(path, mb_tag):
    rows = []
    for t in ET.parse(path).getroot():
        g = lambda k: (t.find(".//" + k).text or "").strip() if t.find(".//" + k) is not None else ""
        rows.append(dict(id=int(t.get("id")), anthology=g("anthology"), cd=g("cd-no"), track=g("track-no"),
                         artist=g("artist"), title=g("title"), style=g("style"), family=g("style_family"),
                         mbid=g(mb_tag)))
    return pd.DataFrame(rows)


def describe(name, seqs):
    """seqs: dict nombre -> tabla de notas (o array de alturas, sin tiempos)."""
    P = [np.asarray(s["pitch"] if isinstance(s, pd.DataFrame) else s, float) for s in seqs.values()]
    allp = np.concatenate(P)
    iv = np.concatenate([np.diff(p) for p in P])
    n = np.array([len(p) for p in P])
    row = dict(corpus=name, pistas=len(P), notas=int(n.sum()), notas_min=int(n.min()), notas_mediana=float(np.median(n)),
               notas_max=int(n.max()), altura_min=int(allp.min()), altura_max=int(allp.max()),
               altura_p1=np.percentile(allp, 1), altura_p99=np.percentile(allp, 99),
               invalidas=int((~np.isfinite(allp) | (allp < 0) | (allp > 127)).sum()),
               no_enteras=int((allp != np.round(allp)).sum()),
               repeticiones=(iv == 0).mean(), saltos_octava_o_mas=(np.abs(iv) >= 12).mean(),
               intervalo_abs_medio=np.abs(iv).mean())
    if isinstance(next(iter(seqs.values())), pd.DataFrame):
        T = list(seqs.values())
        row.update(solapes=int(sum((t.onset.values[:-1] + t.dur.values[:-1] > t.onset.values[1:] + 1e-3).sum() for t in T)),
                   notas_menos_50ms=int(sum((t.dur < 0.05).sum() for t in T)),
                   notas_menos_100ms=int(sum((t.dur < 0.10).sum() for t in T)),
                   huecos_mas_2s=int(sum((np.diff(t.onset) > 2).sum() for t in T)))
    return row


def match(ref, est, tol=TOL, pitch=True):
    """Precisión y exhaustividad de est frente a ref (inicio ± tol y, si pitch, misma altura). Voraz 1 a 1."""
    used, hits = np.zeros(len(est), bool), 0
    eo, ep = est.onset.values, est.pitch.values
    for o, p in zip(ref.onset.values, ref.pitch.values):
        c = np.flatnonzero(~used & (np.abs(eo - o) <= tol) & ((ep == p) if pitch else True))
        if len(c):
            used[c[np.argmin(np.abs(eo[c] - o))]] = True
            hits += 1
    return hits / len(est), hits / len(ref)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c100, c2m = load_flamenco()
    m100 = meta(RAW / "cante100" / "cante100Meta.xml", "musicBrainzID")
    m2m = meta(RAW / "cante2midi" / "cante2midi_meta.xml", "musicBrainz")
    k100, k2m = list(c100), list(c2m)
    assert len(k100) == len(m100) == 100 and len(k2m) == len(m2m) == 20

    # 1. ¿grabaciones compartidas? (metadatos)
    rows = []
    for i, r in m2m.iterrows():
        same = m100[(m100.mbid == r.mbid) | ((m100.anthology == r.anthology) & (m100.cd == r.cd) &
                                             (m100.track == r.track))]
        j = int(same.index[0]) if len(same) else None
        row = dict(cante2midi=k2m[i], cante100=k100[j] if j is not None else "", familia=m100.family[j] if j is not None else "",
                   mismo_musicbrainz=bool(j is not None and m100.mbid[j] == r.mbid),
                   misma_fuente=bool(j is not None and (m100.anthology[j], m100.cd[j], m100.track[j]) ==
                                     (r.anthology, r.cd, r.track)),
                   mismo_titulo=bool(j is not None and m100.title[j].lower() == r.title.lower()))
        if j is not None:                    # misma grabación: ¿cuánto se parecen las dos transcripciones?
            ref, est = c2m[k2m[i]], c100[k100[j]]
            row.update(notas_manual=len(ref), notas_auto=len(est))
            row["precision_inicio"], row["exhaustividad_inicio"] = match(ref, est, pitch=False)
            row["precision_inicio_altura"], row["exhaustividad_inicio_altura"] = match(ref, est)
            auto2 = read_notes(next(C2M_AUTO.glob(k2m[i] + "*.notes.csv")))
            row["auto_cante2midi_igual_a_cante100"] = bool(len(auto2) == len(est) and
                                                          np.allclose(auto2.values, est.values, atol=1e-3))
        rows.append(row)
    ov = pd.DataFrame(rows)
    ov.to_csv(OUT / "d1_overlap.csv", index=False, float_format="%.3f")
    print("Grabaciones de cante2midi que también están en cante100 (metadatos):",
          f"{ov.cante100.astype(bool).sum()}/20 | mismo MusicBrainz {ov.mismo_musicbrainz.sum()}, misma fuente "
          f"{ov.misma_fuente.sum()}, mismo título {ov.mismo_titulo.sum()}")
    print("  familias de cante100 afectadas:", ov.familia.value_counts().to_dict())
    print(f"  acuerdo automática vs manual en la misma grabación (±{TOL * 1000:.0f} ms): inicio P/R "
          f"{ov.precision_inicio.mean():.2f}/{ov.exhaustividad_inicio.mean():.2f}; inicio + altura P/R "
          f"{ov.precision_inicio_altura.mean():.2f}/{ov.exhaustividad_inicio_altura.mean():.2f}")
    print("  la transcripción automática de cante2midi es la misma que la de cante100:",
          f"{ov.auto_cante2midi_igual_a_cante100.sum()}/20")
    print(f"  dentro de cante100: IDs de MusicBrainz únicos {m100.mbid.nunique()}/100, títulos únicos "
          f"{m100.title.str.lower().nunique()}/100; intérpretes {m100.artist.nunique()} "
          f"(más frecuentes: {m100.artist.value_counts().head(3).to_dict()})")

    # 2. descripción de los corpus (+ occidental y Bach como referencia del rango)
    west = {k: v[0] for k, v in D.load_train().items()}
    bach = {k: v[0] for k, v in D.load_test().items()}
    shared = set(ov.cante100)
    rows = [describe("cante100 (automática, 100)", c100),
            describe("cante100 sin las 20 de cante2midi (80)", {k: v for k, v in c100.items() if k not in shared}),
            describe("cante100, las 20 de cante2midi (automática)", {k: c100[k] for k in ov.cante100}),
            describe("cante2midi (manual, 20)", c2m),
            describe("occidental (largeWestern, 947)", west), describe("Bach (10 piezas)", bach)]
    corp = pd.DataFrame(rows)
    corp.to_csv(OUT / "d1_corpora.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n" + corp.round(3).to_string(index=False))

    # 3. rango efectivo con el aumento de C (−6..+5) y notas de Bach fuera de él
    bp = np.concatenate(list(bach.values()))
    for name, seqs in [("flamenco (cante100)", {k: v.pitch.values for k, v in c100.items()}), ("occidental", west)]:
        allp = np.concatenate(list(seqs.values()))
        lo, hi = allp.min() - 6, allp.max() + 5
        print(f"{name}: rango original {allp.min()}–{allp.max()}, con aumento {lo}–{hi}; "
              f"notas de Bach fuera: {((bp < lo) | (bp > hi)).sum()}/{len(bp)}; "
              f"fuera del rango original: {((bp < allp.min()) | (bp > allp.max())).sum()}")


if __name__ == "__main__":
    main()
