"""Block D, D1: audit of the flamenco data before anything is trained.

Checks cante100 (automatic transcription) and cante2midi (manual transcription): tracks,
notes, pitch range, notes per track, invalid values, quantisation, transcription problems
(overlaps, very short notes, octave leaps) and whether the two share recordings (metadata:
MusicBrainz ID, anthology/CD/track, singer and title). For shared recordings it compares the
two transcriptions note by note. The Western corpus and Bach are added as a reference for the
pitch range, with and without Block C's transposition augmentation (−6..+5).

It reads the .notes / .notes.csv text files and not the .mid files, which carry an extra A4
at the start for alignment with the audio (see the cante100 and cante2midi READMEs).

Usage:  python src/d_audit.py
Output: results/d/d1_corpora.csv, d1_overlap.csv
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
TOL = 0.05                                  # s, for matching notes between transcriptions


def read_notes(path):
    """(onset s, duration s, MIDI pitch) sorted by onset."""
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
    """seqs: dict name -> note table (or an array of pitches, without timing)."""
    P = [np.asarray(s["pitch"] if isinstance(s, pd.DataFrame) else s, float) for s in seqs.values()]
    allp = np.concatenate(P)
    iv = np.concatenate([np.diff(p) for p in P])
    n = np.array([len(p) for p in P])
    row = dict(corpus=name, tracks=len(P), notes=int(n.sum()), notes_min=int(n.min()), notes_median=float(np.median(n)),
               notes_max=int(n.max()), pitch_min=int(allp.min()), pitch_max=int(allp.max()),
               pitch_p1=np.percentile(allp, 1), pitch_p99=np.percentile(allp, 99),
               invalid=int((~np.isfinite(allp) | (allp < 0) | (allp > 127)).sum()),
               non_integer=int((allp != np.round(allp)).sum()),
               repetitions=(iv == 0).mean(), leaps_octave_or_more=(np.abs(iv) >= 12).mean(),
               mean_abs_interval=np.abs(iv).mean())
    if isinstance(next(iter(seqs.values())), pd.DataFrame):
        T = list(seqs.values())
        row.update(overlaps=int(sum((t.onset.values[:-1] + t.dur.values[:-1] > t.onset.values[1:] + 1e-3).sum() for t in T)),
                   notes_under_50ms=int(sum((t.dur < 0.05).sum() for t in T)),
                   notes_under_100ms=int(sum((t.dur < 0.10).sum() for t in T)),
                   gaps_over_2s=int(sum((np.diff(t.onset) > 2).sum() for t in T)))
    return row


def match(ref, est, tol=TOL, pitch=True):
    """Precision and recall of est against ref (onset ± tol and, if pitch, the same pitch). Greedy, one to one."""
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

    # 1. shared recordings? (metadata)
    rows = []
    for i, r in m2m.iterrows():
        same = m100[(m100.mbid == r.mbid) | ((m100.anthology == r.anthology) & (m100.cd == r.cd) &
                                             (m100.track == r.track))]
        j = int(same.index[0]) if len(same) else None
        row = dict(cante2midi=k2m[i], cante100=k100[j] if j is not None else "", family=m100.family[j] if j is not None else "",
                   same_musicbrainz=bool(j is not None and m100.mbid[j] == r.mbid),
                   same_source=bool(j is not None and (m100.anthology[j], m100.cd[j], m100.track[j]) ==
                                    (r.anthology, r.cd, r.track)),
                   same_title=bool(j is not None and m100.title[j].lower() == r.title.lower()))
        if j is not None:                    # same recording: how close are the two transcriptions?
            ref, est = c2m[k2m[i]], c100[k100[j]]
            row.update(notes_manual=len(ref), notes_auto=len(est))
            row["precision_onset"], row["recall_onset"] = match(ref, est, pitch=False)
            row["precision_onset_pitch"], row["recall_onset_pitch"] = match(ref, est)
            auto2 = read_notes(next(C2M_AUTO.glob(k2m[i] + "*.notes.csv")))
            row["auto_cante2midi_equals_cante100"] = bool(len(auto2) == len(est) and
                                                         np.allclose(auto2.values, est.values, atol=1e-3))
        rows.append(row)
    ov = pd.DataFrame(rows)
    ov.to_csv(OUT / "d1_overlap.csv", index=False, float_format="%.3f")
    print("cante2midi recordings that are also in cante100 (metadata):",
          f"{ov.cante100.astype(bool).sum()}/20 | same MusicBrainz {ov.same_musicbrainz.sum()}, same source "
          f"{ov.same_source.sum()}, same title {ov.same_title.sum()}")
    print("  cante100 families involved:", ov.family.value_counts().to_dict())
    print(f"  automatic vs manual on the same recording (±{TOL * 1000:.0f} ms): onset P/R "
          f"{ov.precision_onset.mean():.2f}/{ov.recall_onset.mean():.2f}; onset + pitch P/R "
          f"{ov.precision_onset_pitch.mean():.2f}/{ov.recall_onset_pitch.mean():.2f}")
    print("  cante2midi's automatic transcription is identical to cante100's:",
          f"{ov.auto_cante2midi_equals_cante100.sum()}/20")
    print(f"  within cante100: unique MusicBrainz IDs {m100.mbid.nunique()}/100, unique titles "
          f"{m100.title.str.lower().nunique()}/100; singers {m100.artist.nunique()} "
          f"(most frequent: {m100.artist.value_counts().head(3).to_dict()})")

    # 2. corpus description (with Western and Bach as a reference for the range)
    west = {k: v[0] for k, v in D.load_train().items()}
    bach = {k: v[0] for k, v in D.load_test().items()}
    shared = set(ov.cante100)
    rows = [describe("cante100 (automatic, 100)", c100),
            describe("cante100 without the 20 cante2midi recordings (80)",
                     {k: v for k, v in c100.items() if k not in shared}),
            describe("cante100, the 20 cante2midi recordings (automatic)", {k: c100[k] for k in ov.cante100}),
            describe("cante2midi (manual, 20)", c2m),
            describe("Western (largeWestern, 947)", west), describe("Bach (10 pieces)", bach)]
    corp = pd.DataFrame(rows)
    corp.to_csv(OUT / "d1_corpora.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n" + corp.round(3).to_string(index=False))

    # 3. effective range with C's augmentation (−6..+5) and the Bach notes that fall outside it
    bp = np.concatenate(list(bach.values()))
    for name, seqs in [("flamenco (cante100)", {k: v.pitch.values for k, v in c100.items()}), ("Western", west)]:
        allp = np.concatenate(list(seqs.values()))
        lo, hi = allp.min() - 6, allp.max() + 5
        print(f"{name}: original range {allp.min()}–{allp.max()}, augmented {lo}–{hi}; "
              f"Bach notes outside it: {((bp < lo) | (bp > hi)).sum()}/{len(bp)}; "
              f"outside the original range: {((bp < allp.min()) | (bp > allp.max())).sum()}")


if __name__ == "__main__":
    main()
