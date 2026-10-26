"""Block D, D2: flamenco split by singer, a matched Western corpus, and preliminary checks.

Nothing here looks at Bach to make a decision (its range is only reported), and cante2midi is
never used for training.
1. Flamenco: the 80 cante100 tracks that are not in cante2midi (D1). Each singer goes as a whole
   to a single set (train, validation or test). A deterministic random search (seed 2026) over
   singer assignments with about 12 test tracks and 8 validation tracks keeps the one that
   spreads the style families best (see `score`).
2. Western: Block C's 804 training melodies, in a fixed random order (seed 2026), taken whole
   until they match the number of notes in the flamenco training set; the next ones until they
   match validation. The Western test set is Block C's 143 validation melodies.
3. Checks: note counts, pitch ranges before and after augmentation (−6..+5), common support,
   and near-duplicates between test and training (an exact shared run of intervals covering
   at least 50 % of the test sequence).

Usage:  python src/d_split.py
Output: results/d/d2_split.json, d2_split_tracks.csv, d2_near_duplicates.csv
"""
import json
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

import d_audit as A
import nn_data as D

SEED, N_TEST, N_VAL, N_ITER = 2026, 12, 8, 20000
DUP_FRAC = 0.5
ALIASES = {"juan peña": "juan peña el lebrijano"}          # one singer listed under two names in the metadata
OUT = D.ROOT / "results" / "d"


def singer(name):
    s = " ".join(name.lower().split())
    return ALIASES.get(s, s)


def score(fam_test, fam_val):
    """Lower is better: families missing from test, families with more than 2 test tracks,
    families repeated in validation."""
    missing = sum(fam_test.get(f, 0) == 0 for f in FAMILIES)
    crowded = sum(max(0, c - 2) for c in fam_test.values())
    return missing + crowded + (sum(fam_val.values()) - len(fam_val))


def split_flamenco(tracks):
    """tracks: DataFrame with key, singer, family, notes. Returns dict key -> set."""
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
    """Whole melodies, in the given order from `start`, until the total is as close as possible to target."""
    total, k = 0, start
    while k < len(names) and total + lengths[names[k]] <= target:
        total += lengths[names[k]]
        k += 1
    if k < len(names) and (total + lengths[names[k]] - target) < (target - total):
        total += lengths[names[k]]
        k += 1
    return list(names[start:k]), total, k


def longest_run(a, b):
    """Longest exact shared run (in intervals) between two pitch sequences."""
    ea, eb = ("".join(chr(1000 + int(x)) for x in np.diff(s)) for s in (a, b))
    return SequenceMatcher(None, ea, eb, autojunk=False).find_longest_match(0, len(ea), 0, len(eb)).size


def near_duplicates(test, ref, label):
    rows = []
    for name, p in test.items():
        n_iv = len(p) - 1
        run, other = max((longest_run(p, q), r) for r, q in ref.items())
        rows.append(dict(test_set=label, sequence=name, intervals=n_iv, common_run=run, with_=other,
                         fraction=run / max(n_iv, 1), near_duplicate=run >= DUP_FRAC * n_iv))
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
    print(f"Flamenco: {len(tr)} tracks, {tr.singer.nunique()} singers; criterion (size deviation, "
          f"family spread, |share of test notes − 0.15|) = {key}")
    for s in ["train", "val", "test"]:
        g = tr[tr.set == s]
        print(f"  {s:5s}: {len(g):2d} tracks, {g.notes.sum():5d} notes, {g.singer.nunique():2d} singers | "
              f"families {g.family.value_counts().to_dict()}")
        if s != "train":
            print(f"         singers: {sorted(g.singer.unique())}")
    assert not (set(tr.singer[tr.set == "train"]) & set(tr.singer[tr.set != "train"]))
    tr[["key", "artist", "singer", "family", "notes", "set"]].to_csv(OUT / "d2_split_tracks.csv", index=False)

    # singers of the manual test set (cante2midi) who also appear in the flamenco training set
    m2m = A.meta(A.RAW / "cante2midi" / "cante2midi_meta.xml", "musicBrainz")
    man_singers = set(m2m.artist.map(singer))
    print(f"  cante2midi (manual test): {len(man_singers)} singers, {len(man_singers & set(tr.singer[tr.set == 'train']))} "
          f"of them also in the flamenco training set (unavoidable, as they come from the same anthologies)")

    # Western, matched by number of notes
    west = D.load_train()
    c_split = json.loads((D.ROOT / "results" / "nn" / "split.json").read_text())
    lengths = {k: len(v[0]) for k, v in west.items()}
    order = list(np.random.default_rng(SEED).permutation(sorted(c_split["train"])))
    f_train, f_val = (int(tr.notes[tr.set == s].sum()) for s in ["train", "val"])
    w_train, n_wt, k = match_notes(order, lengths, f_train)
    w_val, n_wv, _ = match_notes(order, lengths, f_val, start=k)
    w_test = sorted(c_split["val"])
    print(f"\nWestern: train {len(w_train)} melodies, {n_wt} notes (flamenco {f_train}; diff. {n_wt - f_train:+d}) | "
          f"validation {len(w_val)} melodies, {n_wv} notes (flamenco {f_val}; diff. {n_wv - f_val:+d}) | "
          f"test {len(w_test)} melodies, {sum(lengths[n] for n in w_test)} notes")
    sub = pd.Series([n.split("_")[0] if "_" in n else "chor" for n in w_train]).value_counts()
    print(f"  subcorpora in the Western training set: {sub.to_dict()}")

    # ranges before and after augmentation; common support
    F = {k: c100[k].pitch.values for k in tr.key}
    W = {k: west[k][0] for k in west}
    rng_ = {}
    for name, seqs in [("flamenco train", [F[k] for k in tr.key[tr.set == "train"]]),
                       ("western train", [W[k] for k in w_train])]:
        allp = np.concatenate(seqs)
        rng_[name] = (int(allp.min()) - 6, int(allp.max()) + 5)
        print(f"{name}: original {allp.min()}–{allp.max()} (p1–p99 {np.percentile(allp, 1):.0f}–"
              f"{np.percentile(allp, 99):.0f}); augmented {rng_[name][0]}–{rng_[name][1]}")
    common = (max(r[0] for r in rng_.values()), min(r[1] for r in rng_.values()))
    bp = np.concatenate([v[0] for v in D.load_test().values()])
    print(f"common support after augmentation: {common[0]}–{common[1]}; Bach notes inside it: "
          f"{((bp >= common[0]) & (bp <= common[1])).sum()}/{len(bp)} (reported only; it decides nothing)")

    # near-duplicates between test and training + validation
    f_ref = {k: F[k] for k in tr.key[tr.set != "test"]}
    w_ref = {k: W[k] for k in w_train + w_val}
    nd = pd.DataFrame(near_duplicates({k: W[k] for k in w_test}, w_ref, "western")
                      + near_duplicates({k: F[k] for k in tr.key[tr.set == "test"]}, f_ref, "flamenco automatic")
                      + near_duplicates({k: v.pitch.values for k, v in c2m.items()}, f_ref, "flamenco manual"))
    nd = nd.rename(columns={"with_": "with"})
    nd.to_csv(OUT / "d2_near_duplicates.csv", index=False, float_format="%.3f")
    print("\nNear-duplicates (shared run ≥ 50 % of the test sequence):")
    for s, g in nd.groupby("test_set", sort=False):
        print(f"  {s}: {g.near_duplicate.sum()}/{len(g)}; median fraction covered {g.fraction.median():.2f}, "
              f"max. {g.fraction.max():.2f}")

    (OUT / "d2_split.json").write_text(json.dumps(dict(
        seed=SEED, flamenco={s: sorted(tr.key[tr.set == s]) for s in ["train", "val", "test"]},
        flamenco_manual_test=sorted(c2m), western=dict(train=w_train, val=w_val, test=w_test),
        notes=dict(flamenco_train=f_train, flamenco_val=f_val, western_train=n_wt, western_val=n_wv),
        augmented_range={k: list(v) for k, v in rng_.items()}, common_support=list(common),
        near_duplicates_excluded={s: sorted(g.sequence[g.near_duplicate]) for s, g in nd.groupby("test_set")}),
        indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
