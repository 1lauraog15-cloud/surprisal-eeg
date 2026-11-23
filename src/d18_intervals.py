"""Block D, D18: interval models and matched sequence lengths (plan fixed in docs/decisions.md, D18).

A 2 x 2 over the D14 design: representation (pitch, interval) x length (whole sequences, matched
lengths). The pitch x whole cell is D14 itself (its frozen models are re-scored, not retrained).
1. Data: the D14 split. Interval stream = semitone differences, -30..+30 stored as 0..60, no
   augmentation. Matched lengths: every flamenco sequence (and Bach) is cut into consecutive chunks
   whose lengths are drawn from the 419 Western training melodies (seed 2026, one generator per
   set); a remainder shorter than 8 notes is joined to the previous chunk. Western is unchanged.
2. Training: train_nn.train, unchanged (D14 settings, hidden 128, seeds 2026-2028), 3 processes.
   Each run is saved when it finishes; a new launch only does the missing ones. SHA-256 manifest.
3. Evaluation: per original sequence (chunks pooled back), DS = S_flamenco - S_western; wins of the
   same-corpus model per test set and seed; the D18 criterion; Bach by interval size.

Usage:  python src/d18_intervals.py train      (the 18 new training runs)
        python src/d18_intervals.py evaluate   (after training; nothing here changes the models)
Output: results/d18/models/*.pt + MANIFEST.json, d18_training.csv, d18_curves.csv,
        d18_sequences.csv, d18_wins.csv, d18_bach_intervals.csv
"""
import hashlib
import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
import torch

import d_audit as A
import d_evaluate as E
import nn_data as D
import train_nn as T
from nn_model import VOCAB, SeqGRU, surprisal

OUT = D.ROOT / "results" / "d18"
MODELS, RUNS = OUT / "models", OUT / "models" / "runs"
D14_MODELS = D.ROOT / "results" / "d" / "models"
SEEDS, HIDDEN, WORKERS = [2026, 2027, 2028], 128, 3
CHUNK_SEED, MIN_LEN, IV_MAX = 2026, 8, 30
CORPORA = ["flamenco", "western"]
CELLS = {"pitch_whole": ("pitch", False), "pitch_matched": ("pitch", True),
         "interval_whole": ("interval", False), "interval_matched": ("interval", True)}
NEW_CELLS = ["pitch_matched", "interval_whole", "interval_matched"]
# one chunk generator per set (fixed order, so adding a set never changes the others)
SET_IDS = {"flamenco_train": 0, "flamenco_val": 1, "Flamenco automatic": 2, "Flamenco manual": 3,
           "Same 20, automatic": 4, "Bach": 5}
OWN = {"Western": "western", "Western (with near-duplicates)": "western", "Flamenco automatic": "flamenco",
       "Flamenco manual": "flamenco", "Same 20, automatic": "flamenco"}


# ---------- data ----------
def to_intervals(pitches):
    """Semitone differences, shifted to 0..2*IV_MAX. The first note has no interval."""
    iv = np.diff(np.asarray(pitches, dtype=int))
    assert np.abs(iv).max(initial=0) <= IV_MAX, "interval outside the vocabulary"
    return iv + IV_MAX


def chunk(seq, lengths, rng):
    """Consecutive, non-overlapping chunks with lengths drawn from `lengths`; a remainder shorter
    than MIN_LEN is joined to the previous chunk. Concatenating the chunks gives back `seq`."""
    out, i = [], 0
    while i < len(seq):
        n = int(rng.choice(lengths))
        out.append(seq[i:i + n])
        i += n
    if len(out) > 1 and len(out[-1]) < MIN_LEN:
        out[-2] = np.concatenate([out[-2], out.pop()])
    return out


def western_lengths(split):
    west = D.load_train()
    return np.array([len(west[k][0]) for k in split["western"]["train"]])


def as_chunks(seqs, set_name, matched, lengths):
    """dict name -> list of pitch arrays (one whole sequence, or its chunks)."""
    if not matched or set_name not in SET_IDS:
        return {k: [np.asarray(p, dtype=int)] for k, p in seqs.items()}
    rng = np.random.default_rng([CHUNK_SEED, SET_IDS[set_name]])
    return {k: chunk(np.asarray(seqs[k], dtype=int), lengths, rng) for k in sorted(seqs)}


def encode(chunks, stream):
    """Network input for one chunk: pitches as they are, or intervals."""
    return chunks if stream == "pitch" else to_intervals(chunks)


def training_data(split, cell):
    """(train_seqs, val_seqs) per corpus for a cell, exactly as the network sees them."""
    stream, matched = CELLS[cell]
    lengths = western_lengths(split)
    c100, _ = A.load_flamenco()
    west = D.load_train()
    sets = {"flamenco": ({k: c100[k].pitch.values for k in split["flamenco"]["train"]},
                         {k: c100[k].pitch.values for k in split["flamenco"]["val"]}),
            "western": ({k: west[k][0] for k in split["western"]["train"]},
                        {k: west[k][0] for k in split["western"]["val"]})}
    out = {}
    for corpus, (tr, va) in sets.items():
        tr_c = as_chunks(tr, "flamenco_train" if corpus == "flamenco" else "western", matched, lengths)
        va_c = as_chunks(va, "flamenco_val" if corpus == "flamenco" else "western", matched, lengths)
        tr_s = [c for k in tr_c for c in tr_c[k]]
        va_s = [c for k in va_c for c in va_c[k]]
        if stream == "pitch":
            tr_s = [t for c in tr_s for t in D.transpositions(c)]      # augmentation as D14
        else:
            tr_s, va_s = [to_intervals(c) for c in tr_s], [to_intervals(c) for c in va_s]
        for s in tr_s + va_s:
            assert s.min() >= 0 and s.max() < VOCAB[stream], "event outside the vocabulary"
        out[corpus] = (tr_s, va_s)
    return out


# ---------- training ----------
def run_one(job):
    cell, corpus, seed = job
    tag = f"{cell}_{corpus}_h{HIDDEN}_s{seed}"
    path, info = MODELS / f"{tag}.pt", RUNS / f"{tag}.json"
    if path.exists() and info.exists():
        return tag, "already done"
    torch.set_num_threads(1)
    split = json.loads((D.ROOT / "results" / "d" / "d2_split.json").read_text())
    tr, va = training_data(split, cell)[corpus]
    stream = CELLS[cell][0]
    model, epoch, val_bits, curve, n_params = T.train(tr, va, stream, HIDDEN, seed)
    torch.save({"state_dict": model.state_dict(), "cell": cell, "corpus": corpus, "stream": stream,
                "hidden": HIDDEN, "seed": seed, "epoch": epoch}, path)
    row = dict(cell=cell, corpus=corpus, seed=seed, best_epoch=epoch, val_bits=val_bits, n_params=n_params,
               n_train_seqs=len(tr), n_train_events=sum(map(len, tr)), n_val_seqs=len(va),
               n_val_events=sum(map(len, va)))
    info.write_text(json.dumps(dict(row=row, curve=[dict(tag=tag, epoch=e, train_bits=a / np.log(2),
                                                         val_bits=b / np.log(2)) for e, a, b in curve])))
    return tag, f"epoch {epoch}, validation {val_bits:.4f} bits/event"


def train_all():
    RUNS.mkdir(parents=True, exist_ok=True)
    jobs = [(c, k, s) for c in NEW_CELLS for k in CORPORA for s in SEEDS]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for tag, msg in pool.imap_unordered(run_one, jobs):
            print(f"{tag}: {msg}", flush=True)
    rows, curves, manifest = [], [], {}
    for c, k, s in jobs:
        tag = f"{c}_{k}_h{HIDDEN}_s{s}"
        info = json.loads((RUNS / f"{tag}.json").read_text())
        rows.append(info["row"])
        curves += info["curve"]
        manifest[f"{tag}.pt"] = hashlib.sha256((MODELS / f"{tag}.pt").read_bytes()).hexdigest()
    pd.DataFrame(rows).to_csv(OUT / "d18_training.csv", index=False, float_format="%.5f")
    pd.DataFrame(curves).to_csv(OUT / "d18_curves.csv", index=False, float_format="%.5f")
    (MODELS / "MANIFEST.json").write_text(json.dumps(
        {"rule": "D18: D14 GRU and training, only the stream (pitch/interval) and the sequences change",
         "sha256": manifest}, indent=1))


# ---------- evaluation ----------
def load_model(cell, corpus, seed):
    if cell == "pitch_whole":
        return E.load_model(corpus, seed)                       # D14, checked against its own manifest
    path = MODELS / f"{cell}_{corpus}_h{HIDDEN}_s{seed}.pt"
    manifest = json.loads((MODELS / "MANIFEST.json").read_text())["sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name], "model file has changed"
    ck = torch.load(path)
    m = SeqGRU(VOCAB[ck["stream"]], hidden=ck["hidden"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def score(model, chunks, stream):
    """Per-event surprisal of a whole sequence, pooled over its chunks; plus the predicted intervals."""
    ic, iv = [], []
    for c in chunks:
        x = encode(c, stream)
        if len(x) == 0:
            continue
        ic.append(surprisal(model, x)[0])
        iv.append(np.diff(c) if stream == "interval" else np.r_[np.nan, np.diff(c)])
    return np.concatenate(ic), np.concatenate(iv)


def evaluate():
    split = json.loads((D.ROOT / "results" / "d" / "d2_split.json").read_text())
    lengths = western_lengths(split)
    sets = E.test_sets(split)
    seq_rows, bach_rows = [], []
    for cell, (stream, matched) in CELLS.items():
        chunked = {t: as_chunks(seqs, t, matched, lengths) for t, seqs in sets.items()}
        if matched:                                              # secondary: Bach as whole pieces
            chunked["Bach (whole pieces)"] = as_chunks(sets["Bach"], "Bach", False, lengths)
        for seed in SEEDS:
            models = {c: load_model(cell, c, seed) for c in CORPORA}
            res = {c: {t: {k: score(models[c], ch, stream) for k, ch in seqs.items()}
                       for t, seqs in chunked.items()} for c in CORPORA}
            for t, seqs in chunked.items():
                for k in seqs:
                    sf, iv = res["flamenco"][t][k]
                    sw, _ = res["western"][t][k]
                    seq_rows.append(dict(cell=cell, seed=seed, test=t, sequence=k, chunks=len(seqs[k]),
                                         events=len(sf), S_flamenco=sf.mean(), S_western=sw.mean(),
                                         dS=(sf - sw).mean()))
                    if t.startswith("Bach") and stream == "interval":
                        bach_rows.append(pd.DataFrame(dict(cell=cell, seed=seed, test=t, piece=k,
                                                           interval=iv, dS=sf - sw)))
            print(f"{cell} seed {seed}: scored", flush=True)
    sq = pd.DataFrame(seq_rows)
    sq.to_csv(OUT / "d18_sequences.csv", index=False, float_format="%.5f")

    wins = []
    for (cell, seed, t), g in sq.groupby(["cell", "seed", "test"], sort=False):
        w = (g.dS > 0) if OWN.get(t) == "western" else (g.dS < 0) if t in OWN else pd.Series(dtype=bool)
        bits = g.events @ g.S_flamenco / g.events.sum(), g.events @ g.S_western / g.events.sum()
        wins.append(dict(cell=cell, seed=seed, test=t, sequences=len(g),
                         same_corpus_wins=int(w.sum()) if t in OWN else np.nan,
                         share=w.mean() if t in OWN else np.nan,
                         bits_flamenco=bits[0], bits_western=bits[1], dS_per_note=bits[0] - bits[1],
                         dS_mean_per_sequence=g.dS.mean()))
    wn = pd.DataFrame(wins)
    wn.to_csv(OUT / "d18_wins.csv", index=False, float_format="%.4f")

    if bach_rows:
        bn = pd.concat(bach_rows)
        bn["interval_type"] = pd.cut(bn.interval.abs(), E.INTERVAL_BINS, labels=E.INTERVAL_TYPES)
        bi = bn.groupby(["cell", "test", "seed", "interval_type"], observed=True).dS.agg(["mean", "size"]).reset_index()
        bi.to_csv(OUT / "d18_bach_intervals.csv", index=False, float_format="%.4f")

    main_sets = ["Western", "Flamenco automatic", "Flamenco manual"]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print("\nSame-corpus wins per test set (sequences), by cell and seed:")
        piv = wn[wn.test.isin(main_sets + ["Same 20, automatic"])].assign(
            wins=lambda d: d.same_corpus_wins.astype(int).astype(str) + "/" + d.sequences.astype(str))
        print(piv.pivot_table(index=["cell", "seed"], columns="test", values="wins", aggfunc="first")
              [main_sets + ["Same 20, automatic"]].to_string())
        print("\nMean ΔS per note (bits; S_flamenco − S_western):")
        print(wn.pivot_table(index=["cell", "seed"], columns="test", values="dS_per_note").round(3).to_string())
        if bach_rows:
            print("\nBach, interval models: ΔS by interval size (mean, notes)")
            print(bi[bi.test == "Bach"].pivot_table(index=["cell", "interval_type"], columns="seed",
                                                    values="mean", observed=True).round(3).to_string())

    print("\nD18 criterion (primary cell interval_matched; and every cell, for comparison):")
    for cell in CELLS:
        g = wn[(wn.cell == cell) & wn.test.isin(main_sets)]
        lowest = g.groupby("test").share.min()
        verdict = ("survives clearly" if (lowest >= 0.8).all() else "survives" if (lowest > 0.5).all()
                   else "partly survives" if (lowest > 0.5).any() else "does not survive")
        print(f"  {cell:17s} lowest share over seeds: " +
              ", ".join(f"{t} {lowest[t]:.2f}" for t in main_sets) + f"  -> {verdict}")


if __name__ == "__main__":
    {"train": train_all, "evaluate": evaluate}[sys.argv[1]]()
