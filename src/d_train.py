"""Block D, D3: the pitch GRU trained on the Western corpus or on the flamenco corpus (D14).

The procedure is Block C's, unchanged: `train_nn.train` and `train_nn.sequences` are reused
(transposition augmentation −6..+5 on the training set only), with the size chosen in C for
pitch with augmentation (128). Seeds 2026 (main), 2027 and 2028 (stability). Neither Bach nor
the test sets play any part: early stopping uses only each corpus's validation set. The models
are frozen with SHA-256.

The 6 training runs go in parallel (3 single-thread processes) and each one is saved when it
finishes (checkpoint + summary in models/runs/); after an interruption, a new launch only does
the runs that are missing.

Usage:  python src/d_train.py   (after d_split.py)
Output: results/d/models/<corpus>_h128_s<seed>.pt + MANIFEST.json, d3_training.csv, d3_curves.csv
"""
import hashlib
import json
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch

import d_audit as A
import nn_data as D
import train_nn as T

HIDDEN = json.loads((D.ROOT / "results" / "nn" / "selection.json").read_text())["pitch_aug"]["hidden"]
OUT = D.ROOT / "results" / "d"
MODELS = OUT / "models"
RUNS = MODELS / "runs"
WORKERS = 3


def corpora(split):
    """dict corpus -> dict name -> (pitches, placeholder intervals); train_nn.sequences only uses pitch."""
    c100, _ = A.load_flamenco()
    west = D.load_train()
    fl = {k: (c100[k].pitch.values.astype(int), None) for k in split["flamenco"]["train"] + split["flamenco"]["val"]}
    return {"flamenco": (fl, split["flamenco"]["train"], split["flamenco"]["val"]),
            "western": (west, split["western"]["train"], split["western"]["val"])}


def run_one(job):
    """One training run (corpus, seed); skipped if it has already been done."""
    name, seed = job
    tag = f"{name}_h{HIDDEN}_s{seed}"
    path, info = MODELS / f"{tag}.pt", RUNS / f"{tag}.json"
    if path.exists() and info.exists():
        return tag, "already done"
    torch.set_num_threads(1)
    split = json.loads((OUT / "d2_split.json").read_text())
    corpus, tr, va = corpora(split)[name]
    train_seqs = T.sequences(corpus, tr, "pitch", augment=True)
    val_seqs = T.sequences(corpus, va, "pitch", augment=False)
    n_train = sum(len(s) for s in T.sequences(corpus, tr, "pitch", augment=False))
    model, epoch, val_bits, curve, n_params = T.train(train_seqs, val_seqs, "pitch", HIDDEN, seed)
    torch.save({"state_dict": model.state_dict(), "corpus": name, "hidden": HIDDEN, "seed": seed, "epoch": epoch}, path)
    row = dict(corpus=name, seed=seed, hidden=HIDDEN, best_epoch=epoch, val_bits=val_bits, n_params=n_params,
               n_train_notes=n_train, n_train_seqs_aug=len(train_seqs), n_val_notes=sum(len(s) for s in val_seqs))
    info.write_text(json.dumps(dict(row=row, curve=[dict(tag=tag, epoch=e, train_bits=a / np.log(2),
                                                         val_bits=b / np.log(2)) for e, a, b in curve])))
    return tag, f"epoch {epoch}, validation {val_bits:.4f} bits/note"


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for name in ["flamenco", "western"] for seed in T.SEEDS]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for tag, msg in pool.imap_unordered(run_one, jobs):
            print(f"{tag}: {msg}", flush=True)
    rows, curves, manifest = [], [], {}
    for name, seed in jobs:
        tag = f"{name}_h{HIDDEN}_s{seed}"
        info = json.loads((RUNS / f"{tag}.json").read_text())
        rows.append(info["row"])
        curves += info["curve"]
        manifest[f"{tag}.pt"] = hashlib.sha256((MODELS / f"{tag}.pt").read_bytes()).hexdigest()
    pd.DataFrame(rows).to_csv(OUT / "d3_training.csv", index=False, float_format="%.5f")
    pd.DataFrame(curves).to_csv(OUT / "d3_curves.csv", index=False, float_format="%.5f")
    (MODELS / "MANIFEST.json").write_text(json.dumps(
        {"rule": "D14: same GRU and training procedure as Block C (pitch, augmentation, h128); main model = seed 2026",
         "sha256": manifest}, indent=1))


if __name__ == "__main__":
    main()
