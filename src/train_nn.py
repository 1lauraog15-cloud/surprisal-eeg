"""Block C: training the pitch and rhythm GRUs, using only music from the corpus (D11).

It never uses the Bach pieces or the EEG. Steps:
1. An 85/15 split by melody, stratified by sub-corpus (seed 2026), the same for everything.
2. Augmentation ("aug" condition) applied only to the training melodies, after the split.
3. Adam, batches of 32, early stopping on the validation loss (patience 10, max 200 epochs).
4. Size selection (64 or 128) by mean validation loss over the 3 seeds (the smaller one if they
   differ by less than 1 %); the model used for the EEG is seed 2026 of that size.

Usage:  python src/train_nn.py            (the 24 training runs + selection)
Output: data/derived/nn/<stream>_<cond>_h<size>_s<seed>.pt   (checkpoints)
        results/nn/split.json, training_summary.csv, curves.csv, selection.json
"""
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

import nn_data as D
from nn_model import IGNORE, VOCAB, SeqGRU, make_batch

SPLIT_SEED, VAL_FRAC = 2026, 0.15
SEEDS, HIDDEN = [2026, 2027, 2028], [64, 128]
BATCH, LR, PATIENCE, MAX_EPOCHS = 32, 1e-3, 10, 200
CKPT = D.ROOT / "data" / "derived" / "nn"
OUT = D.ROOT / "results" / "nn"


def split(names):
    """Validation = 15 % of each sub-corpus (chorales 'chor-*', songs '<subcorpus>_*')."""
    rng = np.random.default_rng(SPLIT_SEED)
    groups = {}
    for n in names:
        groups.setdefault(n.split("_")[0] if "_" in n else "chor", []).append(n)
    val = []
    for g in sorted(groups):
        members = sorted(groups[g])
        val += list(rng.choice(members, size=round(VAL_FRAC * len(members)), replace=False))
    return sorted(set(names) - set(val)), sorted(val)


def sequences(corpus, names, stream, augment):
    """Sequences seen by the network. Rhythm: without the first note (it has no interval)."""
    out = []
    for n in names:
        p, i = corpus[n]
        if stream == "pitch":
            out += D.transpositions(p) if augment else [p]
        else:
            out += [s[1:] for s in ([i] + (D.tempo_variants(i) if augment else []))]
    for s in out:
        assert s.min() >= 0 and s.max() < VOCAB[stream], "event outside the vocabulary"
    return out


def mean_nll(model, seqs):
    """Mean loss per event (nats) over all sequences."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(seqs), BATCH):
            x, y = make_batch(seqs[k:k + BATCH], model.start)
            total += nn.functional.cross_entropy(model(x).transpose(1, 2), y, ignore_index=IGNORE,
                                                 reduction="sum").item()
            n += int((y != IGNORE).sum())
    return total / n


def train(train_seqs, val_seqs, stream, hidden, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqGRU(VOCAB[stream], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, best_epoch, curve = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(len(train_seqs))
        for k in range(0, len(order), BATCH):
            x, y = make_batch([train_seqs[j] for j in order[k:k + BATCH]], model.start)
            loss = nn.functional.cross_entropy(model(x).transpose(1, 2), y, ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tr, va = mean_nll(model, train_seqs), mean_nll(model, val_seqs)
        curve.append((epoch, tr, va))
        if va < best:
            best, best_epoch = va, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, best_epoch, best / np.log(2), curve, n_params


def main():
    CKPT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = D.load_train()
    tr_names, va_names = split(list(corpus))
    (OUT / "split.json").write_text(json.dumps({"seed": SPLIT_SEED, "train": tr_names, "val": va_names}, indent=0))
    print(f"split: {len(tr_names)} training melodies, {len(va_names)} validation melodies")

    rows, curves = [], []
    for stream in ["pitch", "rhythm"]:
        val_seqs = sequences(corpus, va_names, stream, augment=False)
        for cond in ["noaug", "aug"]:
            train_seqs = sequences(corpus, tr_names, stream, augment=(cond == "aug"))
            for hidden in HIDDEN:
                for seed in SEEDS:
                    model, epoch, val_bits, curve, n_params = train(train_seqs, val_seqs, stream, hidden, seed)
                    tag = f"{stream}_{cond}_h{hidden}_s{seed}"
                    torch.save({"state_dict": model.state_dict(), "stream": stream, "cond": cond,
                                "hidden": hidden, "seed": seed, "epoch": epoch}, CKPT / f"{tag}.pt")
                    rows.append(dict(stream=stream, cond=cond, hidden=hidden, seed=seed, best_epoch=epoch,
                                     val_bits=val_bits, n_params=n_params, n_train_seqs=len(train_seqs)))
                    curves += [dict(tag=tag, epoch=e, train_bits=a / np.log(2), val_bits=b / np.log(2))
                               for e, a, b in curve]
                    print(f"{tag}: epoch {epoch}, validation {val_bits:.4f} bits/event, "
                          f"{n_params} parameters", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "training_summary.csv", index=False, float_format="%.5f")
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False, float_format="%.5f")
    (OUT / "selection.json").write_text(json.dumps(select(df), indent=1))


def select(df):
    """Rule fixed in D11: size by mean validation loss; tie (< 1 %) -> 64; seed 2026."""
    sel = {}
    for (stream, cond), g in df.groupby(["stream", "cond"]):
        m = g.groupby("hidden").val_bits.mean()
        hidden = 128 if (m[64] - m[128]) / m[64] >= 0.01 else 64
        sel[f"{stream}_{cond}"] = dict(hidden=int(hidden), seed=2026, val_bits_mean=m.round(5).to_dict())
        print(f"{stream} {cond}: mean validation h64 {m[64]:.4f}, h128 {m[128]:.4f} -> h{hidden}")
    return sel


if __name__ == "__main__":
    main()
