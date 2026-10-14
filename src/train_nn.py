"""Bloque C: entrenamiento de las GRU de altura y ritmo, solo con música del corpus (D11).

Nunca usa las piezas de Bach ni el EEG. Pasos:
1. División 85/15 por melodía, estratificada por subcorpus (semilla 2026), la misma para todo.
2. Aumento (condición "aug") solo sobre las melodías de entrenamiento, después de dividir.
3. Adam, lotes de 32, parada temprana sobre la pérdida de validación (paciencia 10, máx. 200).
4. Selección del tamaño (64 o 128) por pérdida de validación media en las 3 semillas
   (si difieren < 1 %, el pequeño); el modelo para el EEG es la semilla 2026 de ese tamaño.

Uso:    python src/train_nn.py            (los 24 entrenamientos + selección)
Salida: data/derived/nn/<flujo>_<cond>_h<tam>_s<semilla>.pt   (checkpoints)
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
    """Validación = 15 % de cada subcorpus (corales 'chor-*', canciones '<subcorpus>_*')."""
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
    """Secuencias que ve la red. Ritmo: sin la 1.ª nota (no tiene intervalo)."""
    out = []
    for n in names:
        p, i = corpus[n]
        if stream == "pitch":
            out += D.transpositions(p) if augment else [p]
        else:
            out += [s[1:] for s in ([i] + (D.tempo_variants(i) if augment else []))]
    for s in out:
        assert s.min() >= 0 and s.max() < VOCAB[stream], "evento fuera del vocabulario"
    return out


def mean_nll(model, seqs):
    """Pérdida media por evento (nats) sobre todas las secuencias."""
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
    print(f"división: {len(tr_names)} melodías de entrenamiento, {len(va_names)} de validación")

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
                    print(f"{tag}: época {epoch}, validación {val_bits:.4f} bits/evento, "
                          f"{n_params} parámetros", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "training_summary.csv", index=False, float_format="%.5f")
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False, float_format="%.5f")
    (OUT / "selection.json").write_text(json.dumps(select(df), indent=1))


def select(df):
    """Regla fijada en D11: tamaño por pérdida de validación media; empate (< 1 %) -> 64; semilla 2026."""
    sel = {}
    for (stream, cond), g in df.groupby(["stream", "cond"]):
        m = g.groupby("hidden").val_bits.mean()
        hidden = 128 if (m[64] - m[128]) / m[64] >= 0.01 else 64
        sel[f"{stream}_{cond}"] = dict(hidden=int(hidden), seed=2026, val_bits_mean=m.round(5).to_dict())
        print(f"{stream} {cond}: validación media h64 {m[64]:.4f}, h128 {m[128]:.4f} -> h{hidden}")
    return sel


if __name__ == "__main__":
    main()
