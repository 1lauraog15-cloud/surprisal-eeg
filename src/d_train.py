"""Bloque D, D3: GRU de altura entrenada con el corpus occidental o con el flamenco (D14).

Mismo procedimiento que C, sin cambiar nada: se reutilizan `train_nn.train` y `train_nn.sequences`
(aumento por transposición −6..+5 solo en train), con el tamaño elegido en C para altura con
aumento (128). Semillas 2026 (principal), 2027 y 2028 (estabilidad). Ni Bach ni los tests
intervienen: la parada temprana usa solo la validación de cada corpus. Los modelos se congelan
con SHA-256.

Los 6 entrenamientos van en paralelo (3 procesos de 1 hilo) y cada uno se guarda al acabar
(checkpoint + resumen en models/runs/); si se interrumpe, al relanzar solo se hacen los que faltan.

Uso:    python src/d_train.py   (después de d_split.py)
Salida: results/d/models/<corpus>_h128_s<semilla>.pt + MANIFEST.json, d3_training.csv, d3_curves.csv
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
    """dict corpus -> dict nombre -> (alturas, intervalos ficticios); train_nn.sequences solo usa la altura."""
    c100, _ = A.load_flamenco()
    west = D.load_train()
    fl = {k: (c100[k].pitch.values.astype(int), None) for k in split["flamenco"]["train"] + split["flamenco"]["val"]}
    return {"flamenco": (fl, split["flamenco"]["train"], split["flamenco"]["val"]),
            "western": (west, split["western"]["train"], split["western"]["val"])}


def run_one(job):
    """Un entrenamiento (corpus, semilla); se salta si ya está hecho."""
    name, seed = job
    tag = f"{name}_h{HIDDEN}_s{seed}"
    path, info = MODELS / f"{tag}.pt", RUNS / f"{tag}.json"
    if path.exists() and info.exists():
        return tag, "ya estaba"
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
    return tag, f"época {epoch}, validación {val_bits:.4f} bits/nota"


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
        {"regla": "D14: misma GRU y procedimiento que C (altura, aumento, h128); principal = semilla 2026",
         "sha256": manifest}, indent=1))


if __name__ == "__main__":
    main()
