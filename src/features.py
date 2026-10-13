"""Rasgos del estímulo a 64 Hz, uno por pieza (las 3 repeticiones son idénticas).

Acústicos (de dataStim.mat):
  onsets     1 en la muestra en que empieza cada nota
  env        envolvente del audio ("speech envelope" en el README; es la del audio musical)
  env_deriv  derivada de la envolvente rectificada en media onda (solo subidas), como en
             Di Liberto et al. (2020)
Cada rasgo se divide por su desviación típica global (todas las piezas juntas), para
que la regularización ridge trate a todos por igual.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
STIM = ROOT / "data" / "raw" / "cnd" / "diliBach_4dryad_CND" / "dataStim.mat"
EEG64 = ROOT / "data" / "derived" / "eeg64"
NOTES = ROOT / "data" / "derived" / "notes"
IDYOMPY = ROOT / "data" / "derived" / "idyompy"
N_PIECES = 10

# Melódicos (IDyOMpy, B2): sorpresa (IC) y entropía de la altura (p) y del momento de inicio (o)
MELODIC = ["S_p", "H_p", "S_o", "H_o"]
IC_ZERO_P = 40.0   # bits; por encima, IDyOMpy dio probabilidad 0 a la nota (D5)

FEATURE_SETS = {
    "onsets": ["onsets"],
    "env": ["env", "env_deriv"],
    "env+onsets": ["env", "env_deriv", "onsets"],
}


def load_stim():
    return sio.loadmat(STIM, squeeze_me=True, struct_as_record=False)["stim"]


def trial_pieces(stim=None):
    """Pieza (0..9) de cada uno de los 30 trials, en el orden de los archivos."""
    stim = load_stim() if stim is None else stim
    return np.asarray(stim.stimIdxs) - 1


def acoustic_features(stim=None):
    """dict rasgo -> lista de 10 vectores (pieza 0..9), ya normalizados."""
    stim = load_stim() if stim is None else stim
    first = [list(stim.stimIdxs).index(p + 1) for p in range(N_PIECES)]  # 1.ª repetición
    feats = {
        "onsets": [np.asarray(stim.data[1, t], float) for t in first],
        "env": [np.asarray(stim.data[0, t], float) for t in first],
    }
    feats["env_deriv"] = [np.maximum(np.diff(e, prepend=e[0]), 0) for e in feats["env"]]
    return {k: [v / np.concatenate(vs).std() for v in vs] for k, vs in feats.items()}


def note_tables(corpus="largeWestern", max_order=20, stim=None, files=None):
    """Lista de 10 DataFrames (pieza 0..9), una fila por nota: tiempo, muestra a 64 Hz y
    S_p, H_p, S_o, H_o de IDyOMpy. El IC de las notas con p = 0 se recorta al máximo del
    resto de notas de esa ejecución (D5); la columna clipped las marca.
    sample_stim: la muestra del onset del experimento más cercano si está a <= 1 muestra
    (así los impulsos melódicos coinciden con el regresor de onsets); si no, la del ajuste.
    files (opcional): {"pitch": ruta, "length": ruta} para leer el surprisal de otra fuente con el
    mismo formato (p. ej. IDyOM original, B5); si no, el de IDyOMpy (B1)."""
    stim = load_stim() if stim is None else stim
    tables = [pd.read_csv(NOTES / f"audio{p + 1}.csv") for p in range(N_PIECES)]
    for p, t in enumerate(tables):
        on = np.flatnonzero(np.asarray(stim.data[1, list(stim.stimIdxs).index(p + 1)]))
        nearest = on[np.abs(t["sample"].to_numpy()[:, None] - on[None]).argmin(1)]
        t["sample_stim"] = np.where(np.abs(nearest - t["sample"]) <= 1, nearest, t["sample"])
    for vp, (s_col, h_col) in {"pitch": ("S_p", "H_p"), "length": ("S_o", "H_o")}.items():
        path = files[vp] if files else IDYOMPY / f"{corpus}_{vp}_m{max_order}.pickle"
        with open(path, "rb") as f:
            res = pickle.load(f)
        ic = [np.asarray(res[f"audio{p + 1}"][0], float) for p in range(N_PIECES)]
        cap = np.concatenate(ic)[np.concatenate(ic) < IC_ZERO_P].max()
        for p, t in enumerate(tables):
            assert len(ic[p]) == len(t), f"audio{p + 1}: {len(ic[p])} valores para {len(t)} notas"
            t[s_col] = np.minimum(ic[p], cap)
            t[h_col] = np.asarray(res[f"audio{p + 1}"][1], float)
            t[f"clipped_{vp}"] = ic[p] >= IC_ZERO_P
    return tables


def n_samples(stim=None):
    """Longitud (muestras a 64 Hz) de cada pieza."""
    stim = load_stim() if stim is None else stim
    return [len(np.asarray(stim.data[1, list(stim.stimIdxs).index(p + 1)])) for p in range(N_PIECES)]


def impulses(tables, lengths, names=MELODIC, order=None):
    """dict rasgo -> lista de 10 vectores: un impulso en la muestra de cada nota con su valor.
    order (opcional): lista de permutaciones de notas por pieza, para barajar los valores."""
    feats = {n: [] for n in names}
    for p, (t, T) in enumerate(zip(tables, lengths)):
        idx = t["sample_stim"].to_numpy()
        ok = (idx >= 0) & (idx < T)
        for n in names:
            vals = t[n].to_numpy() if order is None else t[n].to_numpy()[order[p]]
            v = np.zeros(T)
            np.add.at(v, idx[ok], vals[ok])
            feats[n].append(v)
    return feats


def normalize(feats, ref=None):
    """Divide cada rasgo por su desviación típica global (la de ref, si se da)."""
    ref = feats if ref is None else ref
    return {k: [v / np.concatenate(ref[k]).std() for v in vs] for k, vs in feats.items()}


def melodic_features(stim=None, corpus="largeWestern", max_order=20):
    """dict S_p/H_p/S_o/H_o -> lista de 10 vectores de impulsos normalizados."""
    stim = load_stim() if stim is None else stim
    return normalize(impulses(note_tables(corpus, max_order, stim), n_samples(stim)))


def stack(feats, names):
    """Lista de 10 matrices [T x F] con los rasgos pedidos."""
    return [np.column_stack([feats[n][p] for n in names]) for p in range(N_PIECES)]


def load_eeg(subject):
    """Lista de 30 matrices [T x 64] (float64) y nombres de canal."""
    d = np.load(EEG64 / f"sub{subject:02d}.npz")
    return [d[f"trial{t:02d}"].astype(np.float64) for t in range(30)], list(d["ch_names"])
