"""Rasgos del estímulo a 64 Hz, uno por pieza (las 3 repeticiones son idénticas).

Acústicos (de dataStim.mat):
  onsets     1 en la muestra en que empieza cada nota
  env        envolvente del audio ("speech envelope" en el README; es la del audio musical)
  env_deriv  derivada de la envolvente rectificada en media onda (solo subidas), como en
             Di Liberto et al. (2020)
Cada rasgo se divide por su desviación típica global (todas las piezas juntas), para
que la regularización ridge trate a todos por igual.
"""
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
STIM = ROOT / "data" / "raw" / "cnd" / "diliBach_4dryad_CND" / "dataStim.mat"
EEG64 = ROOT / "data" / "derived" / "eeg64"
N_PIECES = 10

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


def stack(feats, names):
    """Lista de 10 matrices [T x F] con los rasgos pedidos."""
    return [np.column_stack([feats[n][p] for n in names]) for p in range(N_PIECES)]


def load_eeg(subject):
    """Lista de 30 matrices [T x 64] (float64) y nombres de canal."""
    d = np.load(EEG64 / f"sub{subject:02d}.npz")
    return [d[f"trial{t:02d}"].astype(np.float64) for t in range(30)], list(d["ch_names"])
