"""Stimulus features at 64 Hz, one per piece (the 3 repetitions are identical).

Acoustic (from dataStim.mat):
  onsets     1 at the sample where each note starts
  env        audio envelope ("speech envelope" in the README; here it is the music's envelope)
  env_deriv  half-wave rectified derivative of the envelope (rises only), as in
             Di Liberto et al. (2020)
Each feature is divided by its global standard deviation (all pieces together), so that the
ridge penalty treats all features alike.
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

# Melodic (IDyOMpy, B2): surprisal (IC) and entropy of pitch (p) and of onset timing (o)
MELODIC = ["S_p", "H_p", "S_o", "H_o"]
IC_ZERO_P = 40.0   # bits; above this, IDyOMpy gave the note probability 0 (D5)

FEATURE_SETS = {
    "onsets": ["onsets"],
    "env": ["env", "env_deriv"],
    "env+onsets": ["env", "env_deriv", "onsets"],
}


def load_stim():
    return sio.loadmat(STIM, squeeze_me=True, struct_as_record=False)["stim"]


def trial_pieces(stim=None):
    """Piece (0..9) of each of the 30 trials, in file order."""
    stim = load_stim() if stim is None else stim
    return np.asarray(stim.stimIdxs) - 1


def acoustic_features(stim=None):
    """dict feature -> list of 10 vectors (piece 0..9), already normalised."""
    stim = load_stim() if stim is None else stim
    first = [list(stim.stimIdxs).index(p + 1) for p in range(N_PIECES)]  # first repetition
    feats = {
        "onsets": [np.asarray(stim.data[1, t], float) for t in first],
        "env": [np.asarray(stim.data[0, t], float) for t in first],
    }
    feats["env_deriv"] = [np.maximum(np.diff(e, prepend=e[0]), 0) for e in feats["env"]]
    return {k: [v / np.concatenate(vs).std() for v in vs] for k, vs in feats.items()}


def note_tables(corpus="largeWestern", max_order=20, stim=None, files=None):
    """List of 10 DataFrames (piece 0..9), one row per note: time, sample at 64 Hz and IDyOMpy's
    S_p, H_p, S_o, H_o. The IC of notes with p = 0 is clipped to the maximum of the other notes of
    that run (D5); the clipped column marks them.
    sample_stim: the sample of the nearest experiment onset if it is within 1 sample (so that the
    melodic impulses coincide with the onset regressor); otherwise the sample from the fit.
    files (optional): {"pitch": path, "length": path} to read surprisal from another source with
    the same format (e.g. the original IDyOM, B5); by default IDyOMpy's (B1)."""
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
            assert len(ic[p]) == len(t), f"audio{p + 1}: {len(ic[p])} values for {len(t)} notes"
            t[s_col] = np.minimum(ic[p], cap)
            t[h_col] = np.asarray(res[f"audio{p + 1}"][1], float)
            t[f"clipped_{vp}"] = ic[p] >= IC_ZERO_P
    return tables


def n_samples(stim=None):
    """Length (samples at 64 Hz) of each piece."""
    stim = load_stim() if stim is None else stim
    return [len(np.asarray(stim.data[1, list(stim.stimIdxs).index(p + 1)])) for p in range(N_PIECES)]


def impulses(tables, lengths, names=MELODIC, order=None):
    """dict feature -> list of 10 vectors: an impulse at each note's sample, with the note's value.
    order (optional): list of note permutations per piece, used to shuffle the values."""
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
    """Divides each feature by its global standard deviation (that of ref, if given)."""
    ref = feats if ref is None else ref
    return {k: [v / np.concatenate(ref[k]).std() for v in vs] for k, vs in feats.items()}


def melodic_features(stim=None, corpus="largeWestern", max_order=20):
    """dict S_p/H_p/S_o/H_o -> list of 10 vectors of normalised impulses."""
    stim = load_stim() if stim is None else stim
    return normalize(impulses(note_tables(corpus, max_order, stim), n_samples(stim)))


def stack(feats, names):
    """List of 10 matrices [T x F] with the requested features."""
    return [np.column_stack([feats[n][p] for n in names]) for p in range(N_PIECES)]


def load_eeg(subject):
    """List of 30 matrices [T x 64] (float64) and the channel names."""
    d = np.load(EEG64 / f"sub{subject:02d}.npz")
    return [d[f"trial{t:02d}"].astype(np.float64) for t in range(30)], list(d["ch_names"])
