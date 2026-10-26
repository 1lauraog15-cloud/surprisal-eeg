"""EEG preprocessing, following Di Liberto et al. (2020, eLife), Methods.

For each subject and trial:
1. Order-2 Butterworth filters, high-pass at 1 Hz and low-pass at 8 Hz, zero-phase
   (filtfilt, as in MATLAB). Applied with the padding included.
2. Downsampling from 512 to 64 Hz.
3. Bad channels: variance above 3 times the mean of their neighbours -> spherical spline
   interpolation (MNE).
4. Re-referencing to the mean of the two mastoids.
5. Removing the padding and cutting to the exact length of the stimulus.

Usage:  python src/preprocess.py          (all 20 subjects)
        python src/preprocess.py 1 2      (only those subjects)
Output: data/derived/eeg64/subXX.npz  (one float32 array [samples x 64] per trial)
"""
import sys
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, resample_poly

ROOT = Path(__file__).resolve().parents[1]
CND = ROOT / "data" / "raw" / "cnd" / "diliBach_4dryad_CND"
OUT = ROOT / "data" / "derived" / "eeg64"

FS_IN, FS_OUT = 512, 64
BAND = (1.0, 8.0)          # Hz
BAD_FACTOR = 3.0           # variance > 3x that of the neighbours
N_NEIGHBOURS = 6           # nearest neighbours (not stated in the paper; our choice)
UV_PER_UNIT = 1 / 32       # BioSemi: 31.25 nV per unit (manufacturer's figure; not verified for this dataset)

mne.set_log_level("WARNING")


def load_mat(path):
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)


def channel_names(chanlocs):
    # 'T7 (T3)' -> 'T7', 'Iz (inion)' -> 'Iz', 'Afz' -> 'AFz'  (= biosemi64 montage)
    return [c.labels.split(" (")[0].replace("Afz", "AFz") for c in chanlocs]


def make_info(names):
    info = mne.create_info(names, FS_OUT, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi64"))
    return info


def neighbours(info, k=N_NEIGHBOURS):
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(info["ch_names"]))])
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return np.argsort(dist, axis=1)[:, 1:k + 1]   # column 0 is the channel itself


def bandpass(x):
    b_hp, a_hp = butter(2, BAND[0], btype="highpass", fs=FS_IN)
    b_lp, a_lp = butter(2, BAND[1], btype="lowpass", fs=FS_IN)
    return filtfilt(b_lp, a_lp, filtfilt(b_hp, a_hp, x, axis=0), axis=0)


def find_bad(x, nbrs):
    var = x.var(axis=0)
    return np.flatnonzero(var > BAD_FACTOR * var[nbrs].mean(axis=1))


def preprocess_trial(eeg, mastoids, n_stim, pad_in, info, nbrs):
    """eeg: [samples x 64] at 512 Hz (BioSemi integers); mastoids: [samples x 2]."""
    x = np.hstack([eeg, mastoids]).astype(np.float64) * UV_PER_UNIT
    x = x - x.mean(axis=0)                      # remove the large DC offset before filtering
    x = bandpass(x)
    x = resample_poly(x, 1, FS_IN // FS_OUT, axis=0)
    scalp, mast = x[:, :64], x[:, 64:]

    bad = find_bad(scalp, nbrs)
    if len(bad):
        raw = mne.io.RawArray(scalp.T, info.copy())
        raw.info["bads"] = [info["ch_names"][i] for i in bad]
        raw.interpolate_bads(reset_bads=True, method={"eeg": "spline"})
        scalp = raw.get_data().T

    scalp = scalp - mast.mean(axis=1, keepdims=True)   # reference: mean of the mastoids

    pad = pad_in // (FS_IN // FS_OUT)                  # 512 samples at 512 Hz -> 64 at 64 Hz
    return scalp[pad:pad + n_stim].astype(np.float32), bad


def main(subjects):
    OUT.mkdir(parents=True, exist_ok=True)
    stim = load_mat(CND / "dataStim.mat")["stim"]
    n_stim = [len(v) for v in stim.data[0]]            # length of each trial at 64 Hz

    for s in subjects:
        eeg = load_mat(CND / f"dataSub{s}.mat")["eeg"]
        assert eeg.fs == FS_IN, eeg.fs
        names = channel_names(eeg.chanlocs)
        info = make_info(names)
        nbrs = neighbours(info)

        trials, bads, n_lost = {}, [], []
        for tr in range(len(eeg.data)):
            y, bad = preprocess_trial(eeg.data[tr], eeg.extChan.data[tr], n_stim[tr],
                                      eeg.paddingStartSample, info, nbrs)
            n_lost.append(n_stim[tr] - len(y))         # > 0 if the EEG is shorter than the stimulus
            trials[f"trial{tr:02d}"] = y
            bads.append(",".join(names[i] for i in bad))

        np.savez(OUT / f"sub{s:02d}.npz", **trials, ch_names=np.array(names),
                 bad_channels=np.array(bads), fs=FS_OUT)
        n_bad = [len(b.split(",")) if b else 0 for b in bads]
        print(f"sub{s:02d}: 30 trials | channels interpolated per trial: "
              f"mean {np.mean(n_bad):.1f}, max {max(n_bad)} | "
              f"missing samples: {max(n_lost)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(1, 21))
