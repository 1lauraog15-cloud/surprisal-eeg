"""Preprocesado del EEG, siguiendo a Di Liberto et al. (2020, eLife), Métodos.

Para cada sujeto y cada trial:
1. Filtro Butterworth de orden 2, paso alto a 1 Hz y paso bajo a 8 Hz, sin
   desfase (filtfilt, como en MATLAB). Se aplica con el relleno incluido.
2. Reducción de 512 a 64 Hz.
3. Canales malos: varianza > 3 veces la media de sus vecinos -> interpolación
   esférica (spherical spline, MNE).
4. Re-referencia a la media de las dos mastoides.
5. Quitar el relleno y recortar a la longitud exacta del estímulo.

Uso:  python src/preprocess.py          (los 20 sujetos)
      python src/preprocess.py 1 2      (solo esos sujetos)
Salida: data/derived/eeg64/subXX.npz  (un array float32 [muestras x 64] por trial)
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
BAD_FACTOR = 3.0           # varianza > 3x la de los vecinos
N_NEIGHBOURS = 6           # vecinos más cercanos (no lo dice el artículo; decisión nuestra)
UV_PER_UNIT = 1 / 32       # BioSemi: 31.25 nV por unidad (dato del fabricante; sin verificar en este dataset)

mne.set_log_level("WARNING")


def load_mat(path):
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)


def channel_names(chanlocs):
    # 'T7 (T3)' -> 'T7', 'Iz (inion)' -> 'Iz', 'Afz' -> 'AFz'  (= montaje biosemi64)
    return [c.labels.split(" (")[0].replace("Afz", "AFz") for c in chanlocs]


def make_info(names):
    info = mne.create_info(names, FS_OUT, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi64"))
    return info


def neighbours(info, k=N_NEIGHBOURS):
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(info["ch_names"]))])
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return np.argsort(dist, axis=1)[:, 1:k + 1]   # el 0 es el propio canal


def bandpass(x):
    b_hp, a_hp = butter(2, BAND[0], btype="highpass", fs=FS_IN)
    b_lp, a_lp = butter(2, BAND[1], btype="lowpass", fs=FS_IN)
    return filtfilt(b_lp, a_lp, filtfilt(b_hp, a_hp, x, axis=0), axis=0)


def find_bad(x, nbrs):
    var = x.var(axis=0)
    return np.flatnonzero(var > BAD_FACTOR * var[nbrs].mean(axis=1))


def preprocess_trial(eeg, mastoids, n_stim, pad_in, info, nbrs):
    """eeg: [muestras x 64] a 512 Hz (enteros BioSemi); mastoids: [muestras x 2]."""
    x = np.hstack([eeg, mastoids]).astype(np.float64) * UV_PER_UNIT
    x = x - x.mean(axis=0)                      # quita el enorme desplazamiento DC antes de filtrar
    x = bandpass(x)
    x = resample_poly(x, 1, FS_IN // FS_OUT, axis=0)
    scalp, mast = x[:, :64], x[:, 64:]

    bad = find_bad(scalp, nbrs)
    if len(bad):
        raw = mne.io.RawArray(scalp.T, info.copy())
        raw.info["bads"] = [info["ch_names"][i] for i in bad]
        raw.interpolate_bads(reset_bads=True, method={"eeg": "spline"})
        scalp = raw.get_data().T

    scalp = scalp - mast.mean(axis=1, keepdims=True)   # referencia: media de mastoides

    pad = pad_in // (FS_IN // FS_OUT)                  # 512 muestras a 512 Hz -> 64 a 64 Hz
    return scalp[pad:pad + n_stim].astype(np.float32), bad


def main(subjects):
    OUT.mkdir(parents=True, exist_ok=True)
    stim = load_mat(CND / "dataStim.mat")["stim"]
    n_stim = [len(v) for v in stim.data[0]]            # longitud de cada trial a 64 Hz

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
            n_lost.append(n_stim[tr] - len(y))         # >0 si el EEG es más corto que el estímulo
            trials[f"trial{tr:02d}"] = y
            bads.append(",".join(names[i] for i in bad))

        np.savez(OUT / f"sub{s:02d}.npz", **trials, ch_names=np.array(names),
                 bad_channels=np.array(bads), fs=FS_OUT)
        n_bad = [len(b.split(",")) if b else 0 for b in bads]
        print(f"sub{s:02d}: 30 trials | canales interpolados por trial: "
              f"media {np.mean(n_bad):.1f}, máx {max(n_bad)} | "
              f"muestras que faltan: {max(n_lost)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(1, 21))
