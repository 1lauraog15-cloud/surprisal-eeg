"""Alinea las notas de cada MIDI (Dryad) con las notas del estímulo del experimento.

En dataStim.mat, stim.data{3, trial} vale la altura MIDI de la nota en la muestra
(64 Hz) en la que empieza, y 0 en el resto: es la lista de notas tal y como
sonaron. Para cada pieza:
1. Empareja las dos secuencias de alturas (alineamiento de secuencias, difflib).
2. Con las notas emparejadas ajusta  t_estímulo = a * t_midi + b  (a = cambio de
   tempo, b = desfase), quitando valores atípicos.
3. Guarda una tabla por nota para colocar después el surprisal en el tiempo del EEG.

Uso:    python src/align_midi.py
Salida: results/midi_alignment.csv            (resumen por pieza)
        data/derived/notes/audioK.csv         (una fila por nota de la MIDI)
"""
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
STIM = ROOT / "data" / "raw" / "cnd" / "diliBach_4dryad_CND" / "dataStim.mat"
MIDI = ROOT / "data" / "raw" / "midi"
OUT_NOTES = ROOT / "data" / "derived" / "notes"
OUT_SUMMARY = ROOT / "results" / "midi_alignment.csv"
FS = 64


def midi_notes(path):
    """Notas ordenadas por inicio (y por altura, de grave a agudo, si coinciden)."""
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = [(n.start, n.end, n.pitch) for inst in pm.instruments if not inst.is_drum
             for n in inst.notes]
    df = pd.DataFrame(notes, columns=["onset_midi_s", "offset_midi_s", "pitch"])
    return df.sort_values(["onset_midi_s", "pitch"]).reset_index(drop=True)


def stim_notes(stim, piece):
    """Notas del experimento para la pieza 1-10 (las 3 repeticiones son idénticas)."""
    trial = list(stim.stimIdxs).index(piece)
    pitch = np.asarray(stim.data[2, trial])
    idx = np.flatnonzero(pitch)
    return pd.DataFrame({"sample": idx, "onset_stim_s": idx / FS, "pitch": pitch[idx]})


def match(midi, stim):
    """Pares (fila_midi, fila_stim) con la misma altura, en orden."""
    sm = SequenceMatcher(a=list(midi.pitch), b=list(stim.pitch), autojunk=False)
    return [(i + k, j + k) for i, j, n in sm.get_matching_blocks() for k in range(n)]


def robust_linear_fit(x, y, n_iter=5, k=4.0):
    """y = a*x + b, descartando en cada vuelta los puntos a más de k desviaciones (MAD)."""
    keep = np.ones(len(x), bool)
    for _ in range(n_iter):
        a, b = np.polyfit(x[keep], y[keep], 1)
        res = y - (a * x + b)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826
        new_keep = np.abs(res) <= max(k * mad, 1 / FS)   # nunca más estricto que 1 muestra
        if (new_keep == keep).all():
            break
        keep = new_keep
    return a, b, res, keep


def align_piece(stim, piece):
    midi = midi_notes(MIDI / f"audio{piece}.mid")
    st = stim_notes(stim, piece)
    pairs = np.array(match(midi, st))
    x = midi.onset_midi_s.values[pairs[:, 0]]
    y = st.onset_stim_s.values[pairs[:, 1]]
    a, b, res, keep = robust_linear_fit(x, y)

    midi["onset_stim_s"] = a * midi.onset_midi_s + b           # tiempo predicho en el estímulo
    midi["sample"] = np.round(midi.onset_stim_s * FS).astype(int)
    midi["matched"] = False
    midi.loc[pairs[keep, 0], "matched"] = True

    summary = dict(
        piece=piece, n_midi=len(midi), n_stim=len(st),
        n_matched=int(keep.sum()),
        pct_midi_matched=100 * keep.sum() / len(midi),
        tempo_ratio_a=a, offset_b_s=b,
        median_abs_err_ms=1000 * np.median(np.abs(res[keep])),
        max_abs_err_ms=1000 * np.abs(res[keep]).max(),
    )
    return midi, summary


def main():
    stim = sio.loadmat(STIM, squeeze_me=True, struct_as_record=False)["stim"]
    OUT_NOTES.mkdir(parents=True, exist_ok=True)
    rows = []
    for piece in range(1, 11):
        notes, summary = align_piece(stim, piece)
        notes.to_csv(OUT_NOTES / f"audio{piece}.csv", index=False)
        rows.append(summary)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SUMMARY, index=False, float_format="%.4f")
    with pd.option_context("display.width", 140, "display.precision", 3):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
