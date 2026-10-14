"""Bloque C: melodías como secuencias de (altura, intervalo entre inicios), sin PyTorch.

Misma representación que IDyOMpy (B1) e IDyOM (B5):
  altura     número MIDI (= pitch / cpitch)
  intervalo  tiempo desde el inicio de la nota anterior en 1/24 de negra (= length / bioi),
             redondeado como IDyOMpy: round(24 * (inicio_i − inicio_{i−1}) / ticks_por_negra).
             La primera nota no tiene intervalo (se marca con -1 y no se predice ni se evalúa).

Entrenamiento: las 947 melodías de largeWestern que usaron IDyOMpy e IDyOM
(data/derived/idyom_lisp/corpus_largeWestern, sin los 6 duplicados; ver D10).
Test: las 10 MIDI de Dryad sin solapes (data/derived/midi_mono). Nunca se usan para entrenar.
"""
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "derived" / "idyom_lisp" / "corpus_largeWestern"
TEST_DIR = ROOT / "data" / "derived" / "midi_mono"
NO_IOI = -1


def read_melody(path):
    """(alturas, intervalos) de una MIDI monofónica, en orden de inicio."""
    mid = mido.MidiFile(path)
    notes = []
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                notes.append((t, msg.note))
    notes.sort()
    starts = [s for s, _ in notes]
    iois = [NO_IOI] + [round(24 * (b - a) / mid.ticks_per_beat) for a, b in zip(starts, starts[1:])]
    return np.array([p for _, p in notes]), np.array(iois)


def transpositions(pitches):
    """Aumento de altura de IDyOMpy (data.augmentByTransposition): -6..+5 semitonos (incluye el original)."""
    return [pitches + k for k in range(-6, 6)]


def tempo_variants(iois):
    """Aumento rítmico de IDyOMpy (data.augmentRythm), aplicado a nuestros intervalos.
    Su viewpoint 'length' son exactamente los intervalos entre inicios (score.duration[:-1]);
    la rama se decide con su media y se redondea con np.round (al par). Devuelve solo las
    variantes nuevas (comprobado: mismas 1.181 variantes que IDyOMpy, ver D11)."""
    r = iois[1:]
    m = np.mean(r)
    if m > 24:
        factors = [1 / 2, 1 / 4]
    elif m < 10:
        factors = [2, 4]
    else:                                  # la rama "< 7" de IDyOMpy nunca se alcanza
        factors = [1 / 2]
    return [np.concatenate([[NO_IOI], np.round(r * f).astype(int)]) for f in factors]


def load_corpus(folder):
    """dict nombre -> (alturas, intervalos), en orden alfabético de archivo."""
    return {f.stem: read_melody(f) for f in sorted(Path(folder).glob("*.mid"))}


def load_train():
    return load_corpus(TRAIN_DIR)


def load_test():
    """Las 10 piezas de Bach, en el orden audio1..audio10."""
    return {f"audio{k}": read_melody(TEST_DIR / f"audio{k}.mid") for k in range(1, 11)}
