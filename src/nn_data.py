"""Block C: melodies as sequences of (pitch, inter-onset interval), without PyTorch.

Same representation as IDyOMpy (B1) and IDyOM (B5):
  pitch     MIDI number (= pitch / cpitch)
  interval  time since the previous note's onset in 1/24 of a quarter note (= length / bioi),
            rounded as IDyOMpy does: round(24 * (onset_i - onset_{i-1}) / ticks_per_beat).
            The first note has no interval (marked -1, never predicted or evaluated).

Training: the 947 largeWestern melodies used by IDyOMpy and IDyOM
(data/derived/idyom_lisp/corpus_largeWestern, without the 6 duplicates; see D10).
Test: the 10 Dryad MIDI files without overlaps (data/derived/midi_mono). Never used for training.
"""
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "derived" / "idyom_lisp" / "corpus_largeWestern"
TEST_DIR = ROOT / "data" / "derived" / "midi_mono"
NO_IOI = -1


def read_melody(path):
    """(pitches, intervals) of a monophonic MIDI file, in onset order."""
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
    """IDyOMpy's pitch augmentation (data.augmentByTransposition): -6..+5 semitones, original included."""
    return [pitches + k for k in range(-6, 6)]


def tempo_variants(iois):
    """IDyOMpy's rhythm augmentation (data.augmentRythm), applied to our intervals.
    Its 'length' viewpoint is exactly the inter-onset intervals (score.duration[:-1]); the branch
    depends on their mean and values are rounded with np.round (half to even). Returns only the
    new variants (checked: the same 1,181 variants as IDyOMpy; see D11)."""
    r = iois[1:]
    m = np.mean(r)
    if m > 24:
        factors = [1 / 2, 1 / 4]
    elif m < 10:
        factors = [2, 4]
    else:                                  # IDyOMpy's "< 7" branch is never reached
        factors = [1 / 2]
    return [np.concatenate([[NO_IOI], np.round(r * f).astype(int)]) for f in factors]


def load_corpus(folder):
    """dict name -> (pitches, intervals), in alphabetical file order."""
    return {f.stem: read_melody(f) for f in sorted(Path(folder).glob("*.mid"))}


def load_train():
    return load_corpus(TRAIN_DIR)


def load_test():
    """The 10 Bach pieces, in the order audio1..audio10."""
    return {f"audio{k}": read_melody(TEST_DIR / f"audio{k}.mid") for k in range(1, 11)}
