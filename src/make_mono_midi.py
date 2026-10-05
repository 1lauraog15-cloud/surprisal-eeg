"""Versiones estrictamente monofónicas de las MIDI de Dryad, para IDyOMpy.

IDyOMpy descarta en silencio cualquier MIDI en la que una nota termine después
de que empiece la siguiente (lo trata como polifonía). En las MIDI de Dryad pasa
en audio2 (2 solapes de 1 tick) y audio9 (3 solapes de 59 ticks): son ligados,
no acordes.

Solución: adelantar el final (note_off) de la nota que se solapa hasta el
inicio de la siguiente. No cambia ninguna altura ni ningún inicio, y como
IDyOMpy mide el ritmo como intervalo entre inicios, su representación no cambia.
Se trabaja en ticks con mido para no tocar nada más del archivo.

Uso:    python src/make_mono_midi.py
Salida: data/derived/midi_mono/audioK.mid
"""
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "midi"
OUT = ROOT / "data" / "derived" / "midi_mono"


def to_absolute(track):
    t, events = 0, []
    for msg in track:
        t += msg.time
        events.append([t, msg])
    return events


def to_delta(events):
    track, prev = mido.MidiTrack(), 0
    for t, msg in events:
        track.append(msg.copy(time=t - prev))
        prev = t
    return track


def is_on(msg):
    return msg.type == "note_on" and msg.velocity > 0


def is_off(msg):
    return msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)


def trim_overlaps(track):
    """Devuelve (pista corregida, nº de notas recortadas)."""
    events = to_absolute(track)
    # Emparejar cada note_on con su note_off
    notes, open_ = [], {}
    for k, (t, msg) in enumerate(events):
        if is_on(msg):
            open_[(msg.channel, msg.note)] = (t, k)
        elif is_off(msg) and (msg.channel, msg.note) in open_:
            t_on, k_on = open_.pop((msg.channel, msg.note))
            notes.append({"on": t_on, "off": t, "k_off": k})
    notes.sort(key=lambda n: n["on"])

    n_trimmed = 0
    for cur, nxt in zip(notes, notes[1:]):
        if cur["off"] > nxt["on"]:
            events[cur["k_off"]][0] = nxt["on"]
            n_trimmed += 1

    # Reordenar por tiempo; a igual tick, los note_off antes que los note_on
    order = sorted(range(len(events)),
                   key=lambda k: (events[k][0], 0 if is_off(events[k][1]) else 1, k))
    return to_delta([events[k] for k in order]), n_trimmed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for piece in range(1, 11):
        mid = mido.MidiFile(SRC / f"audio{piece}.mid")
        total = 0
        for i, track in enumerate(mid.tracks):
            if any(is_on(m) for m in track):
                mid.tracks[i], n = trim_overlaps(track)
                total += n
        mid.save(OUT / f"audio{piece}.mid")
        print(f"audio{piece}: {total} notas recortadas")


if __name__ == "__main__":
    main()
