"""Strictly monophonic versions of the Dryad MIDI files, for IDyOMpy.

IDyOMpy silently drops any MIDI file in which a note ends after the next one starts (it treats
it as polyphony). In the Dryad files this happens in audio2 (2 overlaps of 1 tick) and audio9
(3 overlaps of 59 ticks): they are legato connections, not chords.

Fix: move the end (note_off) of each overlapping note to the start of the next note. No pitch
and no onset changes, and since IDyOMpy measures rhythm as inter-onset intervals, its
representation is unchanged. Everything is done in ticks with mido so nothing else in the file moves.

Usage:  python src/make_mono_midi.py
Output: data/derived/midi_mono/audioK.mid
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
    """Returns (fixed track, number of notes trimmed)."""
    events = to_absolute(track)
    # Pair every note_on with its note_off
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

    # Re-sort by time; at the same tick, note_off events go before note_on events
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
        print(f"audio{piece}: {total} notes trimmed")


if __name__ == "__main__":
    main()
