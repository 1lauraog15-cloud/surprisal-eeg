"""D19: what a semitone transcription leaves out of the cante (plan fixed in docs/decisions.md, D19).

Descriptive only; no model is trained. For the 20 cante2midi recordings, the manual note
transcription is compared with the MELODIA f0 curve of the predominant melody (MTG, public):
1. Per frame inside a note: c = 1200*log2(f0/440) + 6900 - 100*pitch (cents). Frames with
   f0 <= 0 are not used; |c| > 600 counts as an f0 extraction error and is excluded.
2. Notes with fewer than 10 valid frames are excluded. Tuning per recording: tau = median over
   notes of each note's median c. Per note: intonation offset = median(c - tau); within-note
   movement = P95 - P5 of (c - tau).
3. Shares per recording and pooled; check that the cante2midi and cante100 f0 curves coincide.
4. Validation list for Laura (rule fixed in D19) and, once labelled, the counts and the figure.

Usage:  python src/d19_pitch_curves.py analyse
        python src/d19_pitch_curves.py slide       (talk figure, English and Spanish)
        python src/d19_pitch_curves.py figure [note_id]   (after Laura's labels; default: rule in D19)
Output: results/d19/d19_notes.csv, d19_recordings.csv, d19_summary.csv, d19_validation.csv,
        results/figures/d19_example.png
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import d_audit as A
import nn_data as D

RAW = A.RAW
F0_C2M = RAW / "cante2midi" / "cante2midi_f0"
F0_C100 = RAW / "cante100" / "cante100_f0"
OUT, FIG = D.ROOT / "results" / "d19", D.ROOT / "results" / "figures"
AUDIO_DIR = "~/Desktop/cante100audio"                  # Laura's copies, only for listening
MAX_DEV, MIN_FRAMES, SEED = 600, 10, 2026
N_TOP, N_TYPICAL = 12, 3
# Failed the timeline check fixed in D19 (step 7): its cante2midi f0 and notes last 244 s, the cante100
# f0 and Laura's audio 107 s. Excluded from the main results (all 20 are reported too) and from validation.
EXCLUDE = {"09_AntonioMairena_MeVienePersiguiendo"}
LABELS = ["ornament or melisma", "glide", "vibrato", "transcription error", "f0 error"]


def read_f0(path):
    t = pd.read_csv(path, header=None, names=["time", "f0"])
    return t.time.to_numpy(), t.f0.to_numpy()


def note_frames(times, f0, onset, dur, pitch):
    """Cents from the note's semitone for the voiced frames inside the note, and the number of
    frames dropped as extraction errors."""
    m = (times >= onset) & (times < onset + dur) & (f0 > 0)
    c = 1200 * np.log2(f0[m] / 440) + 6900 - 100 * pitch
    ok = np.abs(c) <= MAX_DEV
    return c[ok], int((~ok).sum())


def analyse_recording(name, notes, times, f0):
    rows = []
    for i, n in notes.iterrows():
        c, bad = note_frames(times, f0, n.onset, n.dur, n.pitch)
        rows.append(dict(recording=name, note=i, onset=n.onset, dur=n.dur, pitch=int(n.pitch),
                         frames=len(c), error_frames=bad, c_median=np.median(c) if len(c) else np.nan,
                         c=c))
    r = pd.DataFrame(rows)
    r["included"] = r.frames >= MIN_FRAMES
    tau = r.loc[r.included, "c_median"].median()
    r["tau"] = tau
    r["offset"] = r.c_median - tau
    r["movement"] = [np.percentile(c - tau, 95) - np.percentile(c - tau, 5) if inc else np.nan
                     for c, inc in zip(r.c, r.included)]
    r["share_frames_off50"] = [np.mean(np.abs(c - tau) > 50) if inc else np.nan for c, inc in zip(r.c, r.included)]
    return r


def recording_summary(r):
    g = r[r.included]
    frames = np.concatenate([c - g.tau.iloc[0] for c in g.c])
    return dict(recording=r.recording.iloc[0], notes=len(r), notes_included=len(g),
                error_frame_share=r.error_frames.sum() / (r.error_frames.sum() + r.frames.sum()),
                tau=g.tau.iloc[0],
                offset_beyond_25=np.mean(np.abs(g.offset) > 25), offset_beyond_50=np.mean(np.abs(g.offset) > 50),
                movement_over_100=np.mean(g.movement > 100), movement_over_200=np.mean(g.movement > 200),
                movement_median=g.movement.median(), sung_time_off_50=np.mean(np.abs(frames) > 50))


def check_same_timeline(overlap):
    """cante2midi f0 against cante100 f0 of the same recording: share of frames with equal times
    and f0 within 1 cent (both voiced)."""
    rows = []
    for _, o in overlap.iterrows():
        t1, f1 = read_f0(F0_C2M / f"{o.cante2midi}.f0.csv")
        p100 = F0_C100 / f"{o.cante100}.f0.csv"
        if not p100.exists():
            rows.append(dict(recording=o.cante2midi, cante100=o.cante100, found=False))
            continue
        t2, f2 = read_f0(p100)
        n = min(len(t1), len(t2))
        both = (f1[:n] > 0) & (f2[:n] > 0)
        same = np.abs(1200 * np.log2(f1[:n][both] / f2[:n][both])) < 1
        rows.append(dict(recording=o.cante2midi, cante100=o.cante100, found=True, frames_c2m=len(t1),
                         frames_c100=len(t2), max_time_diff=float(np.abs(t1[:n] - t2[:n]).max()),
                         voiced_both=int(both.sum()), share_equal_f0=float(same.mean()) if both.any() else np.nan))
    return pd.DataFrame(rows)


def validation_list(notes, overlap):
    """D19 rule: largest movement per recording, the 12 largest; plus 3 typical notes (P40-P60).
    Random order (seed 2026)."""
    rng = np.random.default_rng(SEED)
    inc = notes[notes.included]
    top = inc.loc[inc.groupby("recording").movement.idxmax()].nlargest(N_TOP, "movement").assign(kind="largest")
    lo, hi = inc.movement.quantile([0.4, 0.6])
    pool = inc[inc.movement.between(lo, hi) & ~inc.index.isin(top.index)]
    typical = pool.loc[rng.choice(pool.index, N_TYPICAL, replace=False)].assign(kind="typical")
    v = pd.concat([top, typical]).sample(frac=1, random_state=SEED)
    audio = overlap.set_index("cante2midi").cante100
    v = v.assign(item=range(1, len(v) + 1), audio_file=v.recording.map(audio) + ".mp3",
                 start=v.onset.round(2), end=(v.onset + v.dur).round(2),
                 start_mmss=v.onset.map(lambda s: f"{int(s // 60)}:{s % 60:05.2f}"),
                 label="", comment="")
    return v[["item", "audio_file", "start_mmss", "start", "end", "pitch", "movement", "offset", "kind",
              "recording", "note", "label", "comment"]]


def explore_edges(allnotes):
    """Exploratory (not in the plan): how much of the within-note movement is the transition at the
    note edges? Movement on the central 60 % of each note's frames, by note duration."""
    rows = []
    a = allnotes[allnotes.included & ~allnotes.recording.isin(EXCLUDE)]
    for (c, tau, dur) in zip(a.c, a.tau, a.dur):
        k = len(c)
        full, mid = c - tau, c[int(.2 * k):int(.8 * k)] - tau
        rows.append(dict(dur=dur, movement=np.percentile(full, 95) - np.percentile(full, 5),
                         movement_central=(np.percentile(mid, 95) - np.percentile(mid, 5)) if len(mid) >= 5 else np.nan))
    x = pd.DataFrame(rows)
    out = []
    for label, g in [("all notes", x), ("notes >= 0.2 s", x[x.dur >= 0.2]), ("notes >= 0.5 s", x[x.dur >= 0.5])]:
        out.append(dict(notes=label, n=len(g), over_100_full=np.mean(g.movement > 100),
                        over_200_full=np.mean(g.movement > 200), median_full=g.movement.median(),
                        over_100_central=np.mean(g.movement_central > 100),
                        over_200_central=np.mean(g.movement_central > 200), median_central=g.movement_central.median()))
    return pd.DataFrame(out)


def analyse():
    OUT.mkdir(parents=True, exist_ok=True)
    _, c2m = A.load_flamenco()
    overlap = pd.read_csv(D.ROOT / "results" / "d" / "d1_overlap.csv")
    parts = []
    for name, notes in c2m.items():
        t, f0 = read_f0(F0_C2M / f"{name}.f0.csv")
        parts.append(analyse_recording(name, notes, t, f0))
    allnotes = pd.concat(parts, ignore_index=True)
    allnotes["note_id"] = allnotes.recording.str[:2] + "_" + allnotes.note.astype(str)
    allnotes.drop(columns="c").to_csv(OUT / "d19_notes.csv", index=False, float_format="%.2f")

    rec = pd.DataFrame([recording_summary(p) for p in parts])
    rec["excluded"] = rec.recording.isin(EXCLUDE)
    rec.to_csv(OUT / "d19_recordings.csv", index=False, float_format="%.4f")
    tables = []
    for label, keep in [("main (19 recordings)", ~allnotes.recording.isin(EXCLUDE)), ("all 20", allnotes.recording.notna())]:
        a = allnotes[keep]
        inc = a[a.included]
        frames = np.concatenate([c - t for c, t in zip(inc.c, inc.tau)])
        pooled = dict(error_frame_share=a.error_frames.sum() / (a.error_frames.sum() + a.frames.sum()),
                      offset_beyond_25=np.mean(np.abs(inc.offset) > 25), offset_beyond_50=np.mean(np.abs(inc.offset) > 50),
                      movement_over_100=np.mean(inc.movement > 100), movement_over_200=np.mean(inc.movement > 200),
                      movement_median=inc.movement.median(), sung_time_off_50=np.mean(np.abs(frames) > 50))
        r = rec[rec.recording.isin(a.recording.unique())]
        tables.append(pd.DataFrame([dict(set=label, notes=len(a), notes_included=len(inc), measure=k, pooled=v,
                                         median_over_recordings=r[k].median(), min_recording=r[k].min(),
                                         max_recording=r[k].max()) for k, v in pooled.items()]))
    summ = pd.concat(tables)
    summ.to_csv(OUT / "d19_summary.csv", index=False, float_format="%.4f")
    inc = allnotes[allnotes.included]

    chk = check_same_timeline(overlap)
    chk.to_csv(OUT / "d19_timeline_check.csv", index=False, float_format="%.4f")
    val = validation_list(allnotes[~allnotes.recording.isin(EXCLUDE)], overlap)
    ed = explore_edges(allnotes)
    ed.to_csv(OUT / "d19_explore_edges.csv", index=False, float_format="%.4f")
    val.to_csv(OUT / "d19_validation.csv", index=False, float_format="%.1f")

    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(f"Notes: {len(allnotes)}, included {len(inc)}")
        print("\nSummary (shares; movement in cents):\n" + summ.round(3).to_string(index=False))
        print("\nPer recording:\n" + rec.round(3).to_string(index=False))
        print("\nTimeline check (cante2midi f0 vs cante100 f0):\n" + chk.round(4).to_string(index=False))
        print("\nExploratory, note edges (main set):\n" + ed.round(3).to_string(index=False))
        print("\nValidation list:\n" + val.drop(columns=["label", "comment"]).round(1).to_string(index=False))


def figure(note_id=None):
    notes = pd.read_csv(OUT / "d19_notes.csv")
    val = pd.read_csv(OUT / "d19_validation.csv").fillna("")
    if note_id is None:                                        # D19 rule
        orn = val[val.label.str.startswith("ornament")]
        pick = (orn if len(orn) else val[val.kind == "largest"]).nlargest(1, "movement").iloc[0]
        note_id = f"{pick.recording[:2]}_{pick.note}"
    n = notes[notes.note_id == note_id].iloc[0]
    t, f0 = read_f0(F0_C2M / f"{n.recording}.f0.csv")
    w0, w1 = n.onset - 2.0, n.onset + n.dur + 2.0
    m = (t >= w0) & (t <= w1) & (f0 > 0)
    semis = 12 * np.log2(f0[m] / 440) + 69 - n.tau / 100      # in semitones, tuning removed
    nn = notes[(notes.recording == n.recording) & (notes.onset + notes.dur > w0) & (notes.onset < w1)]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    for _, r in nn.iterrows():
        ax.add_patch(plt.Rectangle((r.onset, r.pitch - 0.42), r.dur, 0.84, color="#b9c7dc", lw=0))
    ax.plot(t[m], semis, ".", ms=1.6, color="#b94e1c")
    ax.axvspan(n.onset, n.onset + n.dur, color="#e9e8e2", zorder=0)
    lo, hi = int(np.floor(min(semis.min(), nn.pitch.min()))) - 1, int(np.ceil(max(semis.max(), nn.pitch.max()))) + 1
    ax.set_yticks(range(lo, hi + 1), [E_name(p) for p in range(lo, hi + 1)])
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ax.set_xlabel("Time in the recording (s)")
    ax.set_ylabel("Pitch")
    ax.grid(axis="y", color="#e9e8e2", lw=0.8)
    fig.savefig(FIG / "d19_example.png", dpi=200)
    plt.close(fig)
    print(f"figure: {note_id} ({n.recording}, {n.onset:.2f}-{n.onset + n.dur:.2f} s, movement {n.movement:.0f} cents)")


def E_name(p):
    return f"{['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][p % 12]}{p // 12 - 1}"



def slide_figure(lang="en", recording="12_Joselero_MeJuzganConsejoDeGuerra", t0=266.5, t1=272.5, mark=293):
    """Figure for the talk: a stretch of one recording, the manual transcription (bars) and the
    MELODIA f0 (dots); the marked note is one where, by ear, the voice sings the written note while
    the tracker sits about four semitones lower (D19 validation)."""
    txt = {"en": dict(x="Time in the recording (s)", y="Pitch", bars="Manual transcription (notes)",
                      dots="Pitch tracker (MELODIA)", mark="by ear, the voice sings the written note;\nthe tracker follows something else"),
           "es": dict(x="Tiempo en la grabación (s)", y="Altura", bars="Transcripción manual (notas)",
                      dots="Rastreador de altura (MELODIA)", mark="de oído, la voz canta la nota escrita;\nel rastreador sigue otra cosa")}[lang]
    names = {"en": ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'],
             "es": ['Do', 'Do#', 'Re', 'Re#', 'Mi', 'Fa', 'Fa#', 'Sol', 'Sol#', 'La', 'La#', 'Si']}[lang]
    notes = pd.read_csv(OUT / "d19_notes.csv")
    nn = notes[(notes.recording == recording) & (notes.onset + notes.dur > t0) & (notes.onset < t1)]
    tau = nn.tau.iloc[0]
    t, f0 = read_f0(F0_C2M / f"{recording}.f0.csv")
    m = (t >= t0) & (t <= t1) & (f0 > 0)
    semis = 12 * np.log2(f0[m] / 440) + 69 - tau / 100
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    mk = nn[nn.note == mark].iloc[0]
    ax.axvspan(mk.onset, mk.onset + mk.dur, color="#ece9e2", zorder=0)
    for k, (_, r) in enumerate(nn.iterrows()):
        ax.add_patch(plt.Rectangle((r.onset, r.pitch - 0.4), r.dur, 0.8, color="#8fa8cc", lw=0,
                                   label=txt["bars"] if k == 0 else None))
    ax.plot(t[m], semis, ".", ms=2.2, color="#b94e1c", label=txt["dots"])
    lo = int(np.floor(min(semis.min(), nn.pitch.min()))) - 1
    hi = int(np.ceil(max(semis.max(), nn.pitch.max()))) + 1
    ax.set_yticks(range(lo, hi + 1, 2), [f"{names[p % 12]}{p // 12 - 1}" for p in range(lo, hi + 1, 2)])
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ax.set_xlim(t0, t1)
    ax.annotate(txt["mark"], xy=(mk.onset + mk.dur / 2, mk.pitch - 3.6), xytext=(mk.onset + mk.dur + 0.35, lo + 0.6),
                fontsize=12, color="#33394a", arrowprops=dict(arrowstyle="->", color="#5b6270", lw=1))
    ax.set_xlabel(txt["x"])
    ax.set_ylabel(txt["y"])
    ax.grid(axis="y", color="#e9e8e2", lw=0.8)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    out = FIG / f"d19_tracker_{lang}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(out)

if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse()
    elif sys.argv[1] == "slide":
        for lang in ("en", "es"):
            slide_figure(lang)
    else:
        figure(sys.argv[2] if len(sys.argv) > 2 else None)
