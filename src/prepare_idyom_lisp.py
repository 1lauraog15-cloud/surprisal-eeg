"""B5, preparatory step: the EXACT training corpus used by IDyOMpy, ready for IDyOM (Lisp).

IDyOMpy (data.getViewpointRepresentation) reads IDyOMpy/dataset/largeWestern with a recursive
glob and drops a melody if its pitch sequence has already appeared (6 cases). This script repeats
that walk with IDyOMpy's own MIDI reader and copies the melodies it keeps into a flat folder
(IDyOM imports folders without subfolders).

Run in the idyompy environment, from the project folder:
    conda run -n idyompy python src/prepare_idyom_lisp.py
Output: data/derived/idyom_lisp/corpus_largeWestern/*.mid  and  duplicates.txt
"""
import shutil
import sys
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "IDyOMpy"))
from idyom import myMidi  # noqa: E402

SRC = ROOT / "IDyOMpy" / "dataset" / "largeWestern"
OUT = ROOT / "data" / "derived" / "idyom_lisp" / "corpus_largeWestern"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen, kept, dups = [], [], []
    for f in glob(str(SRC) + "/**", recursive=True):       # same walk as IDyOMpy
        if not f.endswith((".mid", ".midi")):
            continue
        pitch = list(myMidi.Score(f).pitch)
        if pitch in seen:
            dups.append(f)
            continue
        seen.append(pitch)
        kept.append(f)
    for f in kept:
        rel = Path(f).relative_to(SRC)
        shutil.copy(f, OUT / "_".join(rel.parts))           # e.g. nova_nova001.mid
    (OUT.parent / "duplicates.txt").write_text("\n".join(str(Path(d).relative_to(SRC)) for d in dups) + "\n")
    print(f"{len(kept)} melodies copied; {len(dups)} duplicates dropped: "
          + ", ".join(Path(d).name for d in dups))


if __name__ == "__main__":
    main()
