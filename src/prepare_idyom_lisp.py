"""B5, paso previo: el corpus de entrenamiento EXACTO que usó IDyOMpy, listo para IDyOM (Lisp).

IDyOMpy (data.getViewpointRepresentation) lee IDyOMpy/dataset/largeWestern con glob recursivo
y descarta una melodía si su secuencia de alturas ya apareció antes (6 casos). Aquí se repite
ese recorrido con el lector de MIDI de IDyOMpy y se copian las melodías que se quedan a una
carpeta plana (IDyOM importa carpetas sin subcarpetas).

Ejecutar en el entorno idyompy, desde la carpeta del proyecto:
    conda run -n idyompy python src/prepare_idyom_lisp.py
Salida: data/derived/idyom_lisp/corpus_largeWestern/*.mid  y  duplicates.txt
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
    for f in glob(str(SRC) + "/**", recursive=True):       # mismo recorrido que IDyOMpy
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
        shutil.copy(f, OUT / "_".join(rel.parts))           # p. ej. nova_nova001.mid
    (OUT.parent / "duplicates.txt").write_text("\n".join(str(Path(d).relative_to(SRC)) for d in dups) + "\n")
    print(f"{len(kept)} melodías copiadas; {len(dups)} duplicados descartados: "
          + ", ".join(Path(d).name for d in dups))


if __name__ == "__main__":
    main()
