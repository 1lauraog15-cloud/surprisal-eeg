"""B5 (diagnóstico): IDyOMpy con una diferencia "apagada", para atribuir desacuerdos con IDyOM.

Repite lo que hacen App.Train + App.SurpriseOverFolder (B1), con dos opciones:
  --no-augment   entrenar SIN el aumento de datos de IDyOMpy (transposiciones y tempo)
  --ltm-only     solo el modelo de largo plazo (sin STM ni combinación LTM-STM)
No modifica IDyOMpy ni la ruta principal (src/run_idyompy.sh).

Ejecutar en el entorno idyompy, desde la carpeta del proyecto:
    conda run -n idyompy python src/run_idyompy_variant.py pitch --no-augment
Salida: data/derived/idyompy/diag_<viewpoint>_m20[_noaug][_ltm].pickle  (mismo formato que B1)
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "IDyOMpy"))
from idyom import data, idyom  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("viewpoint", choices=["pitch", "length"])
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--ltm-only", action="store_true")
    ap.add_argument("--max-order", type=int, default=20)
    args = ap.parse_args()

    os.chdir(ROOT / "IDyOMpy")                         # IDyOMpy usa rutas relativas (.TEMP)
    model = idyom.idyom(maxOrder=args.max_order, viewPoints=[args.viewpoint])
    corpus = data.data(quantization=24)
    corpus.parse("dataset/largeWestern", augment=not args.no_augment)
    model.train(corpus)
    S, E, files = model.getSurprisefromFolder(str(ROOT / "data" / "derived" / "midi_mono"),
                                              long_term_only=args.ltm_only)
    out = {Path(f).stem: [list(map(float, s)), list(map(float, e))] for s, e, f in zip(S, E, files)}
    tag = (f"diag_{args.viewpoint}_m{args.max_order}" + ("_noaug" if args.no_augment else "")
           + ("_ltm" if args.ltm_only else ""))
    with open(ROOT / "data" / "derived" / "idyompy" / f"{tag}.pickle", "wb") as f:
        pickle.dump(out, f)
    print("guardado", tag)


if __name__ == "__main__":
    main()
