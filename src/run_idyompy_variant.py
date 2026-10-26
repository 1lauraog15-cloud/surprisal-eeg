"""B5 (diagnostic): IDyOMpy with one difference switched off, to trace disagreements with IDyOM.

Repeats what App.Train + App.SurpriseOverFolder do (B1), with two options:
  --no-augment   train WITHOUT IDyOMpy's data augmentation (transpositions and tempo)
  --ltm-only     long-term model only (no STM and no LTM-STM combination)
It does not modify IDyOMpy or the main pipeline (src/run_idyompy.sh).

Run in the idyompy environment, from the project folder:
    conda run -n idyompy python src/run_idyompy_variant.py pitch --no-augment
Output: data/derived/idyompy/diag_<viewpoint>_m20[_noaug][_ltm].pickle  (same format as B1)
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

    os.chdir(ROOT / "IDyOMpy")                         # IDyOMpy uses relative paths (.TEMP)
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
    print("saved", tag)


if __name__ == "__main__":
    main()
