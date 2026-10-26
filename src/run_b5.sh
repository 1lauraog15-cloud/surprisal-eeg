#!/usr/bin/env bash
# Full B5: original IDyOM (Lisp) versus IDyOMpy, and B3 repeated with IDyOM's surprisal (D10).
# Requirements (outside the repo): SBCL 2.6.9 (Homebrew), Quicklisp in ~/quicklisp and IDyOM v1.8 in
# ~/quicklisp/local-projects/. Does not use ~/.sbclrc. Data and database live in data/ (ignored by git).
# Usage (from the project folder):  bash src/run_b5.sh      (the EEG steps take about 1-2 h)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/surprisal/bin/python
IDYOMPY_ENV="/opt/miniconda3/bin/conda run --no-capture-output -n idyompy"
SBCL="sbcl --dynamic-space-size 4096 --non-interactive --no-userinit --load src/idyom_lisp/run_idyom.lisp"

# 1. The same training corpus as IDyOMpy (947 melodies, without the 6 duplicates)
$IDYOMPY_ENV python src/prepare_idyom_lisp.py

# 2. Original IDyOM: context 20 (as IDyOMpy), unbounded (IDyOM's default) and LTM only (diagnostic)
IDYOM_ORDER=20 $SBCL
IDYOM_ORDER=nil $SBCL
IDYOM_ORDER=20 IDYOM_MODELS=ltm $SBCL

# 3. IDyOMpy diagnostic variants (one at a time: they share the .TEMP folder)
for vp in pitch length; do
  for opt in "" "--no-augment" "--ltm-only" "--no-augment --ltm-only"; do
    $IDYOMPY_ENV python src/run_idyompy_variant.py $vp $opt
  done
done

# 4. Note-level agreement, music prediction, largest disagreements and figures
(cd src && $PY compare_idyom_lisp.py)

# 5. EEG: B3 changing ONLY the surprisal source; shuffled control for each feature group
(cd src && $PY run_trf_surprisal.py --source lisp_m20 --perm-models AO+M AO+Mp AO+Mo)
(cd src && $PY run_trf_surprisal.py --source idyompy --perm-models AO+M AO+Mp AO+Mo)
(cd src && $PY run_trf_surprisal.py --source lisp_mnil --perm 0)
