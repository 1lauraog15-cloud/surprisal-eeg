#!/usr/bin/env bash
# B5 completo: IDyOM original (Lisp) frente a IDyOMpy, y B3 repetido con su surprisal (D10).
# Requisitos (fuera del repo): SBCL 2.6.9 (Homebrew), Quicklisp en ~/quicklisp e IDyOM v1.8 en
# ~/quicklisp/local-projects/. No usa ~/.sbclrc. Datos y base de datos en data/ (ignorado por git).
# Uso (desde la carpeta del proyecto):  bash src/run_b5.sh      (las partes de EEG tardan ~1-2 h)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/surprisal/bin/python
IDYOMPY_ENV="/opt/miniconda3/bin/conda run --no-capture-output -n idyompy"
SBCL="sbcl --dynamic-space-size 4096 --non-interactive --no-userinit --load src/idyom_lisp/run_idyom.lisp"

# 1. El mismo corpus de entrenamiento que IDyOMpy (947 melodías, sin los 6 duplicados)
$IDYOMPY_ENV python src/prepare_idyom_lisp.py

# 2. IDyOM original: contexto 20 (= IDyOMpy), sin límite (por defecto de IDyOM) y solo LTM (diagnóstico)
IDYOM_ORDER=20 $SBCL
IDYOM_ORDER=nil $SBCL
IDYOM_ORDER=20 IDYOM_MODELS=ltm $SBCL

# 3. Variantes de diagnóstico de IDyOMpy (una cada vez: comparten la carpeta temporal .TEMP)
for vp in pitch length; do
  for opt in "" "--no-augment" "--ltm-only" "--no-augment --ltm-only"; do
    $IDYOMPY_ENV python src/run_idyompy_variant.py $vp $opt
  done
done

# 4. Acuerdo nota a nota, predicción de la música, mayores desacuerdos y figuras
(cd src && $PY compare_idyom_lisp.py)

# 5. EEG: B3 cambiando SOLO la fuente del surprisal; control barajado por partes
(cd src && $PY run_trf_surprisal.py --source lisp_m20 --perm-models AO+M AO+Mp AO+Mo)
(cd src && $PY run_trf_surprisal.py --source idyompy --perm-models AO+M AO+Mp AO+Mo)
(cd src && $PY run_trf_surprisal.py --source lisp_mnil --perm 0)
