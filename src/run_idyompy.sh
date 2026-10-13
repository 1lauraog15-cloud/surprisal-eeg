#!/usr/bin/env bash
# B1: surprisal (IC) y entropía por nota con IDyOMpy, en el entorno conda `idyompy`.
#
# Corpus de entrenamiento (D1): largeWestern (principal) y largeWestern_wt_bach (sensibilidad).
# Viewpoints por separado, como los 4 rasgos de Di Liberto et al. (2020):
#   pitch  -> sorpresa y entropía de la altura
#   length -> sorpresa y entropía del intervalo entre inicios (momento de la nota)
# Resto de opciones por defecto: -q 24, -m 20, LTM + STM, entropía aproximada.
#
# Uso (desde la carpeta del proyecto):  bash src/run_idyompy.sh
# Otro contexto o corpus:  MAX_ORDER=10 CORPORA=largeWestern bash src/run_idyompy.sh
# Salida: data/derived/idyompy/<corpus>_<viewpoint>_m<orden>.pickle  y logs/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/derived/idyompy"
TEST="$ROOT/data/derived/midi_mono"     # MIDI de Dryad sin solapes (src/make_mono_midi.py)
MAX_ORDER="${MAX_ORDER:-20}"
CORPORA="${CORPORA:-largeWestern largeWestern_wt_bach}"
mkdir -p "$OUT/logs"
cd "$ROOT/IDyOMpy"                      # IDyOMpy usa rutas relativas (models/, out/)

for corpus in $CORPORA; do
  for vp in pitch length; do
    tag="${corpus}_${vp}_m${MAX_ORDER}"
    echo "== $tag  ($(date '+%H:%M:%S'))"
    start=$(date +%s)
    # "n": si el modelo ya está entrenado, no lo reentrena (IDyOMpy lo pregunta)
    echo n | /opt/miniconda3/bin/conda run --no-capture-output -n idyompy \
      python App.py -t "dataset/$corpus" -s "$TEST" -v "$vp" -m "$MAX_ORDER" \
      > "$OUT/logs/$tag.log" 2>&1
    res="out/midi_mono/surprises/$corpus/data/${corpus}_quantization_24_maxOrder_${MAX_ORDER}_viewpoints_${vp}"
    cp "$res.pickle" "$OUT/$tag.pickle"
    cp "$res.mat" "$OUT/$tag.mat"
    echo "   hecho en $(( $(date +%s) - start )) s; archivos MIDI saltados: $(grep -h 'have been skiped' "$OUT/logs/$tag.log" | tr '\n' ' ')"
  done
done
