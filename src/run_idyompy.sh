#!/usr/bin/env bash
# B1: note-level surprisal (IC) and entropy with IDyOMpy, in the `idyompy` conda environment.
#
# Training corpus (D1): largeWestern (main) and largeWestern_wt_bach (sensitivity check).
# Viewpoints are run separately, giving the 4 features of Di Liberto et al. (2020):
#   pitch  -> pitch surprisal and entropy
#   length -> surprisal and entropy of the inter-onset interval (note timing)
# Other options are IDyOMpy's defaults: -q 24, -m 20, LTM + STM, approximate entropy.
#
# Usage (from the project folder):  bash src/run_idyompy.sh
# Another context or corpus:  MAX_ORDER=10 CORPORA=largeWestern bash src/run_idyompy.sh
# Output: data/derived/idyompy/<corpus>_<viewpoint>_m<order>.pickle  and logs/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/derived/idyompy"
TEST="$ROOT/data/derived/midi_mono"     # Dryad MIDI files without overlaps (src/make_mono_midi.py)
MAX_ORDER="${MAX_ORDER:-20}"
CORPORA="${CORPORA:-largeWestern largeWestern_wt_bach}"
mkdir -p "$OUT/logs"
cd "$ROOT/IDyOMpy"                      # IDyOMpy uses relative paths (models/, out/)

for corpus in $CORPORA; do
  for vp in pitch length; do
    tag="${corpus}_${vp}_m${MAX_ORDER}"
    echo "== $tag  ($(date '+%H:%M:%S'))"
    start=$(date +%s)
    # "n": if the model is already trained, do not retrain it (IDyOMpy asks)
    echo n | /opt/miniconda3/bin/conda run --no-capture-output -n idyompy \
      python App.py -t "dataset/$corpus" -s "$TEST" -v "$vp" -m "$MAX_ORDER" \
      > "$OUT/logs/$tag.log" 2>&1
    res="out/midi_mono/surprises/$corpus/data/${corpus}_quantization_24_maxOrder_${MAX_ORDER}_viewpoints_${vp}"
    cp "$res.pickle" "$OUT/$tag.pickle"
    cp "$res.mat" "$OUT/$tag.mat"
    echo "   done in $(( $(date +%s) - start )) s; MIDI files skipped: $(grep -h 'have been skiped' "$OUT/logs/$tag.log" | tr '\n' ' ')"
  done
done
