# Melodic surprise in the EEG of people listening to Bach

This project re-analyses the EEG dataset of Di Liberto et al. (2020, *eLife*), in which 20 people
listened to ten monophonic pieces by J. S. Bach. That paper reported that melodic surprisal,
estimated with the IDyOM model of musical expectation, improves how well the EEG can be
predicted from the music. I asked four questions:

1. Does melodic surprisal still help once the timing of each note is already in the model?
2. Does the answer depend on the implementation (IDyOMpy against Pearce's original IDyOM)?
3. Does a small recurrent network trained on the same melodies predict the music, and the EEG,
   better than IDyOM?
4. If the same network is trained on Western melodies or on flamenco singing, does it learn
   different expectations about the same notes?

Every decision, number and caveat is recorded in [docs/decisions.md](docs/decisions.md)
(entries D1 to D19), with the analysis choices fixed before the results were seen.

## Main findings

- **Most of the published effect comes from note timing.** With the paper's design I reproduce
  its effect size (d = 1.64). A plain regressor marking when each note starts gives a larger
  gain (d = 2.27), and once those onsets are in the model, surprisal adds almost nothing in net
  terms (d = 0.10, validating on unseen pieces). See D8.
- **The surprisal values are not noise, though.** They beat shuffled versions of themselves
  (p = 0.01). Pitch surprise adds a small, consistent gain (d ≈ 0.6), while rhythmic surprise
  makes predictions slightly worse. Small surprise effects once onsets are controlled for are
  in line with Kern et al. (2022). The pitch gain also survives a control for very high and very
  low notes (d = 0.58). See D8, D9 and D17.
- **IDyOMpy and the original IDyOM disagree note by note** (r ≈ 0.6) but lead to the same EEG
  conclusion. Their values become almost identical (r ≈ 0.97) once IDyOMpy's data augmentation
  and its short-term model are switched off. See D10.
- **Predicting the music better does not mean predicting the brain better.** IDyOMpy predicts
  Bach best of all the models. A small GRU trained on transposed melodies predicts the music
  worse, yet its pitch surprisal explains the EEG better than both IDyOMpy and IDyOM, in all
  three training seeds and with any piece or subject left out. The gain is small in absolute
  terms. See D12 and D13.
- **Two identical networks trained on different corpora learn different expectations.** Each one
  predicts unseen music from its own corpus better. On Bach, most of the difference comes from
  register, since Bach goes higher than flamenco singing. Like Pearce (2018), who trained IDyOM
  on German and Chinese folk songs, this simulates enculturation; it says nothing directly about
  human listeners. See D15 and D16.
- **That difference is not only register or sequence length.** Networks that see only pitch
  intervals, trained on sequences of matched length, still predict their own corpus better:
  125 to 126 of 132 Western melodies, 12 of 12 flamenco tracks and 20 of 20 hand-transcribed
  recordings, in all three seeds. On Bach, without register, the two no longer differ on
  average. See D18.

![Music prediction against EEG gain](results/figures/c_dissociation.png)

*Each point is a model. Further right means it predicts the pitch (left) or rhythm (right) of
the Bach pieces better; higher means its surprisal adds more to the EEG prediction. The two
orderings do not match.*

## Data

- **EEG and stimuli:** Di Liberto et al. (2020), Dryad doi:10.5061/dryad.g1jwstqmh (CC0).
  20 subjects, 64 channels, 10 pieces heard 3 times each. Notes in [docs/data.md](docs/data.md).
- **Training melodies:** the `largeWestern` corpus shipped with IDyOMpy (947 European folk songs
  and Bach chorales), which does not contain the stimuli.
- **Flamenco:** cante100 and cante2midi, automatic and manual note transcriptions of flamenco
  singing by Nadine Kroher (Music Technology Group, Universitat Pompeu Fabra, 2015).

None of the data are included here.

## Methods in brief

The EEG is preprocessed as in the original paper (1–8 Hz, 64 Hz, mastoid reference). Temporal
response functions (ridge regression over lags of 0–350 ms) predict each channel from the
stimulus, and the score is the correlation between real and predicted EEG. The baseline has the
audio envelope and an impulse at every note onset; the surprisal features add impulses scaled by
the surprisal and entropy of each note's pitch and timing. Models are tested on whole pieces
they have never seen, and a control shuffles the surprisal values across notes.

Surprisal comes from IDyOMpy, from the original IDyOM (Lisp, configured to match IDyOMpy), and
from small GRUs in PyTorch that were designed, trained and frozen before looking at Bach or the
EEG. For the flamenco block, the same pitch GRU is trained once on flamenco and once on a
Western corpus with the same number of notes.

## Limitations

- One dataset: 20 subjects and 10 pieces by a single composer.
- The effects that survive are small, and there are many comparisons.
- IDyOMpy is not an exact copy of IDyOM, and the networks learn from a small corpus in a
  different style from Bach.
- The flamenco and Western corpora also differ in transcription quality, which accounts for part
  of the flamenco advantage, and transcribing to semitones loses the microtonality of the
  singing. A pilot that tried to measure this loss (D19) was inconclusive: the public pitch
  curves often follow another source, most likely the guitar, instead of the voice.
- None of this shows that the brain implements any of these models. They are computational
  estimates of expectation, compared on how well they line up with the EEG.

## Repository layout

```
src/        analysis scripts, one per step (each file explains itself in its header)
tests/      simulation tests for the TRF code and the neural networks
notebooks/  figures for blocks A and B
results/    tables, arrays, frozen models and figures
docs/       decisions.md (decision log), data.md (dataset notes), plan.md (work plan)
patches/    a one-line fix to IDyOMpy
```

## Reproducing

The analysis environment is in `environment.yml` (`conda env create -f environment.yml`).
IDyOMpy is cloned into `IDyOMpy/` from github.com/GuiMarion/IDyOMpy (commit `64e006c`), runs in
its own environment called `idyompy`, and needs `patches/idyompy_reset_p2.patch`. The original
IDyOM needs SBCL, Quicklisp and IDyOM v1.8 (see D10). Put the Dryad files in `data/raw/` and run
`python src/prepare_data.py`; the flamenco files go in `data/raw/flamenco/`.

| Block | Scripts, in order |
|---|---|
| A. EEG and baseline TRF | `preprocess.py`, `qc_mastoids.py`, `align_midi.py`, `run_trf_baseline.py`, `notebooks/a5_figures.ipynb` |
| B. Surprisal | `make_mono_midi.py`, `run_idyompy.sh`, `run_trf_surprisal.py`, `run_trf_cv_scheme.py`, `notebooks/b6_figures.ipynb`, `run_context_length.py`, `run_b5.sh`, `run_trf_pitch_height.py` |
| C. Neural networks | `train_nn.py`, `evaluate_nn.py`, `run_trf_surprisal.py --source nn_noaug` and `--source nn_aug`, `compare_c.py`, `audit_c3.py` |
| D. Flamenco | `d_audit.py`, `d_split.py`, `d_train.py`, `d_evaluate.py`, `d_audit_final.py`, `d18_intervals.py`, `d18_explore.py`, `d19_pitch_curves.py` |

The frozen networks of block C are in `results/nn/models/`, with SHA-256 hashes in
`MANIFEST.json`, so that block can be evaluated without retraining.

The networks trained on flamenco (D14 and D18) and the note-level table of D19
(`results/d19/d19_notes.csv`) are not distributed, because they derive from cante100 and
cante2midi. Only the Western networks of block D are included. The hashes of all of them are in
`results/d/models/MANIFEST.json` and `results/d18/models/MANIFEST.json`. To evaluate block D,
download both datasets from the Music Technology Group and retrain with `d_train.py` and
`d18_intervals.py train`.

## Licence

The code is released under the MIT licence (see [LICENSE](LICENSE)). The datasets are not
included and keep the terms set by their authors: the Dryad EEG dataset is CC0, and cante100
and cante2midi come from the Music Technology Group (UPF). IDyOM and IDyOMpy are separate
projects with their own licences.

## References

- Di Liberto, G. M., Pelofi, C., Bianco, R., Patel, P., Mehta, A. D., Herrero, J. L.,
  de Cheveigné, A., Shamma, S., & Mesgarani, N. (2020). Cortical encoding of melodic
  expectations in human temporal cortex. *eLife*, 9, e51784.
- Kern, P., Heilbron, M., de Lange, F. P., & Spaak, E. (2022). Cortical activity during
  naturalistic music listening reflects short-range predictions based on long-term experience.
  *eLife*, 11, e80935.
- Pearce, M. T. (2018). Statistical learning and probabilistic prediction in music cognition:
  mechanisms of stylistic enculturation. *Annals of the New York Academy of Sciences*, 1423,
  378–395.
