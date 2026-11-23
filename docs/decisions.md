# Decision log

## D1. IDyOMpy training corpus for the Bach melodies

### Decision
- **Main corpus (long-term model, LTM):** `IDyOMpy/dataset/largeWestern/` (953 melodies).
- **Sensitivity analysis:** `IDyOMpy/dataset/largeWestern_wt_bach/` (772 melodies, the same corpus without the Bach chorales).
- **Stimuli to evaluate (`-s`):** the 10 MIDI files **from Dryad** (`data/raw/midi/`), **not** the ones in `IDyOMpy/stimuli/eLife/`. See D2.

### What each source says
| Source | What it says about the corpus | Status |
|---|---|---|
| Di Liberto et al. 2020, *eLife* 9:e51784, Methods ("IDyOM") | Says *"a large corpus of Western music that did not include the stimuli"* without naming it. IDyOM "unbounded" (orders up to the length of the piece), LTM and STM combined, pitch and onset viewpoints | Read (full text on Europe PMC, PMC7053998) |
| Marion et al. 2025, *J. Neurosci. Methods* 415:110347 (IDyOMpy), §3.3 and Fig. 5 | They repeat the Di Liberto 2020 analysis with IDyOM Lisp and with IDyOMpy, both *"trained on the same large Western database"*, and find no significant difference in EEG prediction. The corpora come from KernScores/ESAC | Read (author's PDF) |
| IDyOMpy repository (commit `64e006c`) | `largeWestern/` = 181 Bach chorales + 152 `nova` + 213 `kinder` + 119 `jugoslav` + 104 `oesterrh` + 93 `schweiz` + 91 `elsass`. `largeWestern_wt_bach/` holds the same 772 folk songs (byte for byte), without the chorales | Verified |

**Not verified:** neither the paper nor the repository states that `largeWestern/` is *the same* corpus used by Di Liberto 2020 or Marion 2025. I infer it from the name and the context: it is the only large "Western" corpus in the repository, and the repository ships the eLife stimuli. Confirming it would mean asking the authors (G. Marion / G. Di Liberto).

Also from memory, and unchecked: the 152 `nova` songs match the number of Nova Scotia (Canada) songs in Pearce's (2005) classic corpus, and the chorales run up to no. 185 (nos. 19, 38, 96 and 101 are missing here).

### Why this corpus
1. **Comparability.** It is the closest corpus to the one in the published IDyOMpy replication (Marion et al. 2025), so our EEG result can be set against theirs.
2. **No leakage.** The stimuli are movements from partitas for violin and flute, not chorales. I checked this by finding the longest run of intervals that each stimulus shares with any piece in the corpus: the maximum is 7 to 11 intervals, in pieces of 300 to 1,600 notes. As a control, against an unrelated corpus (music from Shanxi, China) the maximum is 6 to 9. These are generic patterns (scales, arpeggios), not copies.
3. **Sensitivity.** Including the chorales brings in statistics from the *same composer* (though in another genre). That is why I will also train without them (`largeWestern_wt_bach`) and report it if the EEG result changes much between the two corpora.

### Related parameters (to be decided in week 2)
- Viewpoints: `pitch,length` (the default). These correspond to the paper's pitch and onset.
- Maximum order: IDyOMpy defaults to `-m 20`, but the paper used "unbounded" IDyOM. A larger `-m` needs testing to see whether anything changes.
- Combining orders: by default IDyOMpy mixes them with entropy-based weights. `-o 1` uses PPM (method C), as in the Lisp version.
- Quantisation: `-q 24` (the default).

### How faithful IDyOMpy is to IDyOM Lisp (not yet checked)
- Marion et al. 2025 report a note-by-note correlation between Lisp and IDyOMpy of r = 0.7 for surprisal (IC) on Bach chorales and r = 0.31 for entropy, and no significant difference in EEG prediction.
- A later preprint (GraphIDyOM, arXiv:2607.25787) claims that IDyOMpy departs from Lisp more than its own implementation does. I have only seen an abstract and **have not read it**.
- Conclusion: IDyOMpy is **not** an exact replica of IDyOM Lisp. In the talk I will say "IDyOMpy", not "IDyOM", unless I compare the two directly.

### Notes for week 1
- `audio1.mid` and `audio3.mid` have moments where 2 notes sound at once (probably legato overlaps). This needs checking, because IDyOM assumes monophonic melodies.
- `pretty_midi` warns that there are tempo events on tracks other than the first, so the times it computes might be wrong. To align with the EEG I will use the onset vectors in `dataStim.mat`, which are already at 64 Hz, and compare them with what comes out of the MIDI files.


## D2. Which MIDI files to use as stimuli: the Dryad ones

`src/prepare_data.py` compares the Dryad MIDI files with those shipped with IDyOMpy. Result: 8 are identical and **2 are not**.

| Piece | Difference (Dryad → IDyOMpy) | Against the experiment's onsets (`dataStim.mat`, `stim.data{2,·}`) |
|---|---|---|
| `audio9` | 338 → 336 notes: 3 changed pitches and several missing notes (around seconds 25, 58 and 76) | Dryad matches **perfectly** (0 unmatched notes, with a ±20 ms tolerance). IDyOMpy: 2 MIDI notes without a partner in the experiment and 4 experiment notes without a partner in the MIDI |
| `audio2` | 891 → 888 notes: IDyOMpy is missing 3 notes around second 58, and the file has been rewritten (1 track instead of 17) | **Neither version matches well** (about 72 unmatched notes in both), so it cannot settle the choice |

**Decision:** I use the Dryad MIDI files. Dryad describes them as *"the original MIDI files used for the experiment"*, and the data confirm this for `audio9`.

**Pending (week 1):**
- `audio2`: find out why it does not match (tempo drift? the 17 tracks with `smpte_offset` and tempo changes?).
- Between time 0 of each MIDI file and the start of the stimulus there is an offset that differs from piece to piece: about −0.16 s in `audio1`, −0.91 s in `audio2` and −2.23 s in `audio9` (measured with the onsets). To align with the EEG, either estimate it piece by piece or use the onset vectors from `dataStim.mat` directly.

## D3. Aligning the MIDI files with the stimulus

`src/align_midi.py` pairs the pitches in each MIDI file with the experiment's note list (`stim.data{3,·}`: the MIDI pitch at the onset sample, at 64 Hz). It then fits `t_stimulus = a·t_midi + b`. Results in `results/midi_alignment.csv`:

- **Tempo:** a = 1.0000 in 9 pieces and 0.9998 in `audio4`. There is no tempo change.
- **Offset:** b ranges from −0.004 s (`audio3`, `audio6`) to −2.73 s (`audio8`). In `audio2` it is −1.50 s; the earlier estimate (−0.91 s, in D2) was an error in my rough method.
- **Fit error:** median of 0–4 ms (less than one sample at 64 Hz, which lasts 15.6 ms). The maximum is 31 ms, on 2 notes of `audio7`.
- **Unmatched notes:** 7 of 7,839. `audio2`: 4, in a repeated phrase (around seconds 16.5 and 56.1 of the stimulus), where the MIDI has B→A and the experiment a single B. `audio5`: the first note. `audio7`: 2 atypical notes.

**Decision:** the surprisal regressors use **all** the MIDI notes, placed with the linear fit (IDyOMpy needs the full sequence as context). The `matched` column in `data/derived/notes/audioK.csv` flags the 7 doubtful notes.
**This settles** the `audio2` question left open in D2: with the right offset it matches as well as the other pieces.

## D4. How IDyOMpy is run: MIDI without overlaps, one viewpoint at a time, and a patch

**1. MIDI without overlaps (`src/make_mono_midi.py` → `data/derived/midi_mono/`).** IDyOMpy **silently** drops any MIDI file in which a note ends after the next one starts (`myMidi.getRepresentationFromNotes` raises an error that `data.parse` counts as a "skipped file"). With the Dryad files this happened in `audio2` (2 overlaps of 1 tick) and `audio9` (3 overlaps of 59 ticks). They are slurs, not chords. This is probably why the versions of these two pieces in `IDyOMpy/stimuli/eLife/` were edited (and why some notes differ, see D2).
**Fix:** move the end of the overlapping note back to the start of the next one. **Checked:** IDyOMpy reads all 10 pieces, with pitches, inter-onset intervals and initial silence identical to those of the original MIDI files.

**2. One viewpoint at a time.** With `-v pitch,length`, IDyOMpy **multiplies** the pitch and interval probabilities and returns a single IC per note. Di Liberto et al. (2020) use 4 separate features (surprisal and entropy of pitch and of onset timing). So it is run separately with `-v pitch` and `-v length` (`src/run_idyompy.sh`). In IDyOMpy, `length` is the **interval between the onset of one note and the onset of the next** (in 1/24 of a beat), and its probability is assigned to the note at which that interval is completed.

**3. Local patch to IDyOMpy (`patches/idyompy_reset_p2.patch`).** In `idyom.getLikelihoodfromFileSimplifiedEntropies`, the variable `p2` (the short-term model's probability) is not reset at each note:
- with `-v length` the program crashes on the first note (`UnboundLocalError`);
- with `-v pitch,length` it does not crash, but the first rhythm note uses a `p2` left over from pitch.

The patch adds one line (`p2, e2 = None, None` at the start of each note), so that with no context only the long-term model is used. With `-v pitch` the output does not change (checked, see below). It has to be applied after cloning IDyOMpy: `cd IDyOMpy && git apply ../patches/idyompy_reset_p2.patch`.

**4. Other differences from IDyOM Lisp (we leave them as they are, but they must be reported):**
- During training IDyOMpy **augments the data**: it transposes each melody from −6 to +5 semitones and adds versions at double and half speed (`data.augmentData`).
- If a context has never been seen, it uses p = 1/30 and entropy = 4.9 bits (values hard-coded).
- It finds 6 duplicate melodies in `largeWestern` and ignores them.

## D5. Notes with zero probability in IDyOMpy

IDyOMpy reserves no probability for symbols that never occur in training. It gives them p = 0, and the IC comes out at about 52 bits (−log2 of the numerical epsilon). In B1 this happens on **3 of 7,839 notes** (the same with both corpora):
- pitch: `audio1` note 1021 (MIDI 93) and `audio3` note 280 (MIDI 92). The `largeWestern` corpus spans 47 to 86, or 41 to 91 with the ±6 transposition of the augmentation;
- inter-onset interval: `audio1` note 295 (an interval that never occurs in the corpus).

**Decision (for B2):** clip the IC of those notes to the maximum over the remaining notes of that run (about 10–14 bits). Otherwise a single 52-bit value would dominate the scale of the regressor. IDyOM Lisp does not have this problem, because its method (PPM) sets aside probability for unseen events. It is one more difference between the implementations.

## D6. Exclusions: none; subject 2 as a check

**Subject 2** is the only one whose baseline TRF does not beat chance (A4: r = 0.003–0.007; p = 0.06–0.26 depending on the model). Di Liberto et al. (2020) also have one subject without significant tracking, but it is **S20**, not S2 (I do not know whether their numbering matches the file numbering).

Checks done:
- **Mastoids** (`src/qc_mastoids.py`, `results/qc_mastoids.csv`): subject 2's are normal (amplitude 1.11 and 1.14 × that of the scalp; correlation between them 0.73; no flagged trials). Across the 20 subjects the values range from 1.0 to 1.6 × and from 0.60 to 0.91.
- **TRF with lags from −1 to +1 s:** in subjects 1 and 16 the TRF power is concentrated at 170–220 ms (ratio of power outside to inside 0–350 ms: 0.23–0.25). In subject 2 the TRF is almost flat (ratio 0.69) and its maximum falls at negative lags (−46 to −78 ms), which is physiologically impossible.
- **Unresolved:** it may be a subject with very weak tracking, or an EEG synchronisation problem that varies across trials. **Not verified.**

**Decision:** the main analysis uses **all 20 subjects** (no post hoc exclusions). The result **without subject 2** is also reported as a check. The B3 comparisons are within subject, so a subject with no signal adds noise but not bias.

**Doubtful mastoids:** 7 of 600 trials (subject 4 three times, and subjects 11, 13, 14 and 20) have a correlation between mastoids below 0.5 or an amplitude above 3 ×. They are kept, since there are few of them and none is extreme.

## D7. Surprisal regressors (B2) and the design of the comparison (B3), fixed before seeing any results

**Regressors (B2, `src/features.py`):** 4 impulse trains at 64 Hz, like the M features in Di Liberto et al. (2020): S_p and H_p (surprisal and entropy of pitch), S_o and H_o (surprisal and entropy of onset timing). Each impulse sits at the note's sample and its height is the IDyOMpy value (`largeWestern`, `-m 20`).
- **Timing:** the sample from the linear fit (D3) is snapped to the nearest onset in `dataStim.mat` if it is ≤ 1 sample away. This way 7,812 of 7,839 notes coincide exactly with the onset regressor, and the other 27 keep the sample from the fit. No two notes share a sample. The reason: if the melodic impulses were shifted relative to the onsets, they could improve prediction merely by correcting that shift.
- **Scale:** each feature is divided by its global standard deviation. Notes with p = 0 are clipped (D5: 2 for pitch, 1 for onset). The first note of each piece has S_o = H_o = 0 (there is no interval yet).
- **Per-note description:** mean S_p 2.89 bits (SD 2.06); H_p 1.92; S_o 0.50 (median 0.17, since the rhythm is nearly always predictable); H_o 0.49. Correlations: S_p–H_p 0.62, S_o–H_o 0.42, and ≤ 0.26 between pitch and onset.
- **Sensitivity to the corpus (D1):** with and without the Bach chorales, the per-note values correlate at r ≥ 0.995. The sensitivity analysis is expected to give practically the same answer.

**Design of B3 (`src/run_trf_surprisal.py`):**
- **Main comparison:** AO (envelope + derivative + onsets) against AO+M (AO plus the 4 melodic measures). Measure: ΔR = difference in r, averaged over 64 channels and the 10 test pieces. Nested validation leaving out whole pieces, as in A4.
- **Permutation control:** 100 versions of AO+M with the melodic values **shuffled across the notes of each piece** (the 4 measures together; timing unchanged), the same ones for every subject. This separates "the surprisal values matter" from "having more impulses per note helps". Group p = (1 + number of permutations with mean ΔR ≥ real) / 101.
- **Secondary:** O vs O+M (question 1 as worded: against onsets alone); AO+Mp and AO+Mo (pitch only or onset only); AO+M with the corpus without chorales; the main comparison without subject 2 (D6). One-sided Wilcoxon (ΔR > 0) across subjects.
- **Known limitation:** a single λ for all features (as in the mTRF Toolbox used in the paper). When features differ in how useful they are, banded ridge regularisation could favour the larger model. It is not used in the main analysis.
- **Test on subject 1:** AO in B3 reproduces A4's r exactly (0.10561).

## D8. Results of B3/B4: question 1

Measure: ΔR = difference in r (mean over 64 channels and the test pieces or trials). d = d_z (mean/SD of the differences across subjects). n = 20.

**Main comparison (fixed in D7): AO → AO+M, validation by piece.**
- Mean ΔR +0.0002 (median +0.0000); improves in 10/20; Wilcoxon p = 0.35; d = 0.10. **Surprisal does not improve prediction in net terms.**
- **Shuffled-value control:** real AO+M beats shuffled AO+M (mean ΔR +0.0023; d = 1.05; Wilcoxon p = 2·10⁻⁴; 16/20). Group permutation p = 0.010, the smallest possible with 100 permutations. Per subject: 14/20 with p ≤ 0.05. Adding 4 shuffled features **costs** −0.0021 in r (one λ for all features). **The values do carry information, but not enough to pay for their cost.**
- **By part:** pitch only (AO+Mp): +0.0008, 12/20, p = 0.012, d = 0.60. Onset only (AO+Mo): −0.0008, 4/20, p = 1.0, d = −0.55. The rhythm of these pieces is almost constant (median S_o = 0.17 bits), so onset surprisal mostly adds noise.
- **Against onsets alone (O → O+M):** +0.0016, 13/20, p = 0.045, d = 0.37. Nominal; it does not survive correction for the 4 secondary comparisons.
- **Sensitivity:** without chorales in training, the same (+0.0001; 11/20; p = 0.34). Without subject 2, the same. Topography of the gain: largest at T8, C1, C6, FC2, C3; losses at AF7, Fp1, Fpz (an area prone to eye artefacts).

**Replicating the paper's design (`src/run_trf_cv_scheme.py`, `results/b3_cv_scheme.csv`):**

| Comparison | Validation by trial (paper) | Validation by piece (ours) |
|---|---|---|
| A → A+M (the paper's comparison) | +0.0050; 19/20; d = **1.64** | +0.0036; 18/20; d = 1.23 |
| A → A+O (onsets only, no surprisal) | +0.0060; 20/20; d = 2.27 | +0.0050; 19/20; d = 2.02 |
| A+O → A+O+M | +0.0009; 13/20; p = 0.02; d = 0.60 | +0.0000; 10/20; p = 0.35; d = 0.10 |
| A+O → A+M (M instead of onsets) | −0.0002; 10/20; d = −0.09 | −0.0008; 8/20; d = −0.33 |

(median ΔR; subjects with ΔR > 0)

**Reading:**
1. **With the paper's design we reproduce its effect:** d = 1.64, the same value they publish (r_AM > r_A, d = 1.64).
2. **That effect is explained almost entirely by note timing.** The M features are impulses at every note, and the paper's baseline A has no onsets. A plain onset regressor gives a larger gain than M, and M does not improve a model that already has onsets.
3. **Validation by trial inflates the surprisal effects** (A+O → A+O+M: d = 0.10 by piece against 0.60 by trial). The gap in r between the two validation schemes grows with the per-note regressors (medians: A +0.0009, A+O +0.0016, A+M +0.0024, A+O+M +0.0026). This fits the idea that having the other repetitions of the same piece, with the same stimulus, in the training set helps the models with per-note information more.
4. **This agrees with Kern et al. (2022, eLife 11:e80935):** they include onsets in the baseline, replicate on this same Di Liberto EEG, find small surprise effects (Δr ≈ 0.004 in their MEG), and find that adding uncertainty makes prediction worse. The best neural fit uses a short context (5–10 notes). Read in full text (Europe PMC, PMC9836393). Their exact EEG numbers are in their Figure 4, which **I have not verified**.

**Answer to question 1 (provisional):** with a baseline that includes the onsets and validation by piece, IDyOMpy surprisal **does not improve** EEG prediction in net terms. Its values, especially for pitch, carry information that can be detected against shuffled values, but the effect is small.

**Limitations:** IDyOMpy ≠ IDyOM Lisp (D4, D5); `-m 20`; one λ for all features; the measure is averaged over 64 channels; 100 permutations (minimum p 0.0099).

## D9. Sensitivity to IDyOMpy's context length (B7)

IDyOMpy retrained with `-m 5` and `-m 10` (`largeWestern` only; 0 skipped files) and compared with `-m 20`. `src/run_context_length.py`, `results/b7_context_length.csv`. Validation by piece, no permutations (descriptive).

| Context | Mean surprisal per note (S_p / S_o, bits) | AO → AO+M | AO → AO+Mp (pitch only) |
|---|---|---|---|
| 5 notes | 3.24 / 0.58 | median +0.0007; 14/20; p = 0.05; d = 0.42 | +0.0004; 15/20; p = 0.01; d = 0.66 |
| 10 notes | 3.04 / 0.53 | +0.0003; 12/20; p = 0.18; d = 0.23 | +0.0010; 14/20; p < 0.01; d = 0.73 |
| 20 notes | 2.89 / 0.50 | +0.0000; 10/20; p = 0.35; d = 0.10 | +0.0008; 12/20; p = 0.01; d = 0.60 |

(p = one-sided Wilcoxon, ΔR > 0; with `-m 20` the D8 values are reproduced exactly.)

**Reading:**
- **More context predicts the music better** (mean surprisal falls from 3.24 to 2.89 bits) **but does not predict the EEG better:** with all 4 measures, the gain over AO drops from d = 0.42 (5 notes) to 0.10 (20 notes). This points the same way as Kern et al. (2022): the brain seems to use a short context.
- **The pitch part is stable** (d = 0.60–0.73 with all three contexts). What changes with context is mainly the rhythmic part.
- **Caveats:** the differences between contexts have not been tested statistically against each other. Three contexts were tried on the same data, so the best option (5 notes for AO+M) should not be presented as a confirmatory result. Even at best the effect is small (median +0.0007 in r). **The answer to question 1 (D8) does not change.**

## D10. B5: the original IDyOM (Lisp) against IDyOMpy

**Aim:** to check whether the answer to question 1 (D8) depends on using IDyOMpy rather than Pearce's original IDyOM. **Only the source of the surprisal** changes. Preprocessing, subjects, trials, acoustic features, onsets, TRF, lags, regularisation, validation by piece, the measure and the statistics are all those of B3. The whole block is reproduced with `bash src/run_b5.sh`.

**Installation** (outside the repository): SBCL 2.6.9 (Homebrew, which pulled in `xz` as a dependency), Quicklisp in `~/quicklisp`, IDyOM v1.8 (official release of `mtpearce/idyom`, GPL-3.0) in `~/quicklisp/local-projects/`. No Emacs and no `~/.sbclrc`: the scripts load Quicklisp explicitly. SQLite worked without installing anything else. IDyOM's database and caches live in `data/derived/idyom_lisp/` (ignored by git).

**IDyOM configuration** (`src/idyom_lisp/run_idyom.lisp`), chosen to match IDyOMpy's (B1) rather than accepting the defaults blindly:

| Aspect | IDyOMpy (B1) | Original IDyOM | Same? |
|---|---|---|---|
| Training corpus | `largeWestern`, 947 melodies (drops 6 pitch duplicates) | the same 947 (`src/prepare_idyom_lisp.py`, same criterion and order) | yes |
| Test melodies | `data/derived/midi_mono` (10) | the same | yes, note by note (7,839 notes, same pitches and order) |
| Test → training leakage | no | `:k 1` (the default `:k 10` would train on the other Bach pieces) | yes |
| Models | fixed LTM + STM | `:models :both` (the default `:both+` updates the LTM with the test set) | yes |
| Pitch | MIDI (`pitch`) | `cpitch` → `cpitch` | yes |
| Rhythm | `length` = inter-onset interval, 24 per crotchet | `bioi` → `bioi`, 96 per semibreve (= 24 per crotchet). IDyOM cannot predict `onset` from `bioi` | yes, except 6 of 7,829 intervals (`audio7`, ±1 unit from rounding: IDyOM rounds onsets, IDyOMpy rounds intervals) |
| First note (rhythm) | no interval → IC = H = 0 (D7) | set to 0 the same way during conversion | yes |
| Context | `-m 20` (LTM and STM) | `:order-bound 20` (main); unbounded (secondary: IDyOM's default and the paper's setting) | yes |
| Units | bits | bits (checked: IC = −log2 p) | yes |
| **Data augmentation** | transposition −6…+5 and tempo variants | none | **no** (it does not exist in IDyOM) |
| **Smoothing and combination** | mixture of orders weighted by entropy; LTM-STM weighted by entropy; approximate entropy | PPM (escape C with blending in the LTM; X with update exclusion in the STM); geometric combination with bias 7 | **no** (by design) |
| **Alphabet / p = 0** | training alphabet only → p = 0 on 3 notes (D5) | includes the test pitches → no p = 0 | **no** |

**1. Note-by-note agreement (IDyOMpy B1 against IDyOM, context 20; `results/b5_agreement.csv`, figures `b5_scatter_idyompy_vs_idyom.png` and `b5_distributions.png`):**

| | Pearson | Spearman | MAE | RMSE | Mean IDyOMpy / IDyOM | \|diff\| > 2 bits |
|---|---|---|---|---|---|---|
| Pitch IC | 0.57 | 0.57 | 2.05 | 3.21 | 2.89 / 4.25 | 31.2 % |
| Rhythm IC | 0.67 | 0.77 | 0.61 | 1.71 | 0.50 / 0.91 | 6.0 % |
| Pitch entropy | 0.07 | 0.09 | 1.05 | 1.39 | 1.92 / 2.75 | n/a |
| Rhythm entropy | 0.51 | 0.63 | 0.55 | 0.80 | 0.49 / 0.87 | n/a |

**2. Where the differences come from, checked with variants that switch off one difference at a time** (`src/run_idyompy_variant.py`; with everything switched on, the script reproduces B1 exactly). Pearson correlation of the IC:

| Comparison | Pitch | Rhythm |
|---|---|---|
| IDyOMpy (B1) vs IDyOM | 0.57 | 0.67 |
| IDyOMpy without augmentation vs IDyOM | 0.75 | 0.90 |
| LTM only in both | 0.73 | 0.69 |
| **No augmentation and LTM only** | **0.97** | **0.985** |
| IDyOM context 20 vs unbounded | 0.97 | 0.91 |

- **Checked:** with augmentation switched off and no STM, the two implementations nearly coincide. The differences come mainly from **IDyOMpy's data augmentation** and from **the STM and the LTM-STM combination**, not from the core of the long-term model.
- **Checked:** the largest disagreements (the 15 worst for pitch, `results/b5_top_disagreements.csv`) are high notes (MIDI 80–88; the corpus reaches 86 and the pieces 93). IDyOM gives them 16–21 bits (its LTM without STM, 17–21); IDyOMpy gives 1–5. In IDyOMpy without augmentation, several of them drop to p = 0. Transposition widens the corpus register, and IDyOMpy's combination gives more weight to the STM.
- **Checked:** p = 0 in IDyOMpy accounts for 1 of the notes with |diff| > 2 bits; rhythmic rounding, for 6 intervals.
- **Hypothesis (not checked):** the low agreement in entropy (0.07 for pitch; 0.80 even without augmentation and with LTM only) is due to IDyOMpy's approximate entropy (`-g 1` computes the exact one; not tried).
- Among notes with |diff| > 2 bits, for pitch: 421 due to augmentation, 803 to the STM and combination, 1,220 not resolved by switching off a single difference, 1 due to p = 0. For rhythm: 167, 72 and 233.

**3. Predicting the music** (mean surprisal per note = cross-entropy, in bits; mean of the 10 pieces; `results/b5_music_prediction.csv`):

| | IDyOMpy | IDyOM context 20 | IDyOM unbounded |
|---|---|---|---|
| Pitch | 2.99 | 4.43 | 4.29 |
| Rhythm | 0.68 | 1.24 | 1.22 |

IDyOMpy predicts the Bach melodies better in 10/10 pieces for pitch (Wilcoxon p = 0.002) and 8/10 for rhythm (p = 0.010). Its 3 notes with p = 0 are counted here as 40 bits; the true cross-entropy would be infinite. **Predicting the music better does not mean predicting the EEG better** (see point 4, and D9).

**4. EEG** (`results/b3_trf_surprisal_lisp_m20.*`, `_lisp_mnil.*`; IDyOMpy rerun as `_idyompy.*`, which reproduces B3 exactly: all 140 r values and the 100 permutations). Median ΔR; subjects with ΔR > 0; one-sided Wilcoxon; d = d_z:

| Source | AO → AO+M (main) | AO → AO+Mp (pitch) | AO → AO+Mo (rhythm) | O → O+M |
|---|---|---|---|---|
| IDyOMpy | +0.0000; 10/20; p = 0.35; d = 0.10 | +0.0008; 12/20; p = 0.012; d = 0.60 | −0.0008; 4/20; d = −0.55 | +0.0016; 13/20; p = 0.045; d = 0.37 |
| IDyOM, context 20 | +0.0000; 10/20; p = 0.38; d = 0.04 | +0.0011; 15/20; p = 0.006; d = 0.67 | −0.0011; 3/20; d = −0.58 | +0.0017; 14/20; p = 0.006; d = 0.65 |
| IDyOM, unbounded | −0.0001; 9/20; p = 0.52; d = 0.05 | +0.0010; 14/20; p = 0.009; d = 0.59 | −0.0011; 3/20; d = −0.90 | +0.0010; 14/20; p = 0.009; d = 0.64 |

- **Direct difference IDyOM − IDyOMpy in ΔR**, per subject: AO+M mean −0.0001 (two-sided Wilcoxon p = 0.81); AO+Mp +0.0002 (p = 0.78). No difference.
- **Shuffled control** (100 permutations, the same for every subject; minimum group p = 0.010):
  - IDyOM: real AO+M +0.0001 against shuffled −0.0022 (d = 1.00; 16/20 subjects with p ≤ 0.05); pitch +0.0011 against −0.0008 (d = 1.40; 16/20); rhythm −0.0010 against −0.0015 (d = 0.36; 4/20). Group p = 0.010 in all three.
  - IDyOMpy: AO+M d = 1.05 (14/20); pitch d = 1.20 (10/20); rhythm d = 0.36 (7/20). Group p = 0.010 in all three.
  - Without subject 2, the same.

**Classification of the result: B.** The implementations differ numerically (r = 0.57–0.67 note by note; IDyOMpy predicts the music better), but **the EEG conclusion does not change**. With the baseline that includes onsets and validation by piece, surprisal gives no net improvement in prediction with either of them (nor with unbounded IDyOM). The pitch part contributes a small, consistent effect (d ≈ 0.6–0.7) and the rhythm part makes things worse, and the real values beat the shuffled ones with both.

**Limitations:** data augmentation and model combination cannot be matched across the implementations (hence the diagnostic variants); only the `cpitch`/`bioi` configuration was compared (IDyOM is often run with more viewpoints, such as intervals, which might predict the music better); IDyOMpy's entropy is approximate; the IDyOMpy variants fail if run at the same time (they share `.TEMP`), so `run_b5.sh` runs them one after another.

**Summary for the README and slides:** *We repeated the analysis with Pearce's original IDyOM, configured like IDyOMpy. The two implementations give note-by-note surprisal values that are only moderately alike (r ≈ 0.6), and almost identical (r ≈ 0.97) once IDyOMpy's data augmentation and the short-term model are switched off. IDyOMpy predicts the music better. Yet the EEG result is the same with both: once the timing of each note is controlled for, melodic surprise does not improve EEG prediction in net terms, and only pitch surprise adds a small, consistent effect.*

## D11. Block C: design of the neural model, fixed before training

**Separate questions.** C1: does a small network predict the music (the 10 Bach pieces, never seen) better than IDyOM? C2: does its surprisal explain the EEG better than IDyOM's, with acoustics and onsets already controlled for? "Better" in C1 does not imply "better" in C2.

**Data and leakage**
- Training: the same 947 melodies as IDyOMpy and IDyOM (`data/derived/idyom_lisp/corpus_largeWestern`; 42,763 notes; length 8–185, median 42; pitches 47–86; 21 distinct interval values). No stimulus is in the corpus: the longest run shared with any melody is 7–11 pitch intervals (generic patterns, as in D1).
- Test: the 10 Bach pieces (7,839 notes; 301–1,604 notes per piece; pitches 55–93). 7 pitches (67 notes) and 3 intervals (16 notes) in the test set never occur in training. There is a large change of style: semiquavers dominate in Bach (73 % of intervals) but make up 6.5 % of the corpus.
- An 85/15 split **by melody**, stratified by subcorpus, seed 2026. Augmentation is applied **after** splitting and to the training set only; validation always uses the original melodies.
- **Bach is the test set, not the validation set:** no decision (architecture, augmentation, hyperparameters, epoch, seed) is made by looking at the Bach pieces. **The EEG stays locked** until the models are frozen.

**Representation (the same as IDyOMpy/IDyOM, `src/nn_data.py`):** MIDI pitch, and the inter-onset interval in 1/24 of a crotchet. Two separate networks: the pitch network only sees pitches and the rhythm network only sees intervals (like `cpitch` and `bioi`), so they get no information that IDyOM did not have, and pitch surprisal and rhythm surprisal come out separately. Vocabularies fixed a priori: 128 MIDI pitches and intervals 0–192, plus a start symbol. Input = start + sequence[:-1]; target = sequence. The first note has no interval, so it is not predicted and its rhythmic surprisal is 0 (as in D7).

**Two co-primary conditions (augmentation is an experimental variable here, not a training trick):**
- **Without augmentation:** compared mainly with IDyOM (and its LTM), which does not augment data either.
- **With augmentation:** the same augmentation as IDyOMpy, to compare under an equivalent data regime. Pitch: transpositions from −6 to +5 semitones. Rhythm: IDyOMpy's tempo variants (`data.augmentRythm`).

**Check of IDyOMpy's tempo variants** (with its own code and with our replica, which gives exactly the same output):
- In IDyOMpy, `length` is exactly the inter-onset intervals (`score.duration[:-1]`; all 947 lists match our representation). The branch depends on their mean: > 24 → ×½ and ×¼ (219 melodies); < 10 → ×2 and ×4 (15); otherwise → ×½ (713). The "< 7" branch is never reached. In total, 1,181 variants.
- **Consequence:** the augmentation nearly always speeds things up. Semiquavers go from 2,740 to 27,433 (2,740 + 24,693), so the training rhythm becomes much closer to Bach's. This is not leakage (the rule is fixed and never looks at the test set), but it accounts for part of IDyOMpy's rhythmic advantage and has to be reported.
- Minor effects: rounding creates new values (1, 2, 10, 15, 21, 33; 2 and 21 occur in the test set); only 4 melodies change their proportions; 2 variants coincide with an original melody and 21 repeat one another; no interval becomes 0; the maximum (144) fits in the vocabulary. None of this calls for a change of design.

**Model and training (`src/nn_model.py`, `src/train_nn.py`):**
- One-layer GRU, embedding 32, hidden state 64; the only alternative is a hidden state of 128.
- Dropout 0.2 on the GRU output; Adam (lr = 1e-3); batches of 32 melodies with padding and masking.
- Early stopping on validation loss (patience 10, at most 200 epochs). Checkpoint = the epoch with the lowest validation loss.
- 2 streams (pitch, rhythm) × 2 conditions × 2 sizes × 3 seeds (2026, 2027, 2028) = 24 training runs.
- **Size rule:** for each stream and condition, the size with the lowest validation loss averaged over the 3 seeds; if the relative difference is < 1 %, 64 (the smaller one) is chosen.
- **Rule for the model that goes into the EEG analysis:** seed 2026 of the chosen size, for each condition. Seeds 2027 and 2028 only measure stability (music, and EEG without permutations) and are never chosen.

**Evaluation:**
- Each Bach piece is processed whole from start to end (the network does not learn within the piece: it only has its internal state, with nothing equivalent to IDyOM's STM).
- Surprisal = −log₂ P (bits); entropy of the predictive distribution (bits).
- C1: mean surprisal per note and per piece; paired comparison over the 10 pieces against full IDyOMpy and IDyOM and against their LTM-only versions (B5).
- C2: the B3/B5 pipeline unchanged (`run_trf_surprisal.py --source`): AO, AO+Mp, AO+Mo and AO+M, with M = surprisal and entropy, as in B3; shuffled control with 100 permutations, separately for M, Mp and Mo.

## D12. Block C results: the GRU against IDyOM on music (C1) and on EEG (C2)

Design fixed in D11. Order of the commits: design (D11) → models trained and frozen by validation (`results/nn/models/`, with SHA-256 hashes in `MANIFEST.json`) → evaluation on Bach (C1) → EEG (C2). No decision was made by looking at Bach or at the EEG.

**Training** (`src/train_nn.py`; `results/nn/training_summary.csv`, `curves.csv`, figure `c_training_curves.png`):
- 24 models, all of which stopped on their own (epochs 32–172). Validation varies by < 0.02 bits across seeds.
- Selection (D11 rule): pitch without augmentation → 128 (2.474 against 2.506 bits); pitch with augmentation → 128 (2.413 against 2.477); rhythm without augmentation → **64** (128 is only 0.4 % better: 1.071 against 1.075); rhythm with augmentation → 128 (1.074 against 1.098).
- Parameters: pitch 82,848; rhythm 37,569 (h64) or 93,313 (h128).

**C1. Predicting the music** (`src/evaluate_nn.py`; `results/nn/c1_*.csv`; figures `c_music_prediction.png` and `c_scatter_gru_vs_idyom.png`). Mean surprisal per note (mean of the 10 pieces, bits):

| Model | Pitch | Rhythm |
|---|---|---|
| IDyOM | 4.43 | 1.24 |
| IDyOM LTM only | 5.68 | 1.87 |
| IDyOMpy without augmentation | 3.93 | 1.05 |
| IDyOMpy | **3.00** | **0.68** |
| IDyOMpy LTM only | 4.14 | 0.99 |
| GRU without augmentation (s2026; s2027, s2028) | 4.80 (4.38; 4.59) | 1.95 (1.67; 1.83) |
| GRU with augmentation (s2026; s2027, s2028) | 3.82 (3.76; 3.87) | 1.21 (0.77; 0.78) |

- Pitch: the GRU without augmentation is worse than IDyOM (better on 2/10 pieces; Wilcoxon p = 0.014) and than IDyOMpy without augmentation (1/10), but better than their LTM-only versions (10/10 and 9/10). The GRU with augmentation is worse than IDyOMpy (1/10; p = 0.004), better than IDyOMpy LTM only (9/10) and better than IDyOM (8/10; p = 0.037).
- Rhythm: the GRU without augmentation does not differ from IDyOM (5/10; p = 0.92); the GRU with augmentation is worse than IDyOMpy (1/10; p = 0.004). The rhythm mean is dominated by `audio7` (ornaments with intervals of 2 and 3 units, rare in the corpus): the GRU gives 9.5–11.6 bits without augmentation and 1.4–5.5 with it, against 4.3 (IDyOM) and 1.5 (IDyOMpy). On the test set, rhythm varies a lot across seeds even though validation is almost identical, so generalisation to Bach is unstable.
- Note-by-note agreement (Pearson), pitch: GRU without augmentation vs IDyOM 0.68, vs IDyOM LTM only 0.75, vs IDyOMpy 0.43; GRU with augmentation vs IDyOMpy 0.43. Rhythm: 0.42–0.65.
- Disagreements (descriptive, `c1_disagreements.csv`): for rhythm, 54–64 % of the disagreements above 2 bits are rare intervals (< 1 % of the corpus), which surprise the GRU much more (+3.1 to +5.8 bits on average). For pitch, the GRU without augmentation is more surprised than IDyOM in the high register (MIDI ≥ 85: +2.2 bits against +0.4 elsewhere), and the GRU with augmentation more than IDyOMpy on leaps larger than 7 semitones (+1.9 against +0.9). There is no pattern at the start of the pieces or on repeated notes.
- **Answer to C1: D.** The network does not predict the music better than IDyOM. It beats the long-term-only models but not the full ones, which learn within each piece (STM); a recurrent network has no such mechanism.

**C2. EEG** (`run_trf_surprisal.py --source nn_noaug|nn_aug`, pipeline unchanged; `src/compare_c.py`; `results/nn/c2_eeg.csv`, `c2_pairwise.csv`; figure `c_dissociation.png`). Gain over AO (envelope + onsets), validation by piece; d = d_z; control with 100 permutations:

| Source | Pitch (AO+Mp) | Rhythm (AO+Mo) | All four (AO+M) |
|---|---|---|---|
| IDyOM | d = 0.67; 15/20; p = 0.006 | d = −0.58; 3/20 | d = 0.04; 10/20; p = 0.38 |
| IDyOMpy | d = 0.60; 12/20; p = 0.012 | d = −0.55; 4/20 | d = 0.10; 10/20; p = 0.35 |
| GRU without augmentation | d = 0.59; 16/20; p = 0.008 | d = −0.91; 4/20 | d = −0.16; 7/20; p = 0.83 |
| **GRU with augmentation** | **d = 1.15; 16/20; p < 0.0001** | **d = −2.52; 0/20** | d = −0.26; 6/20; p = 0.92 |

- **Shuffled control:** real pitch surprisal beats shuffled with every source (group p = 0.01; GRU with augmentation: d real − shuffled = 1.56). For rhythm, the GRU with augmentation is **worse** than its shuffled version (p = 1.0), and the GRU without augmentation cannot be told apart from it (p = 0.09).
- **Direct comparison (two-sided Wilcoxon):** pitch from the GRU with augmentation beats IDyOMpy in 19/20 subjects (p = 0.0004) and IDyOM in 16/20 (p = 0.002). The GRU without augmentation does not differ from IDyOM on pitch (p = 0.52).
- **Stability (seeds 2027 and 2028, no permutations):**
  - Pitch from the GRU with augmentation: d = 1.33 and 1.37; it beats IDyOMpy in 20/20 and 18/20 subjects. **Robust.**
  - Rhythm from the GRU with augmentation: d = −0.16 and −0.14 (against −2.52 with seed 2026), which is why all four measures give d = +0.77 and +0.87 (16/20, p < 0.001). The seed 2026 rhythm model is an outlier; it was also the one that predicted Bach's rhythm worst. **The four-measure result depends on the seed and is not robust.**
  - GRU without augmentation: pitch d = 0.93 and 0.93; rhythm −0.70 and −0.77; all four +0.27 and +0.22.

**Music and EEG dissociate (the central question of the block):** the ranking for music prediction (IDyOMpy < GRU with augmentation < IDyOM < GRU without augmentation, in pitch bits) does **not** match the ranking for EEG (GRU with augmentation > IDyOM ≈ IDyOMpy ≈ GRU without augmentation). IDyOMpy, the best at predicting the music, is not the best at explaining the EEG. The GRU with augmentation, worse than IDyOMpy on the music, explains the pitch part of the EEG better, and does so robustly across seeds. Predicting the music better does not imply predicting the EEG better.

**Exploratory analysis (not planned in D11; no permutations):** EEG with the surprisal of B5's long-term-only models. Pitch: IDyOMpy LTM only d = 1.08 (17/20; music 4.14 bits) against full IDyOMpy d = 0.60 (music 3.00 bits); IDyOM LTM only d = 0.49 against 0.67. Within IDyOMpy, removing the STM makes music prediction worse and EEG prediction better. The two models with the largest EEG gain (GRU with augmentation, IDyOMpy LTM only) have two things in common: they do not adapt to the piece, and they saw transpositions during training. **A hypothesis, not a conclusion:** with IDyOM (no augmentation), removing the STM does not help, and the GRU with augmentation still beats IDyOMpy LTM only (17/20).

**Classification (D11):** music → **D** (the network does not beat IDyOM on music). EEG → overall, the network does not explain the EEG better (the result depends on the seed), but its **pitch** surprisal does, robustly, even though it predicts the music worse than IDyOMpy. We cannot conclude that the brain implements this architecture: what we compare are computational estimates of expectation.

**Limitations:** a small corpus (42,763 notes) in a different style from the test set; the GRU does not learn within the piece; the rhythm model is unstable out of domain; `audio7` dominates the rhythm mean; one λ for all features (as in B3); many comparisons (the pitch results for the GRU with augmentation survive a correction for about 15 tests); the exploratory analysis was not planned.

**Summary for the README and slides:** *We trained small recurrent networks on the same corpus as IDyOM and froze them before looking at Bach or at the EEG. The network does not predict the music better than IDyOM, because it lacks learning within each piece. Even so, its pitch surprisal explains the EEG better than that of IDyOM and IDyOMpy, consistently across seeds. The model that best predicts the music (IDyOMpy) is not the one that best predicts the brain: being a good model of the music and matching the neural response are two different things.*

## D13. C3 audit: robustness of the pitch result of the augmented GRU

Nothing is trained or chosen here; the same frozen surprisal (seed 2026) and the same pipeline (`src/audit_c3.py`, which reproduces the C2 values exactly; `results/nn/c3_*.csv`).

1. **Dropout:** it is applied as a separate layer, `nn.Dropout(0.2)`, on the GRU output before the linear layer. It is active in training and off in evaluation (checked). `nn.GRU` has `dropout = 0` (with one layer it would have no effect anyway): **there is no recurrent dropout**, as designed.
2. **Leaving out each piece** (removed from both training and test; 10 versions):
   - against AO: d = 0.88–1.33 (16–18/20 subjects; p ≤ 0.0012);
   - against IDyOMpy: d = 0.89–2.07 (18–20/20; p ≤ 0.0009);
   - against IDyOM: d = 0.53–1.60 (15–20/20; p ≤ 0.011; the minimum is without `audio9`).
   No single piece carries the result.
3. **Leaving out each subject:** against AO, d = 1.09–1.25; against IDyOMpy, 1.18–1.58; against IDyOM, 0.77–1.26. No single subject carries it.
4. **By piece (descriptive):** the GRU's mean advantage over IDyOMpy is positive in all 10 pieces (from +0.0001 in `audio5` to +0.0034 in `audio1`), and the GRU is better in 10 to 20 of the 20 subjects depending on the piece. The effect is spread out, not concentrated.
5. **Note-by-note disagreement against contribution to the EEG:** this cannot be done cleanly with this pipeline. The TRF scores the prediction of a continuous signal, and the responses to successive notes overlap (a note every ~150 ms with a 350 ms window), so there is no separable contribution per note. As a descriptive approximation by piece (n = 10), the correlation between the mean disagreement in pitch surprisal and the EEG advantage is r = +0.55. This is not a test.
6. **Rhythm:** on music, 1.21 / 0.77 / 0.78 bits (seeds 2026 / 2027 / 2028). Without `audio7`: 0.74 / 0.69 / 0.71. On `audio7`: 5.49 / 1.42 / 1.42. On EEG: d = −2.52 / −0.16 / −0.14. With seed 2026, **leaving out `audio7` makes the penalty disappear** (d = +0.05; 11/20), whereas leaving out any other piece keeps it (d from −2.75 to −1.60). The shuffled control (seed 2026) gives real worse than shuffled (p = 1.0). Augmentation multiplies the semiquavers in training (from 2,740 to 27,433; D11). **Classification: unstable** (it depends on the seed and on a single piece with rare ornaments).
7. **Verdict.** The statement stands: *"The augmented GRU did not predict the music better than IDyOMpy, but its pitch surprisal gave an incremental prediction of the EEG, beyond acoustics and onsets, that was larger than IDyOMpy's and IDyOM's and stable across seeds."* With these qualifications:
   - the effect is small in absolute terms (mean ΔR +0.0023 on r ≈ 0.08);
   - against IDyOM it is weaker than against IDyOMpy (minimum d 0.53);
   - one dataset (20 subjects, 10 pieces by one composer) and many comparisons;
   - a single λ;
   - the GRU predicts Bach's pitch **better than IDyOM**, though worse than IDyOMpy;
   - the "no STM + transpositions" explanation is **only a hypothesis** (D12, exploratory analysis);
   - it does not imply that the brain implements a GRU.

## D14. Block D: simulated enculturation (pitch only, GRU only), fixed before training

A small proof of concept: **if the same architecture, with the same amount of experience, is trained in two different musical environments, does it learn different expectations about the same notes?** This is **simulated** enculturation: there are no flamenco listeners and no EEG in this block.

**Audit (D1, `src/d_audit.py`):**
- The 20 cante2midi recordings (manual) **are also in cante100** (automatic). They match on MusicBrainz ID, on anthology/CD/track and on title. The two transcriptions of the same recording are not very alike: onset + pitch (±50 ms) agree on 39–46 % of notes.
- Pitches already come as whole semitones, with no invalid values. They are derived from the f0 curve, segmented into notes automatically (cante100) or corrected by hand using each recording's tuning (cante2midi). **The microtonality of the cante is lost at the source.**
- The `.notes` files are read, not the `.mid` files, which carry an extra A4 for alignment with the audio.

**Data (D2, `src/d_split.py`, seed 2026):**
- **Flamenco:** only the 80 cante100 tracks that are not in cante2midi, split **by singer** so that no singer appears in two sets. A deterministic random search with about 12 test tracks and 8 validation tracks picks the assignment that spreads the style families best.
  - Result: train 60 tracks (18,442 notes, 30 singers), validation 8 (1,935 notes, 3 singers), test 12 (3,374 notes, 8 singers, all 10 families).
  - Trade-off: validation has only 3 singers, and the training set has only 3 fandangos, because 5 of the 10 are in cante2midi.
- **Manual test:** the 20 cante2midi recordings, used only for testing and never for training. 7 of their 15 singers also appear in the flamenco training set; with these anthologies this cannot be avoided.
- **Western:** Block C's 804 training melodies in a fixed random order, taken whole until they match the flamenco note count.
  - Train: 419 melodies, 18,454 notes (+12 relative to flamenco). Validation: 43 melodies, 1,931 notes (−4).
  - Western test: Block C's 143 validation melodies. No Block D model sees them.
- **Near-duplicates:** a test sequence counts as a near-duplicate if it shares with some training or validation sequence an exact run of intervals covering ≥ 50 % of it.
  - There are 11 in the Western test set (chorales with the same melody) and none in the flamenco ones.
  - **The main analysis excludes them**; results with them are reported as well.
- **Sequences:** each melody or track is one whole sequence; nothing is concatenated or cut up. The flamenco tracks are much longer (median ≈ 280 notes against ≈ 42). This difference cannot be removed without cutting the tracks.

**Model (D3–D4), identical for both corpora:**
- Block C's pitch GRU with augmentation and the size already chosen in C (D11): embedding 32, hidden 128 and dropout 0.2 on the output.
- Adam with lr 10⁻³, batches of 32, early stopping with patience 10 and at most 200 epochs.
- MIDI vocabulary 0–127. Surprisal = −log₂ P(pitch | previous pitches), in bits.
- Augmentation: transpositions from −6 to +5 on the training set, as in C. No hyperparameter is searched.
- Seeds 2026 (main), 2027 and 2028 (stability). The models are frozen with SHA-256 before evaluation.

**Register (D4):**
- With augmentation, flamenco covers pitches 47–80 and Western 42–89. Common support: 47–80.
- 1,047 of the 7,839 Bach notes fall outside the common support.
- The augmentation is not changed. Bach is analysed **in full** and **with only the notes inside the common support**.

**Evaluation (D6–D9), with the frozen models:**
- Mean surprisal per note on each test set: Western, flamenco automatic, flamenco manual and Bach (complete, and restricted to the common support).
- Test of corpus specificity: per sequence, ΔS = S_flamenco − S_western, with a Wilcoxon test against 0 on each test set and a Mann-Whitney test between the Western test set and each flamenco test set (interaction).
- On Bach, per-note ΔS against:
  - register (MIDI pitch), with its correlation and the variance it explains on its own;
  - interval size and direction;
  - repetition;
  - pitch class.
- There is no scale degree, because we have no reliable key estimate.
- Intervals (D5): descriptive only, the interval distribution of each corpus. There is no second model.
- Examples (D9), with a fixed rule:
  - Bach notes **inside the common support** with the largest |ΔS| (seed 2026) and the same sign in all 3 seeds;
  - each at least 8 notes away from any note already chosen in the same piece;
  - 8 examples.
- Bach decides nothing.

## D15. Block D results (simulated enculturation)

`src/d_train.py` and `src/d_evaluate.py`; `results/d/`, `results/figures/d_*.png`.

**Training:**
- 6 GRUs: Western and flamenco × 3 seeds, with 82,848 parameters each.
- None reaches the epoch limit: the flamenco models stop at epochs 58–72 and the Western ones at 27–33.
- Nothing was chosen in D: the size, the main seed and the procedure were all fixed by C and D14. *(Corrected in D16: size 128 was chosen in C using a set that is the Western test set in D.)*
- The flamenco model with seed 2026 was retrained after an interruption and reproduced the same epoch, with weights equal up to differences of 10⁻⁷.

**Prediction matrix (bits/note, seed 2026; in brackets, the range over the 3 seeds):**

| Model | Western | Flamenco autom. | Flamenco manual | Bach (all) | Bach (common support) |
|---|---|---|---|---|---|
| Western | **2.47** (2.47–2.48) | 3.38 (3.34–3.40) | 2.77 (2.72–2.77) | **4.01** | **3.82** |
| Flamenco | 2.93 (2.92–2.94) | **2.90** (2.88–2.90) | **2.44** (2.44–2.45) | 5.36 (5.36–5.84) | 4.17 (4.17–4.48) |

- **Corpus specificity: yes.** ΔS = S_flamenco − S_western:
  - on the Western test set: +0.50 bits, with ΔS > 0 in 128 of 132 melodies;
  - on flamenco automatic: −0.47 (12/12 tracks);
  - on flamenco manual: −0.34 (20/20 recordings with seed 2026; 19/20 with 2027);
  - ~~the Western vs flamenco interaction gives p < 10⁻⁶ (Mann-Whitney) in all 3 seeds~~ *(withdrawn in D16: the result is reported descriptively).*
- **Robustness:** the crossover does not depend on register (every note in the musical test sets lies inside the common support) or on the near-duplicates (with them, +0.51).
- **Transcription:**
  - the pattern holds with the manual transcription;
  - on the same 20 recordings transcribed automatically, ΔS = −0.40, against −0.34 with the manual one;
  - the manual transcriptions are more predictable for both models.

**Bach (D8):**
- Overall, Bach surprises the flamenco model more: ΔS = +1.35 bits per note, positive in all 10 pieces. But **it is mostly register**:
  - the 1,047 notes outside the common support (above G#5) account for 77 % of the total ΔS **with sign** (+7.8 bits per note); in absolute values, 45 % (D16);
  - inside the common support, ΔS = +0.35 (0.35–0.64 depending on the seed);
  - in the core of the flamenco corpus (G3–C5, percentiles 1–99 of its training set; exploratory), ΔS = −0.20 (−0.12 and −0.52 with the other seeds): there Bach does **not** surprise the flamenco model more.
- Inside the common support, pitch explains 33 % of the variance of per-note ΔS, interval 23 % and both together 51 %.
- In the core, interval weighs more than pitch (30 % against 15 %):
  - Bach's stepwise motion surprises the flamenco model a little more (+0.41);
  - large leaps surprise the Western model more (sixth to octave: −1.5; more than an octave: −2.9). Note that the automatic flamenco training set has more leaps of an octave or more (0.2 % against 0.0 %), partly because of octave errors in the automatic transcription (D1: 0.6 % against 0.1 % in the manual one).
- Pitch class is not interpreted: the −6 to +5 transpositions cover all 12 classes.
- Stability: per-note ΔS correlates at r = 0.88–0.92 across seeds.

**Intervals (D5, descriptive):**
- Flamenco has more stepwise motion (54 % against 49 %) and fewer leaps of a fourth or fifth (6 % against 9 %) than the Western corpus.
- Bach resembles neither: 1.6 % repetitions against about 22 %, and a mean leap of 3.7 semitones.

**Examples (D9, rule from D14):**
- The 8 Bach notes with the largest |ΔS| inside the common support are all high (F#5–G#5, the top of the common support). Four of them are among the first 5 notes of a piece, and the other four come right after high notes (A5–C6), with ΔS from +8.5 to +11.5 bits.
- The rule found no examples of "same pitch, different melodic expectation": the strongest disagreement is one of register.

**Acceptable claim:** *training the same architecture, on the same number of notes, on different corpora produces different statistical expectations: each model predicts its own corpus better, also with manual transcription. On Bach, most of the difference is explained by register.* This is a computational demonstration of simulated enculturation, not evidence about listeners.

**Limitations:**
- A single, small flamenco corpus (60 training tracks), with a noisy automatic transcription.
- Semitones: microtonality is lost.
- Long tracks against short melodies.
- Mixed flamenco styles.
- The flamenco validation set has only 3 singers.
- 7 of the 15 singers in the manual test set are in the flamenco training set.
- Bach's register lies outside the range of the cante.
- The register-band analysis is exploratory.

## D16. Final audit of Block D and closure

Nothing is trained or retrained. `src/d_audit_final.py` reads the per-note predictions already saved (`results/d/d8_bach_notes.csv`) and writes `results/d/d10_register_audit.csv` and `d10_seed_stability.csv`. The figures were regenerated with the frozen models, and every results CSV came out byte-for-byte identical.

**1. Register decomposition on Bach (checked):**
- All the figures use the same **7,839 notes**, aligned with the Bach MIDI files.
- **Common support:** the intersection of the training pitches seen after augmentation (−6..+5). Flamenco 47–80 and Western 42–89, both without gaps, so the 47–80 range and the observed set coincide exactly.
- **Outside the support:** 1,047 notes, all higher than G#5.
- **Flamenco core:** percentiles 1–99 of the flamenco training set without augmentation (55–72). **Edge:** 73–80.
- The weighted means of the groups reproduce the overall mean exactly.
- The 77 % in the report was the **signed** share (the group's summed ΔS divided by the total). In absolute values, the share is 45 %.

| Seed 2026 | N | Mean ΔS | Summed ΔS | Signed share | Absolute share |
|---|---|---|---|---|---|
| All Bach | 7,839 | +1.355 | 10,626 | 100 % | 100 % |
| Common support | 6,792 | +0.354 | 2,407 | 23 % | 55 % |
| Outside the support | 1,047 | +7.849 | 8,218 | 77 % | 45 % |
| Flamenco core (55–72) | 3,577 | −0.198 | −710 | −7 % | 25 % |
| Edge (73–80) | 3,215 | +0.970 | 3,117 | 29 % | 31 % |

**2. Stability across seeds (none of them chosen):**

| Seed | Western S on Bach | Flamenco S on Bach | Overall ΔS | Common-support ΔS | Share outside (signed) | Core ΔS |
|---|---|---|---|---|---|---|
| 2026 | 4.008 | 5.363 | +1.36 | +0.35 | 77 % | −0.20 |
| 2027 | 4.008 | 5.837 | +1.83 | +0.64 | 70 % | −0.12 |
| 2028 | 4.096 | 5.814 | +1.72 | +0.59 | 70 % | −0.52 |

- The Western means for 2026 and 2027 coincide by chance (4.0079 against 4.0084). They are different models: 6 different hashes and a per-note correlation of 0.88.
- **The interpretation is stable:** in all three seeds, 70–77 % of the net ΔS comes from the notes outside the support. Adding the edge, the notes above the flamenco core account for more than 100 % of the net ΔS, because ΔS in the core is negative in all three seeds.
- **Qualification:** this holds for the **net** difference (the mean). Note by note there are disagreements of both signs inside the core as well, 25 % of the total |ΔS|. They have not been identified as differences in melodic grammar.

**3. Cross-prediction (checked):**
- In all three seeds, the Western model predicts the Western test set better, and the flamenco model predicts both flamenco test sets better.
- Per sequence, the model trained on the same corpus wins on:
  - the Western test set: 128–131 of 132 melodies;
  - flamenco automatic: 12/12 tracks (8 singers);
  - flamenco manual: 19–20 of 20 recordings (15 singers).
- **Correction on model selection:** neither Bach nor the D test sets were used for anything in D. However, the hidden size (128 against 64) was chosen in C using C's validation loss, and those 143 melodies are D's Western test set. No D weights have seen them, both models share the same size, and the gap between sizes in C was 0.06 bits, against a Western advantage of 0.50 bits in D. This is recorded as a minor contamination of the Western test set, not as a demonstrated bias.

**4. Statistical validity of the interaction (corrected):**
- The unit was the sequence, not the note, and ΔS is a paired difference (both models on the same sequence). That part was sound.
- But the Mann-Whitney p (≈ 10⁻⁸ and 10⁻¹²) does not hold up as a general claim:
  - it treats tracks that share a singer as independent (12 tracks from 8 singers; 20 from 15);
  - it weights short and long sequences equally;
  - above all, it is conditional on two models trained on a single corpus of each kind, so it does not capture variability from training or from corpus sampling, and therefore does not generalise to "Western" versus "flamenco".
- **The p-value is withdrawn**, and the result is reported descriptively: the number of sequences on which the model trained on the same corpus wins, which is the same in all three seeds.

**5. Figures:**
- Titles are descriptive, axes carry units and the values match the audit (seed 2026, bars showing the range over 3 seeds). An x-axis label was added.
- `d_bach_example.png` shows a **register** disagreement: notes above the flamenco core at the start of a piece. Its title was changed to say so explicitly.
- **Recommendation: do not use it in the talk as an example of melodic expectation.** The right-hand panel of `d_matrix_register.png` already makes the point about Bach. No other example was searched for.

**6. Remaining confounds (new experiments would not remove them):**
- The training corpora differ in sequence length: whole tracks of about 280 notes against melodies of about 42.
- They differ in register: the cante sits lower and narrower than the Western corpus.
- The automatic flamenco transcription has many errors: 39–46 % agreement with the manual one on onset and pitch, and more octave leaps.
- The manual test set has unseen recordings, but 7 of its 15 singers are in the flamenco training set.
- Microtonality was already lost when transcribing to semitones.
- The flamenco corpus mixes 10 style families.
- These are two specific corpora (European folk songs and chorales against cante from anthologies), not complete representations of two musical cultures.
- Matching the number of notes does not match all of the statistical experience: number and length of sequences, gradient steps per epoch, variety of keys and styles.
- Neither human enculturation nor EEG from flamenco listeners has been measured.

**7. Defensible final claim:**
*Two identical networks, trained on the same number of notes from a Western corpus (folk songs and chorales) and from an automatically transcribed corpus of flamenco cante, developed corpus-specific predictive advantages: each predicted unseen material from its own corpus better, in all three seeds and also with manual transcriptions. On Bach, most of the net difference in surprise (70–77 %) comes from notes outside the shared pitch range; in the central register of the flamenco corpus, the flamenco model was no more surprised than the Western one. No clear differences in melodic expectation were found.*
- This is simulated enculturation, not evidence about listeners, brains or whole musical cultures.

**Decision:** Block D is closed as an exploratory proof of concept. The next step is preparing the talk (Block E), with no further models.

## D17. Pitch-height control for the pitch-surprise result (fixed before running)

**Question:** does the small gain from pitch surprise (AO+Mp against AO, d = 0.60 with IDyOMpy) survive when the baseline also knows the pitch height of each note?

**Why:** high notes tend to be surprising for the models (the largest IDyOM–IDyOMpy disagreements are high notes, D10) and they may evoke a different response for acoustic reasons. Kern et al. (2022) included regressors for very high and very low notes in their baseline. The B3 baseline only added onsets, by design (one change at a time against Di Liberto et al., 2020).

**Design (same pipeline as B3: nested validation leaving out whole pieces, a single ridge penalty, same lags; `src/run_trf_pitch_height.py`):**
- **H (primary, as in Kern et al., 2022):** two binary impulse regressors at the note onsets: very high notes (pitch above the 90th percentile of all notes of the 10 pieces) and very low notes (below the 10th percentile). Normalised like the other features.
- **P (secondary):** one impulse regressor whose height is the note's MIDI pitch, centred on the mean of all notes.
- Models: AO, AO+Mp, AOH, AOH+Mp, AOP, AOP+Mp, and AOH+M.
- Surprisal sources: IDyOMpy (primary), the original IDyOM (`lisp_m20`) and the augmented GRU (`nn_aug`, seed 2026), each with exactly the same models.
- Effect size dz over the 20 listeners; one-sided Wilcoxon (ΔR > 0). No permutation test.

**Primary comparison:** AOH+Mp against AOH with IDyOMpy, next to AO+Mp against AO.
**Secondary:** the same with P; AOH+M against AOH; and, for the dissociation, whether the augmented GRU still gives a larger pitch gain than IDyOMpy and IDyOM once H is in the baseline (descriptive, per-listener counts).

**Decision rule, fixed in advance:**
- If the pitch gain over AOH stays positive with Wilcoxon p < 0.05, the talk does not change; the result goes on a backup slide.
- If it falls to around zero (p ≥ 0.05), the claim "pitch surprise still adds a small, reliable gain" has to be qualified as possibly reflecting register; Laura decides the wording.
- The dissociation is reported descriptively either way; it is not re-tested as a new claim.

**Results (run on 2026-11-20; `results/d17_pitch_height.csv`):**
- Thresholds over all 7,839 notes: very high = above MIDI 81 (595 notes), very low = below MIDI 65 (749 notes). AO and AO+Mp reproduce B3 exactly.
- Pitch height itself helps a little: AOH against AO, dz = 0.56 (p = 0.016); AOP against AO, dz = 0.87 (p = 0.001).
- **Primary comparison:** the IDyOMpy pitch gain is almost unchanged: dz = 0.58 over AOH (11/20 listeners, p = 0.027), against 0.60 over AO. With the continuous pitch control it is 0.72 (p = 0.002).
- Original IDyOM: 0.67 over AO, 0.59 over AOH, 1.10 over AOP. Augmented GRU: 1.15, 1.06 and 1.28.
- All four measures over AOH: dz = 0.14 (p = 0.29) with IDyOMpy, as over AO (0.10). The net conclusion of B3 does not change.
- Dissociation: over AOH, the augmented GRU still gives a larger pitch gain than IDyOMpy in 19/20 listeners (dz = 1.04) and than the original IDyOM in 14/20 (dz = 0.80; 16/20 over AO).

**Decision (applying the rule above):** the pitch gain stays positive with p < 0.05 for every source and both controls, so the talk does not change. The result goes on a backup slide. Pitch height explains some EEG variance of its own, but not the pitch-surprise effect.

## D18. Interval models and matched sequence lengths (fixed before training)

**Question:** does the corpus-specific crossover of Block D (D15–D16: each model predicts unseen material from its own corpus better) survive when two of the confounds listed in D16.6 are removed?
- **Register:** the network sees only pitch **intervals**, so it cannot know how high or low a note is.
- **Sequence length:** the flamenco tracks (about 300 notes) are cut into sequences with the **same length distribution** as the Western melodies (about 44 notes). This also roughly equalises the number of sequences and of gradient steps per epoch.

**Design: a 2 × 2, where the D14 models are the existing cell.**

| | Whole sequences | Matched lengths |
|---|---|---|
| **Pitch** (augmentation −6..+5, as D14) | D14 models (no retraining) | new |
| **Interval** (no augmentation: transposition does not change intervals) | new | **new (primary)** |

**Data (same split as D14, `results/d/d2_split.json`; same tracks, singers and melodies; the 11 Western near-duplicates excluded as in D14):**
- **Interval stream:** interval_t = pitch_t − pitch_(t−1) in semitones. Vocabulary −30..+30 (61 classes); the largest interval in any set is 25 semitones (2 Bach notes), so nothing is clipped. The first note of each sequence has no interval and is not predicted. The surprisal of an interval equals the surprisal of the pitch given the previous pitch, so bits per note remain comparable between the two models of a cell.
- **Matched lengths:** every flamenco sequence (training, validation, automatic test, manual test, and the 20 recordings in automatic transcription) is cut into consecutive, non-overlapping chunks, with lengths drawn from the lengths of the 419 Western training melodies (seed 2026; one generator per set, sequences in alphabetical order). A final remainder shorter than 8 notes (the shortest Western melody) is joined to the previous chunk. Chunks never cross sets and keep their track's singer. The Western sequences are not changed.
- **Bach** in the matched condition is cut by the same rule (main analysis of that condition); whole pieces are reported as a secondary analysis.

**Model and training:** identical to D14 (GRU, embedding 32, hidden 128, dropout 0.2; Adam 10⁻³, batches of 32, early stopping on each corpus's own validation set with patience 10 and at most 200 epochs; seeds 2026, 2027 and 2028). Only the vocabulary and the input sequences change. No hyperparameter is searched. The models are frozen with SHA-256 before evaluation.

**Evaluation (unit = the original sequence: the chunks of a track are scored separately and their per-note surprisals are pooled back into that track):**
- **Primary (interval × matched):** per sequence, ΔS = S_flamenco − S_western on the Western test set (132 melodies), flamenco automatic (12 tracks) and flamenco manual (20 recordings). Reported, as in D16, as the number of sequences on which the model trained on the same corpus wins, in each seed. No p-value, for the reasons in D16.4.
- **Criterion, fixed now:** the crossover **survives** if, in all three seeds, the same-corpus model wins on more than half of the sequences of each of the three test sets; it **survives clearly** if it wins on at least 80 % of each. If it holds on only some test sets, it **partly survives**; otherwise it **does not survive**.
- **Secondary:** the same counts and mean ΔS for the other new cells and for D14 (re-scored with the same code), to attribute any change to the representation or to length; the 20 manual recordings in their automatic transcription (transcription control, as in D15); Western test set with the near-duplicates.
- **Bach (descriptive, decides nothing):** mean ΔS per note in every cell and seed; for the interval models, ΔS by interval size (the D8 categories).

**Interpretation, fixed now:**
- If the crossover survives with intervals and matched lengths, the corpus-specific expectations are not just register or sequence length: they concern melodic motion. This is a stronger statement of simulated enculturation.
- If it does not survive, the D15 crossover was mostly register and/or length, and the Block D claim is weakened and reported as such.
- Either way it remains simulated enculturation. Transcription quality, microtonality, mixed styles and corpus sampling (D16.6) are not addressed.

**Talk:** the main slides do not change. If the result is finished and audited before 27 November, it may go on a backup slide and into the answer to the question about culture versus corpus differences.

**Code:** `src/d18_intervals.py` (data, training, evaluation) and `tests/test_d18.py`. Output in `results/d18/`.

**Results (run on 2026-11-23; `results/d18/`):**
- **Training:** 18 new GRUs. Interval networks have 72,061 parameters (smaller output layer). The matched-length data are well balanced: 439 flamenco sequences (17,977 intervals) against 419 Western (18,035).
  - Pitch × matched, flamenco: early stopping at epochs 9–15. Each epoch now has about 165 batches (augmented short sequences) instead of about 23, so it converges in fewer epochs.
  - Interval × whole, flamenco: epochs 196–200, at or near the 200-epoch limit (only 2 batches per epoch with 60 whole tracks). These models may be undertrained; this cell is secondary.
  - Interval × matched (primary): epochs 50–60, well inside the limit.
  - The Western interval models are the same in both interval cells (the Western data are not cut; identical weights, checked). Their files differ only in the stored cell label.
- **Check:** re-scoring the D14 models with the new code reproduces D15–D16 exactly (128/132, 12/12, 20/20 with seed 2026; ΔS per sequence +0.50, −0.47, −0.34; Bach +1.36 per note).

**Same-corpus wins per sequence (seeds 2026 / 2027 / 2028) and mean ΔS per sequence (range over seeds):**

| Cell | Western (132) | Flamenco automatic (12) | Flamenco manual (20) |
|---|---|---|---|
| Pitch × whole (D14) | 128 / 131 / 131; +0.48 to +0.50 | 12 / 12 / 12; −0.51 to −0.45 | 20 / 19 / 20; −0.34 to −0.28 |
| Pitch × matched | 128 / 131 / 128; +0.44 to +0.48 | 12 / 12 / 12; −0.53 to −0.51 | 19 / 19 / 19; −0.34 to −0.33 |
| Interval × whole | 125 / 126 / 127; +0.59 to +0.64 | 12 / 12 / 12; −1.72 to −1.62 | 19 / 19 / 20; −0.72 to −0.66 |
| **Interval × matched** | **125 / 126 / 125; +0.55 to +0.57** | **12 / 12 / 12; −1.65 to −1.56** | **20 / 20 / 20; −0.70 to −0.67** |

- **Criterion (primary cell): the crossover survives clearly.** The lowest share over seeds is 0.95 (Western), 1.00 (flamenco automatic) and 1.00 (flamenco manual). The other three cells also survive clearly.
- **Transcription control:** on the same 20 recordings, the flamenco advantage of the interval models is larger with the automatic transcription (−1.19 to −1.21 bits per note) than with the manual one (−0.64 to −0.67). Part of the advantage therefore reflects the style of the automatic transcription, which the flamenco model was trained on; the manual result still holds in 20/20.
- **Bach (descriptive):** with intervals, the extra surprise of Bach for the flamenco model disappears: ΔS per note −0.16 to −0.05 (matched, Bach cut into chunks), −0.04 to +0.08 (matched, whole pieces) and −0.07 to −0.02 (interval × whole), against +1.36 to +1.83 with pitch. This confirms D16: on Bach, the difference between the pitch models was register. By interval size, the flamenco interval model is less surprised by repeated notes (−0.80 to −0.91) and by leaps of a sixth to an octave (−0.79 to −1.46); steps, thirds and fourths/fifths are close to zero.

**Exploratory (not in the plan; `src/d18_explore.py`, `results/d18/d18_explore_intervals.csv`):** is the flamenco advantage just repeated notes, which could come from how the transcriptions segment long, ornamented notes?
- No. Leaving out every repeated note, the same-corpus model still wins on 126–127/132 Western melodies, 12/12 automatic tracks and 19–20/20 manual recordings.
- On the manual test set (seed 2026), about 80 % of the flamenco model's advantage comes from intervals that are not repetitions: steps 58 % and thirds 21 %. On the Western test set, the Western model's advantage comes from steps (39 %), thirds (35 %) and fourths and fifths (22 %).

**Interpretation (applying the rule fixed above):** the crossover survives clearly when the network cannot see register and when sequence lengths are matched. The corpus-specific expectations therefore concern melodic motion, mainly steps and thirds, and not only register or length. It remains simulated enculturation with two specific corpora: transcription quality (partly controlled by the manual test set), microtonality, mixed styles and corpus sampling are not addressed.

**Defensible claim:** *Two identical networks that only see pitch intervals, trained on equal amounts of Western and flamenco melody cut to the same sequence lengths, still predict unseen material from their own corpus better: 125–126 of 132 Western melodies, 12 of 12 flamenco tracks and 20 of 20 hand-transcribed recordings, in all three seeds. The difference lies mainly in steps and thirds. On Bach, without register, the two models no longer differ on average.*

**Talk:** the main slides do not change (as fixed above). Laura decides whether to add a backup slide.

## D19. What a semitone transcription leaves out of the cante (fixed before analysis)

**Question:** how much of the sung pitch of the cante is lost when it is transcribed into semitone notes, which is all that the Block D and D18 models ever see? This turns the "semitones only" limitation (D14, D16.6) into a measurement, and it is a first step towards models that learn from sound.

**Data (no model is trained; descriptive only):**
- The 20 cante2midi recordings: the **manual** note transcriptions (onset, duration, MIDI pitch; the annotator matched the synthesiser to each recording's tuning) and the public **f0 curve of the predominant melody** (MELODIA, Salamon and Gómez, 2012; hop of 128 samples at 44.1 kHz, about 2.9 ms), both from the MTG on Zenodo (records 1322526 and 1322542; downloaded on 2026-11-23).
- Frames with f0 ≤ 0 (no melody) are not used.
- Laura's own copies of the cante100 audio are used **only for listening** (step 4); no audio is processed or published.

**Measures (fixed now):**
1. For every frame inside a transcribed note: deviation in cents from the note's semitone, c = 1200·log₂(f0/440) + 6900 − 100·pitch.
2. Frames with |c| > 600 cents (more than half an octave from the note) are treated as f0 extraction errors (octave jumps, guitar) and excluded; their share is reported.
3. Notes with fewer than 10 valid frames (about 29 ms) are excluded and counted.
4. **Tuning:** each recording's offset τ = the median, over its notes, of each note's median c. All measures use c − τ.
5. Per note:
   - **intonation offset** = median of c − τ;
   - **within-note movement** = the 95th minus the 5th percentile of c − τ, in cents.
6. Reported per recording and pooled over the 20 (median across recordings, and the range):
   - the share of notes whose intonation offset is beyond ±25 cents (closer to a quarter tone than to the semitone) and beyond ±50;
   - the share of notes whose within-note movement exceeds 100 cents (more than a semitone inside what the transcription calls one note) and 200 cents;
   - the share of sung time (valid frames inside notes) more than 50 cents away from the transcribed semitone.
7. **Check:** the cante2midi f0 is compared with the cante100 f0 of the same recording (D1 mapping), to confirm that both curves, and hence Laura's audio files, share the same timeline.

**Expert validation (Laura, by ear):**
- Validation set, fixed by rule: the note with the largest within-note movement in each recording, keeping the 12 largest (12 different recordings); plus 3 notes drawn at random (seed 2026) from the notes with movement between the 40th and 60th percentile, as typical controls. The list gives the audio file and the time of each note, in random order (seed 2026).
- Laura labels each note: **ornament or melisma**, **glide** (portamento), **vibrato**, **transcription error** (the note should have been split or has the wrong pitch) or **f0 error**, with an optional comment.
- The report gives the counts of each label. The figure for the talk uses the validated ornament or melisma with the largest movement (if there is none, the largest movement overall, said so).

**Interpretation, fixed now:** this measures what the note-level models cannot see; it does not show that listeners use it. If a substantial share of notes (say, more than one in ten) contains more than a semitone of movement, or sits more than a quarter tone off the grid, that supports modelling the cante from the pitch curve rather than from notes. If the shares are small, the semitone transcription is a fair summary of this corpus, and the case for audio-based models rests on other arguments (ornament timing, timbre).

**Talk:** if finished and validated before 27 November, one slide may be added before the next-project slide ("What my models cannot hear"). Laura decides.

**Code:** `src/d19_pitch_curves.py`; output in `results/d19/`.

**Results, before validation (run on 2026-11-23; `results/d19/`):**
- **Timeline check (step 7):** for 18 of the 20 recordings, the cante2midi and cante100 f0 curves have the same length and timing (differences ≤ 0.4 s at the end). In 10 they are identical; in 8 the values differ by ±20–30 cents (median difference 0), so the cante100 curve was apparently extracted with different settings, but on the same timeline.
- **Recording 09 (Antonio Mairena, *Me viene persiguiendo*) fails the check:** its cante2midi f0 and manual notes last 244 s, while the cante100 f0, the metadata (1:46) and Laura's audio last 107 s. **It is excluded** from the main results and from the validation list; the results with all 20 are reported as well and barely differ.
- **The f0 is quantised in steps of 10 cents** (MELODIA's resolution). The estimated tunings τ are therefore multiples of about 5 cents (from −50 to +50).
- 5,662 notes in the 19 recordings, 5,329 included (≥ 10 valid frames); 2.8 % of frames treated as extraction errors (0.1–15.6 % per recording).

| Measure (19 recordings) | Pooled | Median over recordings (range) |
|---|---|---|
| Notes whose intonation is beyond ±25 cents of the semitone | 45 % | 44 % (38–61 %) |
| … beyond ±50 cents | 20 % | 19 % (13–31 %) |
| Notes with more than 100 cents of movement inside | 75 % | 76 % (48–96 %) |
| … more than 200 cents | 32 % | 29 % (18–56 %) |
| Median within-note movement | 151 cents | 155 (99–216) |
| Sung time more than 50 cents from the transcribed semitone | 37 % | 37 % (26–52 %) |

**Exploratory (not in the plan): how much of the movement is the transition between notes?** The planned measure uses the whole note, so it includes the glide into and out of each note. On the central 60 % of each note's frames:
- 44 % of notes still move more than 100 cents (11 % more than 200), against 75 % on the whole note;
- for notes of at least 0.5 s (413 notes), 74 % move more than 100 cents in their central part (23 % more than 200).
So about a third of the planned figure is the transition between notes, but a large share of the movement, mostly in long notes, happens inside the note.

**Interpretation (rule fixed above):** well over one note in ten moves by more than a semitone inside the note, and one in five sits more than a quarter tone from its semitone, with or without the note edges. This supports modelling the cante from the pitch curve rather than from semitone notes. **Limitations:** there is no comparison corpus of Western singing analysed in the same way, so these numbers cannot yet be called specific to flamenco; the f0 resolution is 10 cents; very short notes are hard to measure; the extreme notes of the validation list may be extraction or transcription errors, which the listening validation will tell.

**Expert validation (Laura, 2026-11-24) and its consequence:**
- Laura listened to the 15 notes, each with 1 s of context and also with the transcription played as a tuned tone over the recording. **Nothing clashed: in every case the semitone transcription sounded right to her.** She also noted that such short excerpts give little context to judge.
- Looking inside the 15 notes explains why. In several of the "largest movement" notes, the f0 stays 4–6 semitones away from the transcribed pitch for the whole note (items 4, 6, 10: −590, −380 and +490 cents), or jumps by 4–7 semitones halfway through (items 2, 9, 11, 14), while the voice, by ear, does not. **MELODIA is following another source** (most likely the guitar) or a wrong harmonic, with errors smaller than the 600-cent rule could catch. One "typical" note (item 3) also sits about 200 cents off for its whole length.
- **Consequence:** the measures above are contaminated by pitch-tracking errors of a few semitones and must be read as an upper bound, not as a description of the cante. **They are not reported as findings and do not go into the talk.** What D19 does show is methodological: the public MELODIA f0 is not reliable enough on cante with guitar to measure microtonality, and a listening check is what revealed it.
- **Next steps (not before the talk):** separate the voice from the guitar before tracking pitch; use a current pitch tracker on the separated voice; start with the unaccompanied tonás, where there is no guitar; and redesign the listening check (longer context, a clear question, and a blind comparison between the original and the transcription resynthesised).
