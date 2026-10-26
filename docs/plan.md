# Work plan

The plan is counted in **tasks and hours, not dates**, because work happens in irregular bursts.
Hours are **estimates**, not measurements. Tasks marked ⚠️ could take longer, with the reason
given next to them. ✓ = done.

## Preparation (done)
- Data downloaded and checked; dataset summary in `docs/data.md`.
- IDyOMpy training corpus chosen (D1) and the Dryad MIDI files used as stimuli (D2).
- Environments `idyompy` and `surprisal`; local git repository.
- EEG preprocessing (`src/preprocess.py`).

## Block A: EEG and baseline TRF (about 9–13 h)
| # | Task | Hours | Depends on |
|---|---|---|---|
| A1 | ✓ Preprocess the 20 subjects (0–1 channels interpolated per trial on average; `Iz` the most frequent). Mastoids checked: normal in all 20 (D6) | 0.5 | none |
| A2 | ✓ Align the MIDI files with the notes in `dataStim.mat`: 7,832 of 7,839 notes matched, error under 1 sample (D3) | 2–4 | none |
| A3 | ✓ TRF module (`src/trf.py`) with simulation tests (`tests/test_trf.py`): it recovers the kernel (r = 0.998) and gives r ≈ 0 on noise. Trial run on sub01 (onsets): r = 0.09, fronto-central maximum | 3–4 | none |
| A4 | ✓ Baseline TRF (`src/run_trf_baseline.py`, 100 permutations): median r = 0.073 for onsets, 0.077 for the envelope, 0.082 for both; 19/20 subjects above chance (not sub02) | 2–3 | A1, A3 |
| A5 | ✓ Figures (`notebooks/a5_figures.ipynb` → `results/figures/`): r by subject, differences, topographies, onsets TRF | 1.5 | A4 |

## Block B: surprisal with IDyOMpy (about 10–14 h, plus 4–8 h for the comparison with Lisp)
| # | Task | Hours | Depends on |
|---|---|---|---|
| B1 | ✓ IDyOMpy (`src/run_idyompy.sh`): 2 corpora × {pitch, length}, `-m 20`; 1.5–3 min per run; one IC and one entropy value per note (D4, D5). Other context lengths: B7 | 2–3 | none |
| B2 | ✓ Per-note surprisal and entropy turned into 64 Hz impulses locked to the experiment's onsets (D7) | 2 | A2, B1 |
| B3 | ✓ TRF of AO vs. AO+M with 100 permutations (`src/run_trf_surprisal.py`): ΔR ≈ 0 (p = 0.35), but real > shuffled (p = 0.01); pitch helps, onset timing hurts (D8) | 3 | A4, B2 |
| B4 | ✓ Replication of the paper's design (`src/run_trf_cv_scheme.py`): d = 1.64 as in the paper, but the onsets account for it; validating by trial inflates the effect (D8) | 1–2 | B3 |
| B5 | ✓ Original IDyOM (Lisp) against IDyOMpy (`src/run_b5.sh`): they differ note by note (r ≈ 0.6), but the EEG conclusion holds (result B, D10) | 4–8 | B1 |
| B6 | ✓ Figures for B3/B4 (`notebooks/b6_figures.ipynb` → `results/figures/`): onsets against surprisal, shuffled control, pitch against rhythm, surprisal TRF | 1.5 | B4 |
| B7 | ✓ IDyOMpy context length (`-m` 5, 10, 20): longer context predicts the music better but not the EEG; pitch is stable (D9) | 1 | B3 |

## Block C: a small neural model (about 9–13 h)
| # | Task | Hours | Depends on |
|---|---|---|---|
| C1 | ✓ PyTorch 2.14.1 (conda-forge) and the corpora as sequences (`src/nn_data.py`); check of IDyOMpy's augmentation (D11) | 2–3 | none |
| C2 | ✓ 24 GRUs trained and frozen by validation; on Bach they do not beat IDyOM (result D), only the LTM-only models (D12) | 4–6 | C1 |
| C3 | ✓ EEG: pitch surprisal from the augmented GRU explains the EEG better than IDyOM/IDyOMpy (robust across seeds); rhythm hurts; music and EEG dissociate (D12) | 2–3 | B3, C2 |
| C3b | ✓ Robustness audit of the pitch result (`src/audit_c3.py`): stable when pieces or subjects are left out; rhythm unstable (D13) | 1 | C3 |

## Block D: flamenco extension, a small proof of concept of simulated enculturation
*Pitch only, and only Block C's GRU. This is not evidence about humans: there are no flamenco listeners and no EEG in this block.*
| # | Task | Hours | Depends on |
|---|---|---|---|
| D1 | ✓ Audit of cante100 and cante2midi (`src/d_audit.py`): all 20 cante2midi recordings are in cante100, so they are used for testing only | 1–2 | none |
| D2 | ✓ Flamenco split by singer and a Western corpus matched in number of notes (`src/d_split.py`, D14) | 1–2 | D1 |
| D3 | ✓ Western GRU and flamenco GRU, same procedure as Block C, frozen (`src/d_train.py`) | 1 | C, D2 |
| D4 | ✓ Prediction matrix, ΔS on Bach against register and interval, examples and figures (`src/d_evaluate.py`): each model predicts its own corpus better; on Bach the difference is mostly about register (D15) | 2–3 | D3 |
| D5 | ✓ Final audit (`src/d_audit_final.py`): register figures verified and stable over 3 seeds; the interaction p-value withdrawn; Block D closed as exploratory (D16) | 1 | D4 |

## Block E: communication (about 10–14 h)
| # | Task | Hours | Depends on |
|---|---|---|---|
| E1 | README written as a short paper (methods, results, limitations) | 4–6 | B4, C3 |
| E2 | Slides | 4–6 | E1 |
| E3 | Rehearsal and adjustments | 2 | E2 |

## Totals
- **Core (A + B without B5 + C + E):** about 39–54 h.
- **With the flamenco extension (D):** about 47–66 h, close to the budget of roughly 60 h, with no slack.
- **If something has to go:** B5 first. D is already cut down to a proof of concept (pitch only, GRU only).

## Suggested order
A → B → C → D → E. Within a block, tasks with no dependencies can be brought forward.
The risk lies in the ⚠️ tasks, not in the hours.
