# Dataset: DiliBach EEG (Di Liberto et al. 2020)

- **Source:** Dryad, doi:10.5061/dryad.g1jwstqmh. Paper: *eLife* 9:e51784, doi:10.7554/eLife.51784.
- **Licence:** CC0-1.0 (public domain), according to the Dryad record. The README does not mention a licence.
- **README:** `data/raw/readme_DiliBach_EEG.txt`. Its SHA-256 matches the one Dryad publishes.

## Summary (from the README; ✓ = checked in the files themselves)
| | |
|---|---|
| Participants | 20. Subjects 1–10 are non-musicians and 11–20 are expert pianists. The paper adds: 10 men, aged 23 to 42 |
| Channels | 64 on the scalp + 2 mastoids (65 = left, 66 = right), in `eeg.extChan{1}.data` |
| Sampling rate | EEG at 512 Hz. Stimulus vectors at 64 Hz |
| Trials | 30 per subject (10 pieces × 3 repetitions, about 150 s each). The trial order is the same for every subject, plus a variable with the actual presentation order |
| Padding | The stimulus starts at sample `paddingStartSample + 1` (= 513) of the EEG; there is padding at the end as well |
| Format | MATLAB `.mat` files in CND format: `dataStim.mat` + `dataSub1..20.mat` |
| Stimuli | 10 monophonic MIDI files (Bach partitas for violin and for flute), synthesised with a piano sound |

## Discrepancies and gaps (to be settled when opening the .mat files)
1. **Version:** the README in the archive says *Version 1.1 (9 June 2021)*; the Dryad web page says *1.2 (24 June 2021)*.
2. ✓ **Layout of `stim`:** the README was out of date and the web page is right. `stim.data` is a 3 × 30 cell array (feature × trial). The features (`stim.names`) are the envelope, note onsets, and onsets × pitch. `stim.stimIdxs` = piece 1–10 of each trial; `stim.repIdxs` = repetition 1–3. Trials are ordered as pieces 1–10 in repetition 1, then in repetition 2, then in repetition 3. `stim.fs` = 64.
3. "*speech envelope*" is text left over from a template: here it is the envelope of the music audio.
4. The familiarity ratings are marked "(TODO)" and are **not included** in the dataset.
5. The README does not name the variable holding the presentation order, and it is not in `dataStim.mat`, so it has to be looked for in `dataSubN.mat`.
6. The paper's intracranial data (ECoG) are **not** part of this dataset.
7. 2 of the 10 MIDI files shipped with IDyOMpy (`audio2`, `audio9`) differ from the Dryad ones. See `decisions.md`, D2.
