"""Quality check of the mastoid electrodes (the reference for every channel).

If a mastoid has poor contact, its noise spreads to all 64 channels after re-referencing.
For each subject and trial, with the same 1-8 Hz filter as the preprocessing:
- ratio_L / ratio_R: standard deviation of each mastoid divided by the median standard
  deviation of the scalp channels (before re-referencing).
- corr_LR: correlation between the two mastoids (they are close, so it should be high).
A trial is flagged if either ratio is above 3 or corr_LR is below 0.5 (our thresholds, not the paper's).

Usage:  python src/qc_mastoids.py
Output: results/qc_mastoids.csv
"""
import numpy as np
import pandas as pd

import preprocess as pp

RATIO_MAX, CORR_MIN = 3.0, 0.5


def main():
    rows = []
    for s in range(1, 21):
        eeg = pp.load_mat(pp.CND / f"dataSub{s}.mat")["eeg"]
        for tr in range(len(eeg.data)):
            x = np.hstack([eeg.data[tr], eeg.extChan.data[tr]]).astype(np.float64) * pp.UV_PER_UNIT
            x = pp.bandpass(x - x.mean(0))
            pad = eeg.paddingStartSample
            x = x[pad:len(x) - pad]                       # without the padding
            sd = x.std(0)
            scalp = np.median(sd[:64])
            rows.append(dict(subject=s, trial=tr, ratio_L=sd[64] / scalp, ratio_R=sd[65] / scalp,
                             corr_LR=np.corrcoef(x[:, 64], x[:, 65])[0, 1]))
        print(f"sub{s:02d} done", flush=True)

    df = pd.DataFrame(rows)
    df["flag"] = (df[["ratio_L", "ratio_R"]].max(1) > RATIO_MAX) | (df.corr_LR < CORR_MIN)
    df.to_csv(pp.ROOT / "results" / "qc_mastoids.csv", index=False, float_format="%.3f")
    summary = df.groupby("subject").agg(ratio_L=("ratio_L", "median"), ratio_R=("ratio_R", "median"),
                                        corr_LR=("corr_LR", "median"), trials_flag=("flag", "sum"))
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
