"""Pruebas de src/trf.py con datos simulados.   Uso: python tests/test_trf.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import trf  # noqa: E402

rng = np.random.default_rng(0)
FS, N_PIECES, N_REPS, N_CH = 64, 10, 3, 8
LAGS = trf.lag_samples()


def simulate(signal_gain):
    """Onsets aleatorios por pieza (iguales en sus 3 repeticiones) y EEG = onsets * kernel + ruido."""
    t = LAGS / FS
    kernel = np.exp(-((t - 0.1) / 0.03) ** 2) - 0.6 * np.exp(-((t - 0.2) / 0.04) ** 2)  # N1-P2 aprox.
    gains = np.linspace(0.2, 1.0, N_CH)
    pieces, stims, eegs, groups = [], [], [], []
    for p in range(N_PIECES):
        T = FS * rng.integers(50, 70)                                     # longitudes distintas
        onsets = (rng.random(T) < 4 / FS).astype(float)[:, None]          # ~4 notas/s
        pieces.append(onsets)
        for _ in range(N_REPS):
            clean = np.convolve(onsets[:, 0], kernel)[:T, None] * gains
            eegs.append(signal_gain * clean + rng.standard_normal((T, N_CH)))
            stims.append(onsets)
            groups.append(p)
    return pieces, stims, eegs, groups, kernel


def test_lag_matrix():
    x = np.arange(1, 6, dtype=float)[:, None]
    m = trf.lag_matrix(x, np.array([0, 1, 2]))
    assert np.array_equal(m[:, 1], [0, 1, 2, 3, 4]) and np.array_equal(m[:, 2], [0, 0, 1, 2, 3])


def test_score_is_exact():
    _, stims, eegs, groups, _ = simulate(signal_gain=0.5)
    stats = trf.Stats.from_data(stims, eegs, groups, LAGS)
    W = rng.standard_normal((len(LAGS), N_CH))
    direct = np.mean([trf.pearson_r(eegs[i], trf.lag_matrix(stims[i], LAGS) @ W) for i in range(3)], 0)
    assert np.allclose(trf.score(stats, W, np.arange(3)), direct)


def test_recovers_kernel():
    _, stims, eegs, groups, kernel = simulate(signal_gain=0.5)
    r, _, W = trf.crossval(trf.Stats.from_data(stims, eegs, groups, LAGS))
    shape_r = np.corrcoef(W[:, -1], kernel)[0, 1]
    print(f"  señal: r de test medio = {r.mean():.3f}; forma del kernel recuperada r = {shape_r:.3f}")
    assert r.mean() > 0.05 and shape_r > 0.9


def test_null_is_zero():
    _, stims, eegs, groups, _ = simulate(signal_gain=0.0)
    r, _, _ = trf.crossval(trf.Stats.from_data(stims, eegs, groups, LAGS))
    print(f"  ruido puro: r de test medio = {r.mean():+.4f}")
    assert abs(r.mean()) < 0.01


def test_permutation_breaks_signal():
    pieces, _, eegs, groups, _ = simulate(signal_gain=0.5)
    pairs = trf.pair_stats(pieces, eegs, LAGS)
    real = trf.crossval(trf.permuted_stats(pairs, groups, np.arange(N_PIECES), groups))[0].mean()
    null = [trf.crossval(trf.permuted_stats(pairs, groups, trf.random_derangement(N_PIECES, rng),
                                            groups))[0].mean() for _ in range(20)]
    print(f"  permutación: real = {real:.3f}; nulo = {np.mean(null):+.4f} ± {np.std(null):.4f}")
    assert real > 0.05 and abs(np.mean(null)) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("OK")
