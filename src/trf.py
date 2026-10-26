"""Temporal response function (TRF): forward stimulus -> EEG model fitted with ridge regression.

EEG(t, channel) ≈ Σ_lag Σ_feature  w[lag, feature, channel] · stimulus(t - lag, feature)

Leakage-free validation: the groups are PIECES (the 3 repetitions of a piece always go to the
test set together). λ is chosen by an inner validation that only uses the training pieces.

Everything is computed from per-trial statistics (X'X, X'Y, y'y) of trial-centred data, so the
test Pearson r is exact and each fit takes milliseconds, which makes many permutations possible.
"""
import numpy as np

FS = 64
LAGS_MS = (0, 350)                     # Di Liberto et al. 2020
LAMBDAS = 10.0 ** np.arange(-4, 5)     # relative to the scale of X'X (see ridge_weights)


def lag_samples(lags_ms=LAGS_MS, fs=FS):
    return np.arange(int(np.floor(lags_ms[0] * fs / 1000)), int(np.ceil(lags_ms[1] * fs / 1000)) + 1)


def lag_matrix(x, lags):
    """x: [T x F] -> [T x (F·L)]. Column (f, l) = x[t - lags[l], f]; zeros outside the trial."""
    T, F = x.shape
    out = np.zeros((T, F, len(lags)), dtype=np.float64)
    for j, lag in enumerate(lags):
        if lag >= 0:
            out[lag:, :, j] = x[:T - lag]
        else:
            out[:lag, :, j] = x[-lag:]
    return out.reshape(T, F * len(lags))


def pearson_r(y, yhat):
    """Pearson correlation per column (channel)."""
    y = y - y.mean(0)
    yhat = yhat - yhat.mean(0)
    den = np.sqrt((y ** 2).sum(0) * (yhat ** 2).sum(0))
    return (y * yhat).sum(0) / np.where(den == 0, np.inf, den)


def trial_stats(X, Y):
    """X: lagged stimulus [T x P]; Y: EEG [T x C]. Centres both and returns X'X, X'Y, y'y."""
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    return Xc.T @ Xc, Xc.T @ Yc, (Yc ** 2).sum(0)


class Stats:
    """Statistics for all trials: XtX [N,P,P], XtY [N,P,C], yy [N,C]; groups = piece of each EEG trial."""

    def __init__(self, XtX, XtY, yy, groups):
        self.XtX, self.XtY, self.yy = np.asarray(XtX), np.asarray(XtY), np.asarray(yy)
        self.groups = np.asarray(groups)

    @classmethod
    def from_data(cls, stims, eegs, groups, lags):
        s = [trial_stats(lag_matrix(x, lags), y) for x, y in zip(stims, eegs)]
        return cls(*zip(*s), groups)


def stats_by_piece(stims_by_piece, eegs, trial_piece, lags):
    """Like Stats.from_data, but the lagged stimulus and its X'X are computed once per piece:
    all repetitions (and all subjects) share the same stimulus."""
    Xc = [x - x.mean(0) for x in (lag_matrix(s, lags) for s in stims_by_piece)]
    XtX_p = [x.T @ x for x in Xc]
    XtX, XtY, yy = [], [], []
    for y, p in zip(eegs, trial_piece):
        assert len(y) == len(Xc[p]), "the EEG and the stimulus must have the same length"
        yc = y - y.mean(0)
        XtX.append(XtX_p[p])
        XtY.append(Xc[p].T @ yc)
        yy.append((yc ** 2).sum(0))
    return Stats(XtX, XtY, yy, trial_piece)


def ridge_weights(XtX, XtY, lambdas):
    """Weights [λ, P, C] from a single eigendecomposition. λ is scaled by the mean of diag(X'X)."""
    s, V = np.linalg.eigh(XtX)
    VtXtY = V.T @ XtY
    scale = np.trace(XtX) / len(XtX)
    return np.stack([V @ (VtXtY / (s + lam * scale)[:, None]) for lam in lambdas])


def score(stats, W, idx):
    """Exact Pearson r, averaged over trials idx: [λ, C] (or [C] if W is [P, C])."""
    W = W[None] if W.ndim == 2 else W                                  # [λ, P, C]
    num = (W[None] * stats.XtY[idx][:, None]).sum(2)                   # w'X'y     [i, λ, C]
    var_pred = (np.matmul(stats.XtX[idx][:, None], W[None]) * W[None]).sum(2)  # w'X'Xw
    r = num / np.sqrt(np.maximum(var_pred, 1e-30) * stats.yy[idx][:, None, :])
    return r.mean(0).squeeze()


def choose_lambda(stats, train_idx, lambdas=LAMBDAS):
    """Inner validation leaving out one training piece at a time."""
    inner = np.unique(stats.groups[train_idx])
    r = np.zeros((len(inner), len(lambdas)))
    for k, g in enumerate(inner):
        fit = train_idx[stats.groups[train_idx] != g]
        val = train_idx[stats.groups[train_idx] == g]
        W = ridge_weights(stats.XtX[fit].sum(0), stats.XtY[fit].sum(0), lambdas)
        r[k] = np.atleast_2d(score(stats, W, val)).mean(-1)
    return lambdas[int(np.argmax(r.mean(0)))]


def crossval(stats, lambdas=LAMBDAS):
    """Nested cross-validation leaving out one piece (with all its repetitions).

    Returns r [pieces x channels] (test), the λ chosen for each piece and the mean weights [P x C].
    """
    all_idx = np.arange(len(stats.groups))
    r, chosen, weights = [], [], []
    for g in np.unique(stats.groups):
        train, test = all_idx[stats.groups != g], all_idx[stats.groups == g]
        lam = choose_lambda(stats, train, lambdas)
        W = ridge_weights(stats.XtX[train].sum(0), stats.XtY[train].sum(0), [lam])[0]
        r.append(score(stats, W, test))
        chosen.append(lam)
        weights.append(W)
    return np.array(r), np.array(chosen), np.mean(weights, 0)


def weights_by_lag(W, n_features, lags):
    """[P x C] -> [lags x features x channels]."""
    return W.reshape(n_features, len(lags), -1).transpose(1, 0, 2)


def pair_stats(stims_by_piece, eegs, lags):
    """Statistics for ALL pairings EEG(trial i) x stimulus(piece q), for permutation tests.

    If the lengths differ, both are cut to the shorter one. Returns XtX [N,Q,P,P], XtY [N,Q,P,C]
    and yy [N,Q,C], with Q = number of pieces (in the order of stims_by_piece).
    """
    lagged = [lag_matrix(s, lags) for s in stims_by_piece]
    out = [[trial_stats(X[:min(len(X), len(Y))], Y[:min(len(X), len(Y))]) for X in lagged]
           for Y in eegs]
    return tuple(np.array([[o[k] for o in row] for row in out]) for k in range(3))


def permuted_stats(pairs, trial_piece, mapping, groups):
    """Stats with the EEG of piece p paired with the stimulus of piece mapping[p] (indices 0..Q-1)."""
    XtX, XtY, yy = pairs
    q = np.asarray(mapping)[np.asarray(trial_piece)]
    i = np.arange(len(q))
    return Stats(XtX[i, q], XtY[i, q], yy[i, q], groups)


def random_derangement(n, rng):
    """Permutation without fixed points: no piece is paired with its own stimulus."""
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
