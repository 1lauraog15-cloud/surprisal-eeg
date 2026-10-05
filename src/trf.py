"""Temporal Response Function (TRF): modelo directo estímulo -> EEG con ridge.

EEG(t, canal) ≈ Σ_retardo Σ_rasgo  w[retardo, rasgo, canal] · estímulo(t - retardo, rasgo)

Validación sin leakage: los grupos son PIEZAS (las 3 repeticiones de una pieza
van siempre juntas al test). λ se elige con una validación interna que solo usa
las piezas de entrenamiento.

Todo se calcula con estadísticos por trial (X'X, X'Y, y'y) de datos centrados
por trial: así la r de Pearson del test es exacta y cada ajuste tarda
milisegundos, lo que permite hacer muchas permutaciones.
"""
import numpy as np

FS = 64
LAGS_MS = (0, 350)                     # Di Liberto et al. 2020
LAMBDAS = 10.0 ** np.arange(-4, 5)     # relativos a la escala de X'X (ver ridge_weights)


def lag_samples(lags_ms=LAGS_MS, fs=FS):
    return np.arange(int(np.floor(lags_ms[0] * fs / 1000)), int(np.ceil(lags_ms[1] * fs / 1000)) + 1)


def lag_matrix(x, lags):
    """x: [T x F] -> [T x (F·L)]. Columna (f, l) = x[t - lags[l], f]; ceros fuera del trial."""
    T, F = x.shape
    out = np.zeros((T, F, len(lags)), dtype=np.float64)
    for j, lag in enumerate(lags):
        if lag >= 0:
            out[lag:, :, j] = x[:T - lag]
        else:
            out[:lag, :, j] = x[-lag:]
    return out.reshape(T, F * len(lags))


def pearson_r(y, yhat):
    """Correlación de Pearson por columna (canal)."""
    y = y - y.mean(0)
    yhat = yhat - yhat.mean(0)
    den = np.sqrt((y ** 2).sum(0) * (yhat ** 2).sum(0))
    return (y * yhat).sum(0) / np.where(den == 0, np.inf, den)


def trial_stats(X, Y):
    """X: estímulo con retardos [T x P]; Y: EEG [T x C]. Centra y devuelve X'X, X'Y, y'y."""
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    return Xc.T @ Xc, Xc.T @ Yc, (Yc ** 2).sum(0)


class Stats:
    """Estadísticos de todos los trials: XtX [N,P,P], XtY [N,P,C], yy [N,C]; groups = pieza del EEG."""

    def __init__(self, XtX, XtY, yy, groups):
        self.XtX, self.XtY, self.yy = np.asarray(XtX), np.asarray(XtY), np.asarray(yy)
        self.groups = np.asarray(groups)

    @classmethod
    def from_data(cls, stims, eegs, groups, lags):
        s = [trial_stats(lag_matrix(x, lags), y) for x, y in zip(stims, eegs)]
        return cls(*zip(*s), groups)


def stats_by_piece(stims_by_piece, eegs, trial_piece, lags):
    """Como Stats.from_data, pero el estímulo con retardos y su X'X se calculan una vez por
    pieza: todas las repeticiones (y todos los sujetos) comparten el mismo estímulo."""
    Xc = [x - x.mean(0) for x in (lag_matrix(s, lags) for s in stims_by_piece)]
    XtX_p = [x.T @ x for x in Xc]
    XtX, XtY, yy = [], [], []
    for y, p in zip(eegs, trial_piece):
        assert len(y) == len(Xc[p]), "el EEG y el estímulo deben tener la misma longitud"
        yc = y - y.mean(0)
        XtX.append(XtX_p[p])
        XtY.append(Xc[p].T @ yc)
        yy.append((yc ** 2).sum(0))
    return Stats(XtX, XtY, yy, trial_piece)


def ridge_weights(XtX, XtY, lambdas):
    """Pesos [λ, P, C] con una sola descomposición. λ se escala por la media de diag(X'X)."""
    s, V = np.linalg.eigh(XtX)
    VtXtY = V.T @ XtY
    scale = np.trace(XtX) / len(XtX)
    return np.stack([V @ (VtXtY / (s + lam * scale)[:, None]) for lam in lambdas])


def score(stats, W, idx):
    """r de Pearson exacta, media sobre los trials idx: [λ, C] (o [C] si W es [P, C])."""
    W = W[None] if W.ndim == 2 else W                                  # [λ, P, C]
    num = (W[None] * stats.XtY[idx][:, None]).sum(2)                   # w'X'y     [i, λ, C]
    var_pred = (np.matmul(stats.XtX[idx][:, None], W[None]) * W[None]).sum(2)  # w'X'Xw
    r = num / np.sqrt(np.maximum(var_pred, 1e-30) * stats.yy[idx][:, None, :])
    return r.mean(0).squeeze()


def choose_lambda(stats, train_idx, lambdas=LAMBDAS):
    """Validación interna dejando fuera una pieza de entrenamiento cada vez."""
    inner = np.unique(stats.groups[train_idx])
    r = np.zeros((len(inner), len(lambdas)))
    for k, g in enumerate(inner):
        fit = train_idx[stats.groups[train_idx] != g]
        val = train_idx[stats.groups[train_idx] == g]
        W = ridge_weights(stats.XtX[fit].sum(0), stats.XtY[fit].sum(0), lambdas)
        r[k] = np.atleast_2d(score(stats, W, val)).mean(-1)
    return lambdas[int(np.argmax(r.mean(0)))]


def crossval(stats, lambdas=LAMBDAS):
    """Validación cruzada anidada, dejando fuera una pieza (con todas sus repeticiones).

    Devuelve r [piezas x canales] (test), λ elegido por pieza y pesos medios [P x C].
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
    """[P x C] -> [retardos x rasgos x canales]."""
    return W.reshape(n_features, len(lags), -1).transpose(1, 0, 2)


def pair_stats(stims_by_piece, eegs, lags):
    """Estadísticos de TODOS los emparejamientos EEG(trial i) x estímulo(pieza q), para permutaciones.

    Si las longitudes difieren, se recortan ambos al más corto. Devuelve XtX [N,Q,P,P],
    XtY [N,Q,P,C], yy [N,Q,C], con Q = nº de piezas (en el orden de stims_by_piece).
    """
    lagged = [lag_matrix(s, lags) for s in stims_by_piece]
    out = [[trial_stats(X[:min(len(X), len(Y))], Y[:min(len(X), len(Y))]) for X in lagged]
           for Y in eegs]
    return tuple(np.array([[o[k] for o in row] for row in out]) for k in range(3))


def permuted_stats(pairs, trial_piece, mapping, groups):
    """Stats con el EEG de la pieza p emparejado con el estímulo de mapping[p] (índices 0..Q-1)."""
    XtX, XtY, yy = pairs
    q = np.asarray(mapping)[np.asarray(trial_piece)]
    i = np.arange(len(q))
    return Stats(XtX[i, q], XtY[i, q], yy[i, q], groups)


def random_derangement(n, rng):
    """Permutación sin puntos fijos: ninguna pieza se empareja con su propio estímulo."""
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
