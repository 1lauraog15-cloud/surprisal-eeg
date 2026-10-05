"""Temporal Response Function (TRF): modelo directo estímulo -> EEG con ridge.

EEG(t, canal) ≈ Σ_retardo Σ_rasgo  w[retardo, rasgo, canal] · estímulo(t - retardo, rasgo)

Validación sin leakage: los grupos son PIEZAS (las 3 repeticiones de una pieza
van siempre juntas al test). λ se elige con una validación interna que solo usa
las piezas de entrenamiento.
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


class TRFData:
    """Precalcula X'X y X'Y por trial; así cada pliegue solo suma matrices pequeñas."""

    def __init__(self, stims, eegs, groups, lags):
        self.X = [lag_matrix(s - s.mean(0), lags) for s in stims]    # centrar = intercepto por trial
        self.Y = [e - e.mean(0) for e in eegs]
        self.groups = np.asarray(groups)
        self.lags = lags
        self.XtX = np.stack([x.T @ x for x in self.X])
        self.XtY = np.stack([x.T @ y for x, y in zip(self.X, self.Y)])

    def sums(self, idx):
        return self.XtX[idx].sum(0), self.XtY[idx].sum(0)


def ridge_weights(XtX, XtY, lambdas):
    """Pesos para cada λ usando una sola descomposición. λ se escala por la media de diag(X'X)."""
    s, V = np.linalg.eigh(XtX)
    VtXtY = V.T @ XtY
    scale = np.trace(XtX) / len(XtX)
    return [V @ (VtXtY / (s + lam * scale)[:, None]) for lam in lambdas]


def score(data, W, idx):
    """r medio (sobre los trials idx) por canal."""
    return np.mean([pearson_r(data.Y[i], data.X[i] @ W) for i in idx], axis=0)


def choose_lambda(data, train_idx, lambdas=LAMBDAS):
    """Validación interna dejando fuera una pieza de entrenamiento cada vez."""
    inner_groups = np.unique(data.groups[train_idx])
    r = np.zeros((len(inner_groups), len(lambdas)))
    for g_i, g in enumerate(inner_groups):
        fit = train_idx[data.groups[train_idx] != g]
        val = train_idx[data.groups[train_idx] == g]
        for l_i, W in enumerate(ridge_weights(*data.sums(fit), lambdas)):
            r[g_i, l_i] = score(data, W, val).mean()
    return lambdas[int(np.argmax(r.mean(0)))]


def crossval(stims, eegs, groups, lags=None, lambdas=LAMBDAS):
    """Validación cruzada anidada, dejando fuera una pieza (con todas sus repeticiones).

    stims: lista de [T_i x F]; eegs: lista de [T_i x canales]; groups: pieza de cada trial.
    Devuelve r [piezas x canales] (test), λ elegido por pieza y pesos medios [retardos x F x canales].
    """
    lags = lag_samples() if lags is None else lags
    data = TRFData(stims, eegs, groups, lags)
    all_idx = np.arange(len(eegs))
    test_groups = np.unique(data.groups)
    r, chosen, weights = [], [], []
    for g in test_groups:
        train = all_idx[data.groups != g]
        test = all_idx[data.groups == g]
        lam = choose_lambda(data, train, lambdas)
        W = ridge_weights(*data.sums(train), [lam])[0]
        r.append(score(data, W, test))
        chosen.append(lam)
        weights.append(W)
    F = stims[0].shape[1]
    W_mean = np.mean(weights, 0).reshape(F, len(lags), -1).transpose(1, 0, 2)
    return np.array(r), np.array(chosen), W_mean
