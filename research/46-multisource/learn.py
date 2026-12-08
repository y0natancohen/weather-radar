"""Frozen learning rules for normalized five-category ranked probability score."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor

LEVELS = np.arange(4)


def distribution(cdf):
    # Equal-weight least-squares isotonic projection of each four-threshold vector.
    means = {(i, j): np.mean(cdf[:, i:j+1], axis=1)
             for i in LEVELS for j in range(i, 4)}
    ordered = np.column_stack([
        np.maximum.reduce([np.minimum.reduce([means[i, j] for j in range(k, 4)])
                           for i in range(k+1)]) for k in LEVELS])
    return np.diff(np.column_stack([np.zeros(len(cdf)), ordered.clip(0, 1), np.ones(len(cdf))]), axis=1)


def transform(x, fit):
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0
                    for c in x[fit].T])
    missing = ~np.isfinite(x)
    a = np.where(missing, med, x)
    sd = a[fit].std(axis=0)
    a = ((a-med)/np.where(sd > 1e-6, sd, 1)).clip(-6, 6)
    return np.column_stack([a, missing[:, missing[fit].any(0)].astype(float)])


def correct(x, y, reference, fit, target, kind):
    observed = (y[fit, None] <= LEVELS).astype(float)
    ref = reference.cumsum(1)[:, :4].clip(1e-6, 1-1e-6)
    a = transform(x, fit)
    if kind == 'linear':
        a = np.column_stack([np.ones(len(a)), a])
        design, offset = a[fit], logit(ref[fit])

        def objective(flat):
            b = flat.reshape(-1, 4)
            c = expit(offset+design@b)
            error = c-observed
            loss = np.mean(error**2) + .002*np.sum(b**2)
            gradient = design.T@(error*c*(1-c))/(2*len(c)) + .004*b
            return loss, gradient.ravel()

        result = minimize(objective, np.zeros(a.shape[1]*4), jac=True, method='L-BFGS-B',
                          options=dict(maxiter=250, ftol=1e-11))
        if not result.success:
            raise RuntimeError(result.message)
        return distribution(expit(logit(ref[target])+a[target]@result.x.reshape(-1, 4)))
    if kind != 'tree':
        raise ValueError(kind)
    adjust = []
    for k in LEVELS:
        tree = HistGradientBoostingRegressor(max_iter=48, max_leaf_nodes=4,
                    learning_rate=.05, min_samples_leaf=60, l2_regularization=5.,
                    early_stopping=False, random_state=46)
        tree.fit(a[fit], observed[:, k]-ref[fit, k])
        adjust.append(tree.predict(a[target]))
    return distribution(ref[target]+np.column_stack(adjust))


def losses(p, y):
    if not np.isfinite(p).all() or np.any(p < -1e-10) or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid class probabilities")
    return np.mean((p.cumsum(1)[:, :4]-(y[:, None] <= LEVELS))**2, axis=1)
