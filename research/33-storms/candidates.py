"""Fixed, partially pooled five-class challengers for the +15-minute replay."""
import numpy as np


def _inputs(X, q, shares):
    X = np.asarray(X, dtype=float)
    q = np.asarray(q, dtype=float)
    shares = np.asarray(shares, dtype=float)
    if X.shape != (len(q), 7) or q.ndim != 1 or not np.isfinite(X).all():
        raise ValueError("Expected seven finite issue-time inputs per row")
    if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
        raise ValueError("Invalid wet probability")
    if shares.shape != (4,) or np.any(shares <= 0) or not np.isclose(shares.sum(), 1):
        raise ValueError("Invalid conditional wet shares")
    growth, live, max5, rain15, rain60, age, missing = X.T
    if np.any(X[:, :6] < 0) or np.any(~np.isin(missing, [0, 1])):
        raise ValueError("Invalid radar or gauge features")
    radar = np.column_stack([np.sqrt(growth), np.sqrt(max5) - np.sqrt(growth),
                             np.sqrt(growth) - np.sqrt(live)])
    gauge = np.column_stack([np.log1p(rain15), np.log1p(np.maximum(rain60-rain15, 0)),
                             np.exp(-age/15)])
    return radar, gauge, missing.astype(bool), q, shares


def _logit(p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p) - np.log1p(-p)


def _expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def _fit_offset(x, outcome, w, prior, missing=None):
    w = np.array(w, dtype=float, copy=True)
    if missing is not None:
        w[missing] = 0
    if np.count_nonzero(w) < 2:
        return dict(center=[0.]*x.shape[1], scale=[1.]*x.shape[1], beta=[0.]*x.shape[1])
    w /= w.sum()
    center = w @ x
    scale = np.sqrt(np.maximum(w @ ((x-center)**2), 1e-4))
    z = np.clip((x-center)/scale, -4, 4)
    beta = np.zeros(x.shape[1])
    offset = _logit(prior)
    # Scale the penalty to event frequency so rare wet minutes still influence the occurrence model.
    ridge = .20 * max(.002, np.sum(w * prior * (1-prior)))
    for _ in range(24):
        p = _expit(offset + z @ beta)
        gradient = z.T @ (w*(p-outcome)) + ridge*beta
        curvature = z.T @ ((w*p*(1-p))[:,None]*z) + ridge*np.eye(len(beta))
        step = np.linalg.solve(curvature, gradient)
        step /= max(1., np.max(np.abs(step)))
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return dict(center=center.tolist(), scale=scale.tolist(), beta=beta.tolist())


def _adjust(model, x, p, missing=None):
    z = np.clip((x-model['center'])/model['scale'], -4, 4)
    delta = np.clip(z @ model['beta'], -2, 2)
    if missing is not None:
        delta[missing] = 0
    result = _expit(_logit(p) + delta)
    return np.where(delta == 0, p, result)


def _splits(shares):
    low, high = shares[:2].sum(), shares[2:].sum()
    return (shares[0]/low, high, shares[3]/high)


def fit(X, y, q, w, shares):
    """Fit anchored conditional logits. All centering and coefficients use training rows only."""
    radar, gauge, missing, q, shares = _inputs(X, q, shares)
    y, w = np.asarray(y), np.asarray(w, dtype=float)
    if y.shape != q.shape or w.shape != q.shape or not np.all(np.isin(y, np.arange(5))):
        raise ValueError("Invalid training labels or weight dimensions")
    if np.any(~np.isfinite(w)) or np.any(w <= 0) or not len(w):
        raise ValueError("Weights must be finite and positive")
    low = (y == 1) | (y == 2)
    masks = (low, y > 0, y >= 3)
    outcomes = (y == 1, y >= 3, y == 4)
    model = {"shares": shares.tolist()}
    for name, x, gaps in (("radar", radar, None), ("gauge", gauge, missing)):
        model[name] = [
            _fit_offset(x[mask],outcome[mask],w[mask],prior,
                        None if gaps is None else gaps[mask])
            for mask, outcome, prior in zip(masks, outcomes, _splits(shares), strict=True)
        ]
    model["occurrence"] = _fit_offset(gauge, y>0, w, q, missing)
    return model


def _wet_distribution(pair, high, heavy):
    return np.column_stack([(1-high)*pair, (1-high)*(1-pair),
                            high*(1-heavy), high*heavy])


def _full(wet, conditional):
    return np.column_stack([1-wet, wet[:,None]*conditional])


def predict(fitted, X, q, shares):
    radar, gauge, missing, q, shares = _inputs(X, q, shares)
    if not np.allclose(fitted['shares'], shares):
        raise ValueError("The prediction reference differs from the fitted reference")
    priors = _splits(shares)
    constant = np.broadcast_to(shares, (len(q),4))
    candidates = {}
    wet = .65*q + .35*_adjust(fitted["occurrence"],gauge,q,missing)
    candidates["gauge_occurrence"] = _full(wet,constant)
    for name, x, gaps in (("radar", radar, None), ("gauge", gauge, missing)):
        pair, high, heavy = [_adjust(m,x,p,gaps) for m,p in zip(fitted[name],priors,strict=True)]
        full = _wet_distribution(pair,high,heavy)
        conditional = .65*constant + .35*full
        candidates[name+"_intensity"] = _full(q,conditional)
        paired = constant.copy()
        paired[:,:2] = shares[:2].sum()*np.column_stack((pair,1-pair))
        candidates[name+"_light_split"] = _full(q,.65*constant + .35*paired)
        if name == "gauge":
            candidates["gauge_occurrence_and_intensity"] = _full(wet,conditional)
    return candidates
