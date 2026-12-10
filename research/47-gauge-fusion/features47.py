"""Create pooled training examples with physical-station exclusions applied before feature aggregation."""

import warnings

import numpy as np
from panel import CACHE, CLOCK, N, aligned_sum, blank, index, minute

LEADS = (15, 30, 60)
CORE = ("coast", "kfar", "dagan", "ashdod", "hadera")
BLOCKS = {
    "train": [("2025-01-01", "2025-04-01"), ("2025-11-01", "2026-01-01")],
    "select": [("2026-02-01", "2026-03-01")],
    "test": [("2026-11-23", "2026-12-07")],
    "spring": [("2026-03-07", "2026-04-01")],
    "city": [("2026-12-07", "2026-12-10")],
}


def reduction(v, op):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return op(v, axis=1)


class Network:
    def __init__(self, data=None, first_minute=CLOCK[0]):
        if data is None:
            with np.load(CACHE / "panel.npz") as archive:
                data = {k: archive[k] for k in archive.files}
        self.data = d = data
        self.first_minute = first_minute
        length = len(d["rain"])
        self.sites = list(d["names"])
        self.labels = {}
        self.history = blank((length, len(self.sites), 4))
        for j, step in enumerate(d["steps"]):
            a = d["rain"][:, j]
            for width in (10, 15):
                if width % step == 0:
                    self.labels[j, width] = aligned_sum(a, step, width)
            for col, width in enumerate((int(step), 30, 60, 120)):
                amount = aligned_sum(a, step, width)
                if j == 0 and width >= 30:
                    coarse = aligned_sum(d["coarse_coast"], 10, width)
                    amount = np.where(np.isfinite(amount), amount, coarse)
                # Each source has its own clock. Permit normal interval jitter only.
                last = np.where(np.isfinite(amount), np.arange(length), -length)
                last = np.maximum.accumulate(last)
                ok = np.arange(length) - last < step // 5
                self.history[ok, j, col] = amount[last[ok]] * (60 / width)

    def rows(self, split, site, lead, width):
        lab = self.labels.get((site, width))
        if lab is None:
            return np.empty(0, int), np.empty(0, int)
        ids = np.concatenate(
            [
                np.arange(index(minute(lo)) + 42, index(minute(hi)) - (lead + 5) // 5)
                for lo, hi in BLOCKS[split]
            ]
        )
        rain = lab[ids + (lead + 5) // 5]
        ok = np.isfinite(rain)
        return ids[ok], (rain[ok] > 0).astype(int)

    def features(self, ids, site, lead, *, blocked=(), mode="full", extra_delay=0):
        d = self.data
        # A shared mask across leads emulates an entire unavailable station at issue time.
        seed = 4700 + site
        rng = np.random.default_rng(seed)
        masks = np.ones((N, len(self.sites)), bool) if mode == "mixed" else None
        if masks is not None:
            u = rng.random(N)
            masks[u < 0.35, site] = False
            subset = (u >= 0.35) & (u < 0.55)
            masks[subset] = rng.random((subset.sum(), len(self.sites))) > 0.35
        allowed = (
            masks[ids]
            if masks is not None
            else np.ones((len(ids), len(self.sites)), bool)
        )
        if blocked:
            allowed[:, list(blocked)] = False
        if mode == "hidden":
            allowed[:, site] = False
        if mode == "no_network":
            allowed[:] = False
        s = ids - (30 + extra_delay) // 5
        scan = ids - (10 + extra_delay) // 5
        base = d["radar"][scan, site]
        old = d["radar"][scan - 2, site]
        active = np.any(np.nan_to_num(base[:, :10]) > 0, axis=1)
        x = {}

        def put(group, names, values):
            for name, column in zip(names, np.asarray(values).T, strict=True):
                x[group + "_" + name] = column

        x["base_lead"] = np.full(len(ids), lead)
        x["base_lat"] = np.full(len(ids), d["xy"][site, 0])
        x["base_lon"] = np.full(len(ids), d["xy"][site, 1])
        put("rad", ["near", "local", "regional", "intensity"], base[:, [0, 1, 2, 11]])
        put("sector", [str(i) for i in range(7)], base[:, 3:10])
        put(
            "sector",
            ["growth", "field_growth", "west_growth", "west_rank"],
            np.array(
                [
                    base[:, 1] - old[:, 1],
                    base[:, 2] - old[:, 2],
                    base[:, 3] - old[:, 3],
                    base[:, 13],
                ]
            ).T,
        )
        history = np.where(allowed[:, :, None], self.history[s], np.nan)
        put("local", ["rate", "30", "60", "120"], np.log1p(history[:, site]))
        delta = (d["xy"] - d["xy"][site]) * [111, 94]
        distances = np.hypot(delta[:, 0], delta[:, 1])
        peers = history.copy()
        peers[:, site] = np.nan
        radii = (distances + 2) ** -1.5
        for k, minutes in enumerate(("rate", "30", "60", "120")):
            v = peers[:, :, k]
            wt = np.isfinite(v) * radii
            weight = wt.sum(1)
            mean = np.divide(
                np.nansum(v * wt, axis=1), weight, out=blank(len(ids)), where=weight > 0
            )
            near = np.where(np.isfinite(v), distances, np.inf).argmin(1)
            x["peer_mean" + minutes] = np.log1p(mean)
            x["peer_nearest" + minutes] = np.log1p(v[np.arange(len(ids)), near])
            x["geom_peak" + minutes] = np.log1p(reduction(v, np.nanmax))
            if k == 1:
                x["geom_km"] = np.where(weight > 0, distances[near], np.nan)
                x["geom_west"] = np.log1p(
                    reduction(np.where(delta[:, 1] < 0, v, np.nan), np.nanmax)
                )
        # Regional weather is pooled only over visible sources, including in strict station folds.
        surface = (
            d["surface"][s - s % 2]
            if self.first_minute % 10 == 0
            else d["surface"][s - (s + 1) % 2]
        )
        wx = np.where(allowed[:, :, None], surface, np.nan)
        for k, ch in enumerate(("rh", "speed", "direction", "pressure", "temp")):
            v = wx[:, :, k]
            if ch == "direction":
                for fn, name in ((np.sin, "sin"), (np.cos, "cos")):
                    x["surface_wind_" + name] = reduction(fn(np.deg2rad(v)), np.nanmean)
            else:
                x["surface_" + ch] = reduction(v, np.nanmean)
        p = d["surface"][s - s % 2 - 12, :, 3]
        x["surface_pressure_change"] = reduction(
            np.where(allowed, wx[:, :, 3] - p, np.nan), np.nanmean
        )
        ir = d["ir"][s, site]
        put("ir", ["brightness", "trend"], ir)
        airport = d["airport"][ids - (20 + extra_delay) // 5]
        put(
            "airport",
            ["visibility", "rh", "wind", "rain"],
            np.where(airport[:, [-1]] <= 100, airport[:, :4], np.nan),
        )
        sonde = d["upper"][ids - (210 + extra_delay) // 5]
        put(
            "sonde",
            ["u", "v", "rh", "shear"],
            np.where((sonde[:, [-1]] <= 1110) & allowed[:, [2]], sonde[:, :4], np.nan),
        )
        # Previous-day model runs for the target hour are available before the issue.
        put(
            "nwp", [str(i) for i in range(d["gfs"].shape[1])], d["gfs"][ids + lead // 5]
        )
        return (
            np.stack(list(x.values()), axis=1).astype(np.float32),
            list(x),
            active,
            np.isfinite(base[:, 0]),
        )
