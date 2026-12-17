"""Blind landmark and prescribed-motion checks for radar-only predictors."""

import argparse
import hashlib
import json
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from radar_run import RESULTS, locked_selection
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / ".radar-week/62"
OUT = DATA / "vectors"
sys.path.insert(0, str(ROOT / "research"))
from models import CENTER, HALF_INPUT, LEGEND

from rain import EAST, NORTH, SOUTH, WEST, mercator
from serving.geometry import IMAGE_SIZE

SEED = 62
SIZE = 2 * HALF_INPUT
STEPS = 17


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, result):
    path.write_text(
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def east_north(start, end):
    def latitude(y):
        row = y + CENTER[1] - HALF_INPUT + 0.5
        span = mercator(NORTH) - mercator(SOUTH)
        return np.arctan(np.sinh(mercator(NORTH) - row / IMAGE_SIZE * span))

    phi, psi = latitude(start[..., 1]), latitude(end[..., 1])
    delta = np.radians((EAST - WEST) / IMAGE_SIZE * (end[..., 0] - start[..., 0]))
    return 6371000 * np.stack([delta * np.cos((phi + psi) / 2), psi - phi], -1)


def angle(a, b):
    def bearing(v):
        return np.degrees(np.arctan2(v[..., 0], v[..., 1]))

    return np.abs((bearing(a) - bearing(b) + 180) % 360 - 180)


def inside(xy):
    return ((xy >= 0) & (xy <= SIZE - 1)).all(axis=-1)


def march(flow, start):
    """Forward sample each vector at the current landmark. Censor crop exits."""
    flow = np.asarray(flow, np.float32)
    if flow.shape != (2, SIZE, SIZE) or not np.isfinite(flow).all():
        raise ValueError("expected finite [dx, dy] fields on the radar crop")
    xy = np.array(start, np.float32).reshape(-1, 1, 2)
    path = []
    for _ in range(STEPS):
        dx, dy = [cv2.remap(v, np.nan_to_num(xy), None, cv2.INTER_LINEAR) for v in flow]
        xy += np.stack((dx, dy), axis=-1)
        xy[~inside(xy)] = np.nan
        path.append(xy[:, 0].copy())
    return np.stack(path, axis=1)


@dataclass
class Core:
    xy: np.ndarray
    shape: set
    edge: bool


def cores(rank):
    # A clipped core has biased centroid, even if its center remains in bounds.
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        (rank >= 5).astype(np.uint8)
    )
    result = []
    for i, (x, y, w, h, n) in enumerate(stats[1:], start=1):
        if n < 9 or max(w, h) > 64:
            continue
        cy, cx = np.rint(centers[i][::-1]).astype(int)
        dy, dx = np.nonzero(labels[y : y + h, x : x + w] == i)
        shape = set(zip(dx + x - cx, dy + y - cy))
        edge = bool(x == 0 or y == 0 or x + w == SIZE or y + h == SIZE)
        result.append(Core(centers[i], shape, edge))
    return result


def link(a, b):
    """Mutual, isolated shape similarities. Never use estimated velocities."""
    if not a or not b:
        return {}, dict.fromkeys(range(len(a)), "lost")
    dist = cdist([c.xy for c in a], [c.xy for c in b])
    scores = np.zeros_like(dist)
    for i, j in zip(*np.nonzero(dist <= 14)):
        s, t = a[i].shape, b[j].shape
        scores[i, j] = 2 * len(s & t) / (len(s) + len(t))
    matches, rejected = {}, {}
    for i, j in enumerate(scores.argmax(axis=1)):
        best = scores[i, j]
        if best < 0.55:
            rejected[i] = "lost"
        elif (scores[i] > best - 0.10).sum() > 1 or (
            scores[:, j] > best - 0.10
        ).sum() > 1:
            rejected[i] = "ambiguous"
        elif b[j].edge:
            rejected[i] = "edge"
        else:
            matches[i] = j
    return matches, rejected


def anchors(cells):
    return [
        i for i, cell in enumerate(cells) if ((99 <= cell.xy) & (cell.xy < 229)).all()
    ]


def annotate(cells, future):
    actual = [[cells[i].xy.tolist()] for i in anchors(cells)]
    active = dict(enumerate(anchors(cells)))
    reasons = ["complete"] * len(active)
    for rank in future:
        if not active:
            break
        later = cores(rank)
        matches, rejected = link(cells, later)
        for key, i in list(active.items()):
            if i in matches:
                active[key] = matches[i]
                actual[key].append(later[matches[i]].xy.tolist())
            else:
                reasons[key] = rejected[i]
                del active[key]
        cells = later
    if len(future) < STEPS:
        for key in active:
            reasons[key] = "gap"
    return actual, reasons


def norm(x):
    return np.linalg.norm(x, axis=-1)


def errors(pred, truth, step):
    start = truth[:, 0]
    ref = truth[:, step]
    est = pred[:, step - 1].astype(float)
    valid = inside(est)
    moving = norm(ref - start) >= 2 - 1e-8
    d, p = east_north(start, ref), east_north(start, est)
    error = p - d
    direction = d / np.maximum(1e-10, norm(d))[:, None]
    angular = angle(p, d)
    angular[~moving | (norm(est - start) < 1e-4)] = np.nan
    speed = (norm(p) - norm(d)) / (step * 300)
    return {
        "valid": valid,
        "moving": moving,
        "px": norm(est - ref),
        "km": norm(error) / 1000,
        "ade_px": norm(pred[:, :step] - truth[:, 1 : step + 1]).mean(axis=1),
        "deg": angular,
        "within30": angular <= 30,
        "speed": speed,
        "mae": np.abs(speed),
        "along": (error * direction).sum(axis=1),
        "cross": (error * direction[:, ::-1] * [1, -1]).sum(axis=1),
        "predicted_px": norm(est - start),
    }


def stat(fn, a):
    a = a[np.isfinite(a)]
    return round(float(fn(a)), 5) if len(a) else None


def summarize(e, moving):
    usable = moving & e["valid"]
    slow = ~e["moving"]
    return {
        "n": int(moving.sum()),
        "lost": int((moving & ~e["valid"]).sum()),
        "undefined_angles": int((moving & ~np.isfinite(e["deg"])).sum()),
        "within30": stat(np.mean, e["within30"][moving]),
        "slow_n": int(slow.sum()),
        "slow_pred_px": stat(np.median, e["predicted_px"][slow]),
        "slow_lost": int((slow & ~e["valid"]).sum()),
        **{
            k: stat(np.mean, e[k][usable])
            for k in ("speed", "mae", "along", "cross", "ade_px")
        },
        **{
            f"{k}_{q}": stat(lambda x, q=q: np.percentile(x, q), e[k][usable])
            for k in ("px", "km", "deg")
            for q in (50, 90)
        },
    }


def compare(e, baseline, events):
    moving = e["moving"]
    paired = moving & e["valid"] & baseline["valid"]
    report = summarize(e, moving)
    event_ids = np.unique(events[paired])
    report["events"] = len(event_ids)
    if not len(event_ids):
        return report
    medians = np.array(
        [
            [np.median(arm["km"][paired & (events == k)]) for arm in (baseline, e)]
            for k in event_ids
        ]
    )
    ref, score = medians.mean(axis=0)
    gains = medians[:, 0] - medians[:, 1]
    boot = np.random.default_rng(SEED).choice(gains, (5000, len(gains))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    loo = (gains.sum() - gains.max()) / (len(gains) - 1) if len(gains) > 1 else None
    coverage = e["valid"][moving].mean()
    direction_ok = e["within30"][moving].mean() >= baseline["within30"][moving].mean()
    tail_ok = np.percentile(e["km"][paired], 90) <= 1.05 * np.percentile(
        baseline["km"][paired], 90
    )
    passed = (
        ref > 0
        and score <= 0.95 * ref
        and coverage >= 0.95
        and direction_ok
        and tail_ok
    )
    report.update(
        paired=int(paired.sum()),
        coverage=round(float(coverage), 5),
        event_km=round(float(score), 5),
        lk_km=round(float(ref), 5),
        gain_ci_km=[round(float(v), 5) for v in (lo, hi)],
        bootstrap_valid=1.0,
        min_loo_km=round(float(loo), 5) if loo is not None else None,
        proxy_gate=bool(passed),
        proxy_confidence=bool(passed and len(gains) >= 10 and lo > 0 and loo > 0),
        worst_event=str(event_ids[np.argmax(medians[:, 1])]),
    )
    return report


def score(predictions, truth, events, steps):
    out = {}
    for step in steps:
        seen = inside(truth[:, step])
        by_arm = {
            name: errors(p[seen], truth[seen], step) for name, p in predictions.items()
        }
        out[str(step * 5)] = {
            name: compare(e, by_arm["lk"], events[seen]) for name, e in by_arm.items()
        }
    return out


def sheet(path, images, origin):
    # Only mark the origin. All later frames must stay blind to assignments.
    cx, cy = np.rint(origin).astype(int)
    colors = np.vstack([[22, 24, 32], LEGEND]).astype(np.uint8)
    canvas = Image.new("RGB", (400, 400))
    for t, rank in enumerate(images[:4]):
        rgb = colors[rank[cy - 50 : cy + 50, cx - 50 : cx + 50].astype(int)]
        image = Image.fromarray(rgb).resize((200, 200), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(image)
        if t == 0:
            draw.ellipse((89, 89, 112, 112), outline="white")
        draw.text((2, 1), f"+{t * 5} min", fill="white")
        for i in range(0, 200, 20):
            for j in range(0, 200, 20):
                draw.point((i, j), fill="white")
        canvas.paste(image, (200 * (t % 2), 200 * (t // 2)))
    canvas.save(path)


def read_rank(sha):
    return np.fromfile(DATA / "decoded" / f"{sha}.bin", dtype=np.uint8).reshape(
        SIZE, SIZE
    )


def sample(index, split, dense):
    groups = defaultdict(list)
    for stamp, group in sorted(split.items()):
        if index[stamp]["active"]:
            groups[group].append(stamp)
    if dense:
        eligible = {}
        for event, stamps in groups.items():
            selected = [
                s
                for s in stamps
                if index[s]["t"] % 15 == 0
                and anchors(cores(read_rank(index[s]["sha"])))
            ]
            if selected:
                eligible[event] = selected
        return eligible
    rng = np.random.default_rng(SEED)
    ordered = sorted(groups, key=lambda g: max(index[s]["area"] for s in groups[g]))
    strata = [rng.permutation(a).tolist() for a in np.array_split(ordered, 3)]
    chosen = {}
    while any(strata) and len(chosen) < 12:
        for stratum in strata:
            if not stratum or len(chosen) == 12:
                continue
            event = stratum.pop()
            found = []
            for stamp in rng.permutation(groups[event]).tolist():
                if any(abs(index[stamp]["t"] - index[k]["t"]) < 30 for k in found):
                    continue
                if anchors(cores(read_rank(index[stamp]["sha"]))):
                    found.append(stamp)
                if len(found) == 5:
                    break
            if found:
                chosen[event] = sorted(found)
    return chosen


def forecast(raw, names, start):
    from transport import flows

    frames = [((r > 0).astype(np.uint8), r.astype(np.float32)) for r in raw]
    return {name: march(flow, start) for name, flow in flows(frames, names).items()}


def real(split, index, names, dense=False):
    from inventory import BLOCKS, minute

    split_path = DATA / "splits.json"
    eligible = json.loads(split_path.read_text())[split]
    folder = OUT / (split + "-dense" if dense else split)
    folder.mkdir(exist_ok=True)
    chosen = sample(index, eligible, dense)
    write(folder / "sample.json", chosen)
    stop = minute(BLOCKS[split][1] + "0000")
    stamps = {v["t"]: v["sha"] for v in index.values() if "t" in v and v["t"] < stop}
    arm_paths = defaultdict(list)
    for origins in chosen.values():
        for stamp in origins:
            t = index[stamp]["t"]
            raw = [read_rank(stamps[t + d]) for d in (-15, -10, -5, 0)]
            cells = cores(raw[-1])
            starts = [cells[i].xy for i in anchors(cells)]
            for name, track in forecast(raw, names, starts).items():
                arm_paths[name].append(track)
    predictions = {a: np.concatenate(v) for a, v in arm_paths.items()}
    if not predictions or set(predictions) != set(names):
        raise ValueError("No forecasts or missing arm")
    np.savez(folder / "forecasts.npz", **predictions)
    hashes = {k: digest(folder / k) for k in ("sample.json", "forecasts.npz")}
    hashes["splits.json"] = digest(split_path)
    write(folder / "frozen.json", hashes)

    return verify(folder, index, stamps, chosen, dense)


def verify(folder, index, stamps, chosen, dense):
    hashes = json.loads((folder / "frozen.json").read_text())
    if (
        hashes["forecasts.npz"] != digest(folder / "forecasts.npz")
        or hashes["sample.json"] != digest(folder / "sample.json")
        or hashes["splits.json"] != digest(DATA / "splits.json")
        or json.loads((folder / "sample.json").read_text()) != chosen
    ):
        raise ValueError("Changed input or forecasts")
    with np.load(folder / "forecasts.npz") as saved:
        predictions = dict(saved)
    cases = [(stamp, event) for event, origins in chosen.items() for stamp in origins]
    truth = np.full((len(predictions["lk"]), STEPS + 1, 2), np.nan)
    audit = []
    contact = {}
    rng = np.random.default_rng(SEED)
    order = 0
    for stamp, event in cases:
        latest = read_rank(index[stamp]["sha"])
        cells = cores(latest)
        frames = []
        t = index[stamp]["t"]
        for d in range(5, 5 * STEPS + 1, 5):
            if t + d not in stamps:
                break
            frames.append(read_rank(stamps[t + d]))
        actual, reasons = annotate(cells, frames)
        if not dense and event not in contact and len(frames) >= 3:
            i = int(rng.integers(len(actual)))
            file = f"blind-{len(contact) + 1:02}.png"
            sheet(folder / file, [latest] + frames, actual[i][0])
            contact[event] = [file, order + i]
        for points, reason in zip(actual, reasons):
            truth[order, : len(points)] = points
            audit.append(
                {"stamp": stamp, "event": event, "status": reason, "path": points}
            )
            order += 1
    write(folder / "tracks.json", audit)
    write(folder / "contact.json", contact)
    hashes["tracks.json"] = digest(folder / "tracks.json")
    if order != len(truth):
        raise ValueError("Lost alignment between forecasts and landmarks")
    return {
        "hashes": hashes,
        "events": len(chosen),
        "origins": len(cases),
        "tracks": len(truth),
        "status": Counter(r["status"] for r in audit),
        "by_scan_minute": score(
            predictions,
            truth,
            np.array([t["event"] for t in audit]),
            range(1, STEPS + 1),
        ),
    }


def fixtures(patch):
    t = np.arange(-3, STEPS + 1)[:, None]
    y, x = np.mgrid[-32:33, -32:33]
    blob = np.rint(14 * np.exp(-((x / 6) ** 2 + (y / 9) ** 2)))
    blob += ((x - 6) ** 2 + (y + 5) ** 2 < 30) * 5
    band = (np.abs(y - 0.35 * x) < 4) * np.where(x % 17 < 8, 7, 4)
    textures = {"blob": blob, "band": band, "patch": patch}
    for texture, seed in textures.items():
        for speed in (0, 0.5, 2, 5):
            for theta in range(0, 360 if speed else 1, 45):
                path = 164 + t * speed * np.array(
                    [np.sin(np.radians(theta)), -np.cos(np.radians(theta))]
                )
                yield f"{texture}-{speed}-{theta}", [seed], [path], None
    steady = np.full((len(t), 2), 164.0)
    yield "weak", [(blob > 0) * 1], [steady + t * [2, -1]], None
    yield "accelerate", [blob], [steady + (2 * t + 0.22 * t * t) * [1, 0.35]], None
    yield (
        "rotate",
        [blob],
        [164 + 40 * np.column_stack([np.cos(0.1 * t), np.sin(0.1 * t)])],
        None,
    )
    for name, sign in (("opposing", -1), ("parallel", 1)):
        yield (
            name,
            [blob, band],
            [steady + [0, -53] + t * [3, 0], steady + [0, 53] + t * [3 * sign, 0]],
            None,
        )
    yield "exit", [blob], [steady + [139, 0] + t * [5, 0]], 5
    for name, scale in (("grow", 1), ("fade", -1), ("vanish", 0), ("split", 0)):
        yield (
            name,
            [blob * (1 + scale * t[..., None] / 20)],
            [steady],
            2 if not scale else None,
        )


def render(seeds, paths, i, name):
    frame = np.zeros((SIZE, SIZE), np.float32)
    for seed, path in zip(seeds, paths):
        if seed.ndim == 3:
            seed = seed[i]
        x, y = path[i]
        if name == "vanish" and i >= 5:
            continue
        angle = -(i - 3) * np.degrees(0.1) if name == "rotate" else 0
        transform = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
        for offset in [-12, 12] if name == "split" and i >= 5 else [0]:
            affine = transform.copy()
            affine[:, 2] += [x - 32 + offset, y - 32]
            field = cv2.warpAffine(seed.astype(np.float32), affine, (SIZE, SIZE))
            np.maximum(frame, field, out=frame)
    return np.clip(np.rint(frame), 0, 16)


def synthetic(index, names):
    patch = read_rank(index["202402051755"]["sha"])[86:151, 91:156]
    paths, cases, arm_paths = [], [], defaultdict(list)
    flagged = {}
    for name, seeds, tracks, end in fixtures(patch):
        history = [render(seeds, tracks, i, name) for i in range(4)]
        truth = np.array(tracks, dtype=float)[:, 3:]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            for arm, pred in forecast(history, names, truth[:, 0]).items():
                arm_paths[arm].append(pred)
        if caught:
            flagged[name] = Counter(str(w.message) for w in caught)
            for w in caught:
                warnings.warn(w.message, stacklevel=1)
        if end is not None:
            truth[:, end:] = np.nan
        truth[~inside(truth)] = np.nan
        paths.extend(truth)
        cases.extend([name] * len(tracks))
    pred = {name: np.concatenate(p) for name, p in arm_paths.items()}
    truth = np.asarray(paths)
    np.savez(OUT / "synthetic.npz", cases=cases, truth=truth, **pred)
    speed_groups = {}
    simple = np.array(["-" in c for c in cases])
    for speed in (0, 0.5, 2, 5):
        selected = simple & np.isclose(norm(truth[:, 1] - truth[:, 0]), speed)
        speed_groups[str(speed)] = {}
        for step in (3, 5, 8, 14):
            by_arm = speed_groups[str(speed)][str(5 * step)] = {}
            for arm, p in pred.items():
                e = errors(p[selected], truth[selected], step)
                by_arm[arm] = {
                    "px": stat(np.mean, e["px"]),
                    "lost": int((~e["valid"]).sum()),
                    "within30": stat(np.mean, e["within30"][e["moving"]]),
                }
    result = {}
    for kind in sorted({c.split("-")[0] for c in cases}):
        mask = np.array([c.split("-")[0] == kind for c in cases])
        result[kind] = {}
        for arm, p in pred.items():
            sel = mask & inside(truth[:, 3])
            e = errors(p[sel], truth[sel], 3)
            result[kind][arm] = {
                "n": int(sel.sum()),
                "lost": int((~e["valid"]).sum()),
                "px": stat(np.mean, e["px"]),
                "deg": stat(np.median, e["deg"]),
                "within30": stat(np.mean, e["within30"][e["moving"]]),
            }
            if kind == "exit":
                result[kind][arm]["predicted_exit_by_25"] = bool(~inside(p[mask, 4])[0])
    return {
        "sha": digest(OUT / "synthetic.npz"),
        "tracks": len(paths),
        "at_15": result,
        "warnings": flagged,
        "by_speed": speed_groups,
    }


if __name__ == "__main__":
    from transport import NAMES

    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "blocks",
        nargs="+",
        choices=(
            "synthetic",
            "engineering",
            "development",
            "selection",
            "confirmation",
        ),
    )
    parser.add_argument("--arms", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    index = json.loads((DATA / "index.json").read_text())
    if args.dense and set(args.blocks).difference(
        ("development", "selection", "confirmation")
    ):
        parser.error("Dense replay is only for radar partitions starting in 2025")
    if "lk" not in args.arms:
        parser.error("Use lk as a paired reference")
    if "confirmation" in args.blocks:
        locked_selection()
    target = RESULTS / "vectors.json"
    report = json.loads(target.read_text()) if target.exists() else {}
    for block in args.blocks:
        result = (
            synthetic(index, args.arms)
            if block == "synthetic"
            else real(block, index, args.arms, args.dense)
        )
        report[block + "-dense" if args.dense else block] = result
        write(target, report)
        print(block, result["tracks"], flush=True)
