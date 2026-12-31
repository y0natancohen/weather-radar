"""One configured forecast per issue. The Jetson publisher runs Python 3.6."""

import copy
import hashlib
import json
import math
from abc import ABC, abstractmethod
from pathlib import Path

from calibration import horizon_models
from geometry import OVERLAY, radar_cell


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate champion or threshold key")
    return result


def read_config(name):
    return json.loads(Path(__file__).with_name(name).read_bytes(), object_pairs_hook=unique_keys)


CONFIG = read_config("champion.json")
POLICY = read_config("thresholds.json")
QUARTER = "station_grid_quarter"
QUARTER_MODEL = "quarter82_spatial"
COAST84 = "station_grid_coast84"
COAST84_MODEL = "coast84_motion25"
LEADS = [0, 15, 30, 60]
INTERMEDIATE = [h for h in range(5, 60, 5) if h not in LEADS]
REGIONAL_WEIGHT_30 = 0.43068643150024627
REGIONAL_WEIGHT_60 = 0.28895068330204615


def blend(coast, regional, weight):
    return (1 - weight) * coast + weight * regional


def wet30(coast, regional):
    return blend(coast, regional, REGIONAL_WEIGHT_30)


def wet60(coast, regional):
    return 1 - blend(1 - coast, 1 - regional, REGIONAL_WEIGHT_60)


class ChampionPredictor(ABC):
    @abstractmethod
    def predict(self, grid: dict, coast, now: int) -> dict:
        """Produce a complete grid from private expert snapshots without doing I/O."""


def probability(value):
    return type(value) in (float, int) and 0 <= value <= 1


def distribution(shares):
    return (
        isinstance(shares, list)
        and len(shares) == 4
        and all(probability(s) for s in shares)
        and math.isclose(sum(shares), 1, abs_tol=1e-7)
    )


def matrix(rows, bounds, valid):
    return (
        isinstance(rows, list)
        and len(rows) == bounds["height"]
        and all(
            isinstance(line, list)
            and len(line) == bounds["width"]
            and all(valid(value) for value in line)
            for line in rows
        )
    )


def station_cell(bounds):
    if any(bounds[key] != value for key, value in OVERLAY.items()):
        raise ValueError("Station requires the IMS radar overlay")
    x = CONFIG["station"][0] - bounds["x0"]
    y = CONFIG["station"][1] - bounds["y0"]
    if not (0 <= x < bounds["width"] and 0 <= y < bounds["height"]):
        raise ValueError("Station outside forecast grid")
    return [x, y]


def check_clock(data):
    issue = data["issue_time"]
    published = data["published_at"]
    if (
        type(issue) is not int
        or issue <= 0
        or issue % 300
        or type(published) is not int
        or not issue <= published < issue + 300
    ):
        raise ValueError("Invalid issue or publication deadline")
    return issue


def check_grid(data, model):
    issue = check_clock(data)
    if (
        data["model"] != model
        or data["version"] != 1
        or data["scan_time"] != issue - 600
        or [row["minutes"] for row in data["leads"]] != LEADS
    ):
        raise ValueError("Invalid grid revision, scan or horizons")
    bounds = data["grid"]
    if (
        any(type(bounds[k]) is not int for k in ("x0", "y0", "width", "height", "image_size"))
        or any(type(bounds[k]) not in (int, float) for k in ("west", "east", "north", "south"))
        or not (
            -180 <= bounds["west"] < bounds["east"] <= 180
            and -90 < bounds["south"] < bounds["north"] < 90
        )
        or not all(
            0 <= bounds[start] < bounds[start] + bounds[size] <= bounds["image_size"]
            for start, size in (("x0", "width"), ("y0", "height"))
        )
    ):
        raise ValueError("Invalid radar bounds")
    for row in data["leads"]:
        h = row["minutes"]
        shares = row["wet_shares"]
        if (
            type(h) is not int
            or row["target_time"] != issue + h * 60
            or row["experimental"] is not (h != 15)
            or not matrix(row["wet_probability"], bounds, probability)
            or not (distribution(shares) or matrix(shares, bounds, distribution))
        ):
            raise ValueError("Invalid forecast row")


def check_timeline(values, bounds):
    if (
        not isinstance(values, dict)
        or set(values) != set(map(str, INTERMEDIATE))
        or not all(matrix(rows, bounds, probability) for rows in values.values())
    ):
        raise ValueError("Invalid five-minute probabilities")


def timeline(leads, motion):
    result = {}
    for a, b in zip(leads, leads[1:]):
        for h in range(a["minutes"] + 5, b["minutes"], 5):
            weight = (h - a["minutes"]) / (b["minutes"] - a["minutes"])
            result[str(h)] = [
                [(blend(left, right, weight) + flow) / 2 for left, right, flow in zip(x, y, z)]
                for x, y, z in zip(a["wet_probability"], b["wet_probability"], motion[str(h)])
            ]
    return result


def validate_anchors(snapshot, config):
    try:
        check_grid(snapshot, config["model"])
        if {"station_radar_30", "station_rate", "motion", "coast_motion"}.intersection(snapshot):
            raise ValueError("Private station or motion input in champion")
        cell = snapshot["coast_cell"]
        if cell is not None and (
            cell != station_cell(snapshot["grid"]) or any(type(i) is not int for i in cell)
        ):
            raise ValueError("Unexpected station cell")
    except (TypeError, KeyError) as exc:
        raise ValueError("Malformed champion snapshot") from exc


def validate_snapshot(snapshot, config=CONFIG):
    validate_anchors(snapshot, config)
    if "intermediate" not in snapshot:
        raise ValueError("Missing five-minute probabilities")
    check_timeline(snapshot["intermediate"], snapshot["grid"])


def check_station(coast, expected):
    if (
        coast["station"] != "coast"
        or coast["model"] != expected
        or [r["lead_minutes"] for r in coast["leads"]] != LEADS[1:]
    ):
        raise ValueError("Unexpected Coast model or leads")
    for expert in coast["leads"]:
        if (
            expert["model"] != expected
            or type(expert["lead_minutes"]) is not int
            or not probability(expert["wet_probability"])
        ):
            raise ValueError("Invalid Coast probability or mixed model revisions")


def station_input(coast, now):
    fallback = "coast_learned_eight_group_blend"
    if coast is None or coast["model"] != fallback:
        return coast
    if coast["phase51"]["fallback_reason"] != "auxiliary_cache_missing":
        raise ValueError("Unknown Coast fallback")
    check_station(coast, fallback)
    check_clock(coast)
    if coast["published_at"] > now:
        raise ValueError("Coast fallback published in the future")
    return None


class StationGridPredictor(ChampionPredictor):
    def __init__(self, config):
        self.config = config.copy()
        self.station_shares = {h: fit[1] for h, fit in horizon_models().items()}

    def predict(self, grid, coast, now):
        result = self._assemble(grid, coast, now)
        validate_snapshot(result, self.config)
        return result

    def _assemble(self, grid, coast, now):
        check_grid(grid, self.config["grid"])
        if grid["published_at"] > now or now >= grid["issue_time"] + 300:
            raise ValueError("Grid outside publication window")
        result = dict(grid, model=self.config["model"], published_at=now, coast_cell=None)
        station30 = result.pop("station_radar_30", None)
        if not probability(station30):
            raise ValueError("Invalid private station radar probability")
        if coast is not None:
            issue = check_clock(coast)
            if coast["published_at"] > now:
                raise ValueError("Coast input published in the future")
            if issue == grid["issue_time"]:
                self.apply_station(result, coast, station30)
        if self.config["predictor"] == COAST84:
            flow = result.pop("coast_motion", None)
            if not isinstance(flow, list) or len(flow) != 3 or not all(map(probability, flow)):
                raise ValueError("Invalid private Coast motion probabilities")
            # Adjust occurrence after fusion so the conditional intensity mix stays intact.
            if result["coast_cell"] is not None:
                x, y = result["coast_cell"]
                for row, p in zip(result["leads"][1:], flow):
                    line = row["wet_probability"][y]
                    line[x] = blend(line[x], p, 0.25)
        # Match the station first so both endpoints come from the final forecast.
        motion = result.pop("motion", None)
        check_timeline(motion, grid["grid"])
        result["intermediate"] = timeline(result["leads"], motion)
        return result

    def apply_station(self, result, coast, station30):
        check_station(coast, self.config["coast"])
        x, y = result["coast_cell"] = station_cell(result["grid"])
        result["leads"] = copy.deepcopy(result["leads"])
        for row, expert in zip(result["leads"][1:], coast["leads"]):
            wet = expert["wet_probability"]
            # Coast predicts occurrence only. Its approved intensity mix predates the regional refit.
            station = self.station_shares[row["minutes"]]
            shares = row["wet_shares"]
            if row["minutes"] in (30, 60):
                weight = REGIONAL_WEIGHT_30 if row["minutes"] == 30 else REGIONAL_WEIGHT_60
                regional = station30 if row["minutes"] == 30 else row["wet_probability"][y][x]
                local = shares if distribution(shares) else shares[y][x]
                # Mix class masses before conditioning on rain. The two experts differ in wet probability.
                if station != local:
                    masses = [blend(wet * a, regional * b, weight) for a, b in zip(station, local)]
                    total = sum(masses)
                    if total:
                        station = [mass / total for mass in masses]
                wet = wet30(wet, regional) if row["minutes"] == 30 else wet60(wet, regional)
            row["wet_probability"][y][x] = wet
            if shares != station:
                if distribution(shares):
                    shares = [[shares for _ in line] for line in row["wet_probability"]]
                    row["wet_shares"] = shares
                shares[y][x] = station.copy()


class QuarterPredictor(StationGridPredictor):
    def __init__(self, config):
        super().__init__(config)
        path = Path(__file__).resolve().parents[1] / "research/coast-benchmark/v7-rate-map.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "d0c4c684f433a1c5506f79effde6ebf6cda7654b4960fa97af1c4e2405c6e95f":
            raise ValueError("Unexpected v7 rate translation")
        matrices = json.loads(raw, object_pairs_hook=unique_keys)
        self.maps = {h: list(zip(*matrices[str(h)][1:]))[1:] for h in LEADS}

    def translate(self, h, shares):
        return [sum(a * b for a, b in zip(shares, column)) for column in self.maps[h]]

    def _assemble(self, grid, coast, now):
        result = super()._assemble(grid, coast, now)
        rates = result.pop("station_rate", None)
        if not isinstance(rates, list) or len(rates) != 2 or not all(map(distribution, rates)):
            raise ValueError("Invalid private station intensity")
        # Translate after station fusion. All cells in a snapshot share one class vocabulary.
        leads = []
        for row in result["leads"]:
            h = row["minutes"]
            shares = row["wet_shares"]
            if distribution(shares):
                values = self.translate(h, shares)
            else:
                values = [[self.translate(h, cell) for cell in line] for line in shares]
            if h in (15, 30) and result["coast_cell"] is not None:
                x, y = result["coast_cell"]
                if distribution(values):
                    values = [[values for _ in line] for line in row["wet_probability"]]
                values[y][x] = rates[LEADS.index(h) - 1]
            leads.append(dict(row, wet_shares=values))
        result["leads"] = leads
        return result


def load_predictor(config=CONFIG):
    if (
        not isinstance(config, dict)
        or set(config) != {"model", "predictor", "grid", "coast", "station"}
        or not isinstance(config["model"], str)
        or not config["model"]
        or config["model"] in (config["grid"], config["coast"])
        or config["station"] != list(radar_cell(32.058, 34.7588))
    ):
        raise ValueError("Expected one configured champion and the Coast station")
    for kind, leads in (("grid", LEADS + INTERMEDIATE), ("coast", LEADS[1:] + INTERMEDIATE)):
        policy = POLICY[kind]
        if (
            policy["model"] != config[kind]
            or set(policy["thresholds"]) != set(map(str, leads))
            or not all(probability(t) for t in policy["thresholds"].values())
        ):
            raise ValueError("Threshold policy does not match configured expert")
    if (config["predictor"] == QUARTER) != (config["model"] == QUARTER_MODEL):
        raise ValueError("Quarter model and predictor must match")
    if (config["predictor"] == COAST84) != (config["model"] == COAST84_MODEL):
        raise ValueError("Coast motion model and predictor must match")
    if config["predictor"] in ("station_grid_v7", QUARTER, COAST84):
        if POLICY["coast"]["predictor"] != config["predictor"]:
            raise ValueError("Coast thresholds do not match predictor")
        if config["predictor"] in (QUARTER, COAST84):
            return QuarterPredictor(config)
        return StationGridPredictor(config)
    raise ValueError("Unknown champion implementation")


CHAMPION = load_predictor()
