import {isOwner, openOwnerSession, type OwnerEnv} from "./owner";
export {WeatherOwner} from "./weather-owner";
import {renderPage} from "./page";
import {apiError, checkForecastScale, isPrivateApi, privateApi} from "./private-api";

import champion from "../champion.json";
import policies from "../thresholds.json";

function decision(product: keyof typeof policies, lead: number, wet: number) {
  const policy = policies[product];
  if (policy.model !== champion[product]) throw new Error("Threshold policy mismatch");
  if (product === "coast" && policies.coast.predictor !== champion.predictor)
    throw new Error("Coast thresholds do not match predictor");
  const thresholds: Record<string, number> = policy.thresholds;
  const threshold = thresholds[String(lead)];
  if (!Number.isFinite(threshold)) throw new Error("Unknown decision horizon");
  return {rain_threshold: threshold, rain_signal: wet >= threshold};
}

type Bounds = {
  west: number; east: number; north: number; south: number; image_size: number;
  x0: number; y0: number; width: number; height: number;
};
const intermediateLeads = [5, 10, 20, 25, 35, 40, 45, 50, 55];
type Grid = {
  intermediate: Record<string, number[][]>;
  model: string; coast_cell: [number, number] | null;
  issue_time: number; scan_time: number; grid: Bounds;
  leads: {minutes: number; wet_shares: number[] | number[][][]; wet_probability: number[][]}[];
};
type Point = {latitude: number; longitude: number};
type Store = {
  get(key: string, type: "json"): Promise<unknown>;
  put(key: string, value: string): Promise<void>;
};
type FetchBinding = {fetch(request: Request): Promise<Response>};
type Env = OwnerEnv & {FORECASTS: Store; PUBLISH_KEY?: string; ASSETS: FetchBinding; WEATHER_BRIDGE_KEY?: string};

// The previous KV value must remain intact for coordinated rollback.
if (champion.predictor !== "station_grid_coast84" || champion.model !== "coast84_motion25")
  throw new Error("Unexpected Coast champion");
const forecastKey = "champion-coast84";
const cityCentre = {latitude: 32.08, longitude: 34.78};
const iso = (seconds: number) => new Date(seconds * 1000).toISOString();
const json = (body: unknown, status = 200) =>
  Response.json(body, {status, headers: {"Cache-Control": "no-store"}});

function point(input: unknown): Point | undefined {
  if (!input || typeof input !== "object") return;
  if ("place" in input && input.place === "home") return cityCentre;
  if ("latitude" in input && typeof input.latitude === "number" && Math.abs(input.latitude) <= 90 &&
      "longitude" in input && typeof input.longitude === "number" && Math.abs(input.longitude) <= 180) {
    return {latitude: input.latitude, longitude: input.longitude};
  }
}

function fields<K extends string>(value: unknown, keys: K[]): value is Record<K, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value) &&
    Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
}

function validBounds(b: unknown): b is Bounds {
  if (!fields(b, ["west", "east", "south", "north", "x0", "y0", "width", "height", "image_size"])) return false;
  const {west, east, south, north, x0, y0, width, height, image_size} = b as Bounds;
  return [west, east, south, north].every(Number.isFinite) && west >= -180 && west < east && east <= 180 &&
    south > -90 && south < north && north < 90 && [x0, y0, width, height, image_size].every(Number.isSafeInteger) &&
    x0 >= 0 && y0 >= 0 && width > 0 && height > 0 && x0 + width <= image_size && y0 + height <= image_size;
}

// A station pixel identifies a location only on the IMS overlay in serving/geometry.py.
function stationOverlay(b: Bounds) {
  return b.image_size === 940 && b.west === 31.766293177417886 && b.east === 37.86481324755301 &&
    b.north === 34.531896600358266 && b.south === 29.446865695093816;
}

function probability(value: unknown): value is number {
  return typeof value === "number" && value >= 0 && value <= 1;
}

function shares(values: unknown) {
  return Array.isArray(values) && values.length === 4 && values.every(probability) &&
    Math.abs(values.reduce((a, b) => a + b, 0) - 1) <= 1e-7;
}

function validSnapshot(data: unknown, now: number): data is Grid {
  if (!fields(data, ["model", "issue_time", "scan_time", "grid", "coast_cell", "leads", "intermediate"]) ||
      data.model !== champion.model || !validBounds(data.grid)) return false;
  const {grid, coast_cell: cell, issue_time: issue, leads} = data;
  if (typeof issue !== "number" || !Number.isSafeInteger(issue) || issue <= 0 || issue % 300 ||
      issue > now || data.scan_time !== issue - 600) return false;
  if (cell !== null && !(stationOverlay(grid) && Array.isArray(cell) && cell.length === 2 &&
      cell[0] === champion.station[0] - grid.x0 && cell[1] === champion.station[1] - grid.y0 &&
      cell[0] >= 0 && cell[0] < grid.width && cell[1] >= 0 && cell[1] < grid.height)) return false;
  const matrix = (v: unknown, valid: (value: unknown) => boolean) =>
    Array.isArray(v) && v.length === grid.height &&
    v.every(line => Array.isArray(line) && line.length === grid.width && line.every(valid));
  const horizons = [0, 15, 30, 60];
  if (!fields(data.intermediate, intermediateLeads.map(String)) ||
      !Object.values(data.intermediate).every(rows => matrix(rows, probability))) return false;
  return Array.isArray(leads) && leads.length === horizons.length && leads.every((row, i) =>
    fields(row, ["minutes", "wet_probability", "wet_shares"]) && row.minutes === horizons[i] &&
    matrix(row.wet_probability, probability) && (shares(row.wet_shares) || matrix(row.wet_shares, shares)));
}

function status(issue: number, now: number, expiry: number) {
  if (!issue || issue > now || now - issue >= expiry) return "unavailable";
  return now - issue > 360 ? "delayed" : "fresh";
}

function unavailable(reason: string, issue?: number) {
  return {status: "unavailable", reason, issued_at: issue ? iso(issue) : null, forecasts: []};
}

function intensity(row: Grid["leads"][number], x: number, y: number) {
  const shares = row.wet_shares;
  return Array.isArray(shares[0]) ? (shares as number[][][])[y][x] : shares as number[];
}

function intermediate(data: Grid, x: number, y: number, product: "coast" | "grid") {
  return intermediateLeads.map(h => {
    const index = data.leads.findIndex(row => row.minutes > h);
    const a = data.leads[index - 1], b = data.leads[index];
    const weight = (h - a.minutes) / (b.minutes - a.minutes);
    let left = (1 - weight) * a.wet_probability[y][x], right = weight * b.wet_probability[y][x];
    // Two dry anchors still carry conditional shares for motion-only rain.
    if (left + right === 0) [left, right] = [1 - weight, weight];
    const wet = data.intermediate[h][y][x];
    const last = intensity(b, x, y);
    const masses = intensity(a, x, y).map((p, i) => wet * ((left * p + right * last[i]) / (left + right)));
    return {...decision(product, h, wet), lead_minutes: h, target_at: iso(data.issue_time + h * 60),
      probabilities: [1 - wet, ...masses]};
  });
}

function gridResult(data: Grid, location: Point, now: number) {
  const b = data.grid;
  const mercator = (lat: number) => Math.asinh(Math.tan(lat * Math.PI / 180));
  const x = Math.floor((location.longitude - b.west) / (b.east - b.west) * b.image_size) - b.x0;
  const y = Math.floor((mercator(b.north) - mercator(location.latitude)) /
    (mercator(b.north) - mercator(b.south)) * b.image_size) - b.y0;
  if (!(x >= 0 && x < b.width && y >= 0 && y < b.height)) return unavailable("outside_coverage", data.issue_time);
  const fused = data.coast_cell?.[0] === x && data.coast_cell[1] === y;
  const state = status(data.issue_time, now, fused ? 900 : 1800);
  if (state === "unavailable") return unavailable("expired", data.issue_time);
  return {status: state, model: data.model, issued_at: iso(data.issue_time), scan_at: iso(data.scan_time),
    intermediate: intermediate(data, x, y, fused ? "coast" : "grid"), forecasts: data.leads.map(row => {
    const wet = row.wet_probability[y][x];
    const mix = intensity(row, x, y);
    const product = fused && row.minutes > 0 ? "coast" : "grid";
    return {...decision(product, row.minutes, wet), lead_minutes: row.minutes, target_at: iso(data.issue_time + row.minutes * 60),
      probabilities: [1 - wet, ...mix.map(share => share * wet)]};
  })};
}

function coastResult(data: Grid, now: number) {
  if (!data.coast_cell) return unavailable("missing");
  const [x, y] = data.coast_cell;
  const state = status(data.issue_time, now, 900);
  if (state === "unavailable") return unavailable("expired", data.issue_time);
  return {status: state, model: data.model, issued_at: iso(data.issue_time), forecasts: data.leads.slice(1).map(row => {
    const wet = row.wet_probability[y][x];
    return {lead_minutes: row.minutes, wet_probability: wet, target_at: iso(data.issue_time + row.minutes * 60),
      ...decision("coast", row.minutes, wet)};
  })};
}

function outage(reason: string, now: number) {
  return json({version: 2, as_of: iso(now), model: champion.model, grid: unavailable(reason), coast: unavailable(reason)}, 503);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const path = new URL(request.url).pathname;
    if (request.method === "PUT" && path === "/publish/champion") {
      if (!env.PUBLISH_KEY || request.headers.get("Authorization") !== "Bearer " + env.PUBLISH_KEY) {
        return new Response(null, {status: 403});
      }
      const body = await request.text();
      let data: unknown;
      try { data = JSON.parse(body); }
      catch { return json({error: "Invalid JSON"}, 400); }
      const now = Date.now() / 1000;
      if (!validSnapshot(data, now) || now - data.issue_time >= 1800) return json({error: "Invalid snapshot"}, 400);
      const prior = await env.FORECASTS.get(forecastKey, "json");
      if (validSnapshot(prior, now) && prior.issue_time >= data.issue_time) {
        if (JSON.stringify(prior) === JSON.stringify(data)) return new Response(null, {status: 204});
        return json({error: "Forecast already published"}, 409);
      }
      await env.FORECASTS.put(forecastKey, body);
      return new Response(null, {status: 204});
    }
    if (path === "/_weather/connect") {
      if (request.method !== "GET" || request.headers.get("Upgrade")?.toLowerCase() !== "websocket"
          || !env.WEATHER_OWNER || !env.WEATHER_BRIDGE_KEY || request.headers.get("Authorization") !== "Bearer " + env.WEATHER_BRIDGE_KEY)
        return new Response(null, {status: 403});
      return env.WEATHER_OWNER.getByName("owner").fetch(new Request("https://weather.internal/connect", {
        headers: {Upgrade: "websocket"}
      }));
    }
    if (path === "/owner") return openOwnerSession(request, env);
    if (path === "/" || path === "/index.html") {
      if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, {status: 405});
      const canonical = new Request(new URL("/", request.url));
      const page = renderPage(await env.ASSETS.fetch(canonical), await isOwner(request, env));
      if (request.method === "HEAD") return new Response(null, {status: page.status, headers: page.headers});
      return page;
    }
    if (isPrivateApi(path)) {
      if (!await isOwner(request, env)) return apiError(401, "Open Owner access to authorize this phone.");
      return privateApi(request, env.WEATHER_OWNER?.getByName("owner"));
    }
    if (path === "/replay" || path === "/replay/" || path === "/replay.html") {
      if (!await isOwner(request, env)) return new Response(null, {status: 303, headers: {
        Location: "/owner", "Cache-Control": "private, no-store"
      }});
      const replay = await env.ASSETS.fetch(new Request(new URL("/replay", request.url)));
      return new Response(replay.body, {status: replay.status, headers: {
        "Content-Type": "text/html; charset=utf-8", "Cache-Control": "private, no-store"
      }});
    }
    if (path !== "/api/forecast") {
      if (!/^\/(app\.js|bars\.js|style\.css|observations\.js|sw\.js|manifest\.webmanifest|icon-(192|512)\.png|replay\.(css|js))$/.test(path))
        return new Response(null, {status: 404});
      return env.ASSETS.fetch(request);
    }
    if (request.method !== "POST") return new Response(null, {status: 405, headers: {Allow: "POST"}});
    const error = checkForecastScale(request);
    if (error) return error;
    let input: unknown;
    try { input = await request.json(); }
    catch { return json({error: {message: "Invalid JSON."}}, 400); }
    const location = point(input);
    if (!location) return json({error: {message: "Invalid forecast location."}}, 400);
    const now = Date.now() / 1000;
    let data: unknown;
    try { data = await env.FORECASTS.get(forecastKey, "json"); }
    catch (error) {
      console.error("Forecast read failed", error instanceof Error ? error.name : "unknown error");
      return outage("read_failed", now);
    }
    if (data === null) return outage("missing", now);
    if (!validSnapshot(data, now)) return outage("invalid", now);
    const grid = gridResult(data, location, now);
    const coast = coastResult(data, now);
    return json({version: 2, as_of: iso(now), model: data.model, grid, coast},
      grid.status === "unavailable" && coast.status === "unavailable" ? 503 : 200);
  }
};
