import {isOwner, openOwnerSession, type OwnerEnv} from "./owner";
export {WeatherOwner} from "./weather-owner";
import {renderPage} from "./page";
import {apiError, isPrivateApi, privateApi} from "./private-api";

import policies from "../thresholds.json";

function decision(product: keyof typeof policies, model: string | undefined, lead: number, wet: number) {
  const policy = policies[product];
  if (model !== policy.model) return {};
  const thresholds: Record<string, number> = policy.thresholds;
  const threshold = thresholds[String(lead)];
  if (!Number.isFinite(threshold)) throw new Error("Unknown decision horizon");
  return {rain_threshold: threshold, rain_signal: wet >= threshold};
}

type Bounds = {
  west: number; east: number; north: number; south: number; image_size: number;
  x0: number; y0: number; width: number; height: number;
};
type Grid = {
  model?: string;
  issue_time: number; scan_time: number; grid: Bounds;
  leads: {minutes: number; wet_shares: number[] | number[][][]; wet_probability: number[][]}[];
};
type Coast = {model?: string; issue_time: number; leads: {lead_minutes: number; wet_probability: number}[]};
type Point = {latitude: number; longitude: number};
type Store = {
  get(key: string, type: "json"): Promise<unknown>;
  put(key: string, value: string): Promise<void>;
};
type FetchBinding = {fetch(request: Request): Promise<Response>};
type Env = OwnerEnv & {FORECASTS: Store; PUBLISH_KEY?: string; ASSETS: FetchBinding; WEATHER_BRIDGE_KEY?: string};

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

function status(issue: number | undefined, now: number, expiry: number) {
  if (!issue || issue > now || now - issue >= expiry) return "unavailable";
  return now - issue > 360 ? "delayed" : "fresh";
}

function gridResult(data: Grid | null, location: Point, now: number) {
  const state = status(data?.issue_time, now, 1800);
  const base = {status: state, issued_at: data ? iso(data.issue_time) : null,
    reason: data && state === "unavailable" ? "expired" : undefined, forecasts: []};
  if (!data || state === "unavailable") return base;
  const b = data.grid;
  const mercator = (lat: number) => Math.asinh(Math.tan(lat * Math.PI / 180));
  const x = Math.floor((location.longitude - b.west) / (b.east - b.west) * b.image_size) - b.x0;
  const y = Math.floor((mercator(b.north) - mercator(location.latitude)) /
    (mercator(b.north) - mercator(b.south)) * b.image_size) - b.y0;
  if (!(x >= 0 && x < b.width && y >= 0 && y < b.height)) {
    return {...base, status: "unavailable", reason: "outside_coverage"};
  }
  return {...base, scan_at: iso(data.scan_time), forecasts: data.leads.map(row => {
    const wet = row.wet_probability[y][x];
    const shares = row.wet_shares;
    const mix = Array.isArray(shares[0]) ? (shares as number[][][])[y][x] : shares as number[];
    return {...decision('grid', data.model, row.minutes, wet), lead_minutes: row.minutes, target_at: iso(data.issue_time + row.minutes * 60),
      probabilities: [1 - wet, ...mix.map(share => share * wet)]};
  })};
}

function coastResult(data: Coast | null, now: number) {
  const state = status(data?.issue_time, now, 900);
  return {status: state, issued_at: data ? iso(data.issue_time) : null,
    reason: data && state === "unavailable" ? "expired" : undefined,
    forecasts: data && state !== "unavailable" ? data.leads.map(row => ({
      lead_minutes: row.lead_minutes, wet_probability: row.wet_probability,
      ...decision("coast", data.model, row.lead_minutes, row.wet_probability), target_at: iso(data.issue_time + row.lead_minutes * 60)
    })) : []};
}

async function readProduct<T>(kind: string, read: () => Promise<T>) {
  try {
    return await read();
  } catch (error) {
    console.error("Forecast read failed", kind, error instanceof Error ? error.name : "unknown error");
    return {status: "unavailable", reason: "read_failed", issued_at: null, forecasts: []};
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const path = new URL(request.url).pathname;
    if (request.method === "PUT" && (path === "/publish/grid" || path === "/publish/coast")) {
      if (!env.PUBLISH_KEY || request.headers.get("Authorization") !== "Bearer " + env.PUBLISH_KEY) {
        return new Response(null, {status: 403});
      }
      const key = path.slice("/publish/".length);
      const body = await request.text();
      const data = JSON.parse(body);
      if (!Number.isSafeInteger(data.issue_time) || !Array.isArray(data.leads)) {
        return json({error: "Invalid snapshot"}, 400);
      }
      await env.FORECASTS.put(key, body);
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
    let input: unknown;
    try { input = await request.json(); }
    catch { return json({error: {message: "Invalid JSON."}}, 400); }
    const location = point(input);
    if (!location) return json({error: {message: "Invalid forecast location."}}, 400);
    const now = Date.now() / 1000;
    const [grid, coast] = await Promise.all([
      readProduct("grid", async () => gridResult(await env.FORECASTS.get("grid", "json") as Grid | null, location, now)),
      readProduct("coast", async () => coastResult(await env.FORECASTS.get("coast", "json") as Coast | null, now))
    ]);
    return json({version: 2, as_of: iso(now), grid, coast},
      grid.status === "unavailable" && coast.status === "unavailable" ? 503 : 200);
  }
};
