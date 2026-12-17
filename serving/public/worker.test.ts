import {expect, test} from "bun:test";
import worker from "./worker";

const issue = Math.floor(Date.now() / 300000) * 300;
const grid = {
  issue_time: issue, scan_time: issue - 600,
  grid: {west: 34, east: 35, south: 31, north: 33, image_size: 1, x0: 0, y0: 0, width: 1, height: 1},
  leads: [0, 15, 30, 60].map(minutes => ({minutes, wet_shares: [0.25, 0.25, 0.25, 0.25], wet_probability: [[0.2]]}))
};
const coast = {issue_time: issue, leads: [15, 30, 60].map(lead_minutes => ({lead_minutes, wet_probability: 0.5}))};

function setup(failedReads: string[] = []) {
  const data = new Map<string, unknown>([["grid", grid], ["coast", coast]]);
  const env = {PUBLISH_KEY: "test-only", FORECASTS: {
    async get(key: string) {
      if (failedReads.includes(key)) throw new Error("Storage unavailable");
      return data.get(key) ?? null;
    },
    async put(key: string, value: string) {data.set(key, JSON.parse(value));}
  }};
  const request = (path: string, options: RequestInit = {}) =>
    worker.fetch(new Request("https://example.org" + path, options), env);
  const forecast = (body: unknown = {place: "home"}) => request("/api/forecast", {method: "POST", body: JSON.stringify(body)});
  return {request, forecast, data};
}

test("Now uses the selected cell's rain intensity distribution", async () => {
  const {data, forecast} = setup();
  const now = {...grid.leads[0], wet_shares: [[[0, 0, 0.25, 0.75]]], wet_probability: [[0.75]]};
  data.set("grid", {...grid, leads: [now, ...grid.leads.slice(1)]});
  const result = await (await forecast()).json();
  expect(result.grid.forecasts[0].probabilities).toEqual([0.25, 0, 0, 0.1875, 0.5625]);
  expect(result.grid.forecasts[1].probabilities).toEqual([0.8, 0.05, 0.05, 0.05, 0.05]);
});

test("city forecast and outside-coverage requests preserve independent products", async () => {
  const {forecast} = setup();
  const inside = await (await forecast()).json();
  expect(inside.grid.forecasts[0].probabilities).toEqual([0.8, 0.05, 0.05, 0.05, 0.05]);
  const outside = await (await forecast({latitude: 0, longitude: 0})).json();
  expect(outside.grid.reason).toBe("outside_coverage");
  expect(outside.coast.forecasts).toHaveLength(3);
});

test("expired forecasts keep the issue time and hide expired values", async () => {
  const {data, forecast} = setup();
  data.set("coast", {...coast, issue_time: issue - 900});
  expect((await forecast()).status).toBe(200);
  data.set("grid", {...grid, issue_time: issue - 1800});
  const response = await forecast();
  expect(response.status).toBe(503);
  const result = await response.json();
  expect(result.grid.forecasts).toEqual([]);
  expect(result.coast.forecasts).toEqual([]);
  expect(result.grid.issued_at).toBeTruthy();
});

test("only the publisher can upload and observations require an owner session", async () => {
  const {request} = setup();
  expect((await request("/publish/grid", {method: "PUT"})).status).toBe(403);
  expect((await request("/publish/grid", {method: "PUT", body: JSON.stringify(grid), headers: {Authorization: "Bearer test-only"}})).status).toBe(204);
  expect((await request("/api/observations", {method: "POST"})).status).toBe(401);
});

test.each([["grid"], ["coast"]])("a failed %s read preserves the other forecast", async kind => {
  const response = await setup([kind]).forecast();
  expect(response.status).toBe(200);
  const result = await response.json();
  expect(result[kind].reason).toBe("read_failed");
  expect(result[kind === "grid" ? "coast" : "grid"].status).toBe("fresh");
});

test("both failed reads return a structured outage", async () => {
  const response = await setup(["grid", "coast"]).forecast();
  expect(response.status).toBe(503);
  const result = await response.json();
  expect(result.grid.reason).toBe("read_failed");
  expect(result.coast.reason).toBe("read_failed");
});

test("model-specific signals preserve the original probabilities", async () => {
  const {data, forecast} = setup();
  data.set("grid", {...grid, model: "regional_phase59_smooth"});
  data.set("coast", {...coast, model: "coast_motion_25_v1"});
  const result = await (await forecast()).json();
  expect(result.grid.forecasts[0].rain_signal).toBe(true);
  expect(result.grid.forecasts[0].probabilities[0]).toBe(0.8);
  expect(result.coast.forecasts.map((row: {rain_signal: boolean}) => row.rain_signal)).toEqual([false, true, true]);
  const threshold = result.coast.forecasts[0].rain_threshold;
  data.set("coast", {...coast, model: "coast_motion_25_v1", leads:
    coast.leads.map(row => ({...row, wet_probability: threshold}))});
  expect((await (await forecast()).json()).coast.forecasts[0].rain_signal).toBe(true);
  data.set("coast", {...coast, model: "coast_phase51_full_strength", leads:
    coast.leads.map(row => ({...row, rain_signal: true, rain_threshold: 0.01}))});
  const old = (await (await forecast()).json()).coast.forecasts[0];
  expect(old.wet_probability).toBe(.5);
  expect(old.rain_signal).toBeUndefined();
  expect(old.rain_threshold).toBeUndefined();
  data.set("grid", {...grid, model: "different"});
  expect((await (await forecast()).json()).grid.forecasts[0].rain_signal).toBeUndefined();
});
