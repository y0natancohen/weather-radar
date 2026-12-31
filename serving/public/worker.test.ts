import {expect, test} from "bun:test";
import worker from "./worker";
import policies from "../thresholds.json";

const issue = Math.floor(Date.now() / 300000) * 300;
const station = {latitude: 32.058, longitude: 34.7588};
const city = {place: "home"};
const bounds = {
  west: 31.766293177417886, east: 37.86481324755301, south: 29.446865695093816, north: 34.531896600358266,
  image_size: 940, x0: 461, y0: 459, width: 4, height: 5
};
function matrix<T>(value: T) {
  return Array.from({length: bounds.height}, () => Array(bounds.width).fill(value) as T[]);
}
function snapshot(time = issue) {
  const shares = matrix([0, 0, 0.25, 0.75]);
  shares[4][0] = [1, 0, 0, 0];
  return {
    model: "coast84_motion25", issue_time: time, scan_time: time - 600,
    grid: bounds, coast_cell: [0, 4],
    intermediate: Object.fromEntries([5, 10, 20, 25, 35, 40, 45, 50, 55].map(h => [h, matrix(0.5)])),
    leads: [0, 15, 30, 60].map(minutes => {
      const wet = matrix(0.2);
      wet[4][0] = minutes === 0 ? 0.75 : 0.5;
      return {minutes, wet_probability: wet, wet_shares: minutes === 0 ? shares : [0.25, 0.25, 0.25, 0.25]};
    })
  };
}

function setup(initial: unknown = snapshot()) {
  const data = new Map<string, unknown>([["champion-coast84", initial]]);
  const reads: string[] = [];
  const writes: string[] = [];
  const env = {PUBLISH_KEY: "test-only", ASSETS: {fetch: async () => new Response(null)}, FORECASTS: {
    async get(key: string) {
      reads.push(key);
      if (initial instanceof Error) throw initial;
      return data.get(key) ?? null;
    },
    async put(key: string, value: string) {
      writes.push(key);
      data.set(key, JSON.parse(value));
    }
  }};
  const request = (path: string, options: RequestInit = {}) =>
    worker.fetch(new Request("https://example.org" + path, options), env);
  const forecast = (body: unknown = city) =>
    request("/api/forecast?version=2", {method: "POST", body: JSON.stringify(body)});
  const publish = (body: unknown, key = "champion") =>
    request("/publish/" + key, {method: "PUT", body: JSON.stringify(body), headers: {Authorization: "Bearer test-only"}});
  return {request, forecast, publish, data, reads, writes};
}

test("a single snapshot supplies both phone intensity and the matching station forecast", async () => {
  const {forecast, reads} = setup();
  const result = await (await forecast(station)).json();
  expect(reads).toEqual(["champion-coast84"]);
  expect(result.model).toBe("coast84_motion25");
  expect(result.grid.model).toBe(result.model);
  expect(result.coast.model).toBe(result.model);
  expect(result.grid.issued_at).toBe(result.coast.issued_at);
  const [now, ...future] = result.grid.forecasts;
  expect(now.probabilities).toEqual([0.25, 0.75, 0, 0, 0]);
  expect(now.rain_threshold).toBe(policies.grid.thresholds["0"]);
  expect(now.rain_signal).toBe(true);
  expect(result.coast.forecasts).toHaveLength(3);
  for (const [i, lead] of (["15", "30", "60"] as const).entries()) {
    expect(future[i].probabilities).toEqual([0.5, 0.125, 0.125, 0.125, 0.125]);
    expect(future[i].rain_threshold).toBe(policies.coast.thresholds[lead]);
    expect(result.coast.forecasts[i]).toEqual({
      lead_minutes: Number(lead), target_at: future[i].target_at, wet_probability: 0.5,
      rain_threshold: future[i].rain_threshold, rain_signal: future[i].rain_signal
    });
    expect(future[i].rain_signal).toBe(true);
  }
});

test("the station and city retain distinct wet intensity distributions at each lead", async () => {
  const data = snapshot();
  for (const row of data.leads.slice(1)) {
    const spatial = matrix([0, 1, 0, 0]);
    spatial[4][0] = [0, 0, 1, 0];
    row.wet_shares = spatial;
  }
  const {forecast, publish} = setup(null);
  expect((await publish(data)).status).toBe(204);
  const coast = await (await forecast(station)).json();
  const regional = await (await forecast(city)).json();
  for (const i of [1, 2, 3]) {
    expect(coast.grid.forecasts[i].probabilities).toEqual([0.5, 0, 0, 0.5, 0]);
    expect(regional.grid.forecasts[i].probabilities).toEqual([0.8, 0, 0.2, 0, 0]);
  }
});

test("only the matched station uses the new +30 cutoff", async () => {
  const data = snapshot();
  const lead = data.leads[2];
  lead.wet_probability[4][0] = 0.30;
  lead.wet_probability[0][3] = 0.30;
  const {forecast} = setup(data);
  const coast = await (await forecast(station)).json();
  const regional = await (await forecast(city)).json();
  expect(coast.grid.forecasts[2].rain_threshold).toBe(0.3092376181212507);
  expect(coast.grid.forecasts[2].rain_signal).toBe(false);
  expect(coast.coast.forecasts[1].rain_signal).toBe(false);
  expect(regional.grid.forecasts[2].rain_signal).toBe(true);
  lead.wet_probability[4][0] = policies.coast.thresholds["30"];
  expect((await (await forecast(station)).json()).grid.forecasts[2].rain_signal).toBe(true);
});

test("an exact threshold tie is wet for both station and regional predictions", async () => {
  const data = snapshot();
  data.leads[1].wet_probability[4][0] = policies.coast.thresholds["15"];
  data.leads[1].wet_probability[0][3] = policies.grid.thresholds["15"];
  const {forecast} = setup(data);
  for (const point of [city, station]) {
    const result = await (await forecast(point)).json();
    expect(result.grid.forecasts[1].rain_signal).toBe(true);
    expect(result.coast.forecasts[0].rain_signal).toBe(true);
  }
});

test("city uses its own cell and thresholds, outside coverage still has the station view", async () => {
  const {forecast} = setup();
  const inside = await (await forecast()).json();
  expect(inside.grid.forecasts[0].probabilities).toEqual([0.8, 0, 0, 0.05, 0.2 * 0.75]);
  expect(inside.grid.forecasts[1].rain_threshold).toBe(policies.grid.thresholds["15"]);
  const outside = await (await forecast({latitude: 0, longitude: 0})).json();
  expect(outside.grid.reason).toBe("outside_coverage");
  expect(outside.coast.forecasts).toHaveLength(3);
});

test("radar-only snapshots never invent station values or apply its thresholds", async () => {
  const {forecast} = setup({...snapshot(), coast_cell: null});
  const result = await (await forecast(station)).json();
  expect(result.grid.forecasts[1].rain_threshold).toBe(policies.grid.thresholds["15"]);
  expect(result.coast).toMatchObject({status: "unavailable", reason: "missing", forecasts: []});
  expect(result.coast.model).toBeUndefined();
  expect(result.grid.model).toBe(result.model);
});

test("station probabilities expire in both views at 15 minutes, other cells at 30", async () => {
  const {forecast} = setup(snapshot(issue - 900));
  const delayed = await (await forecast()).json();
  expect(delayed.grid.status).toBe("delayed");
  expect(delayed.coast.reason).toBe("expired");
  expect(delayed.coast.forecasts).toEqual([]);
  for (const response of [await forecast(station), await setup(snapshot(issue - 1800)).forecast()]) {
    expect(response.status).toBe(503);
    const result = await response.json();
    expect(result.grid.forecasts).toEqual([]);
    expect(result.grid.reason).toBe("expired");
    expect(result.grid.issued_at).toBeTruthy();
  }
});

test("only the publisher can write the configured champion and observations require an owner", async () => {
  const {request, publish, writes} = setup(null);
  expect((await request("/publish/champion", {method: "PUT"})).status).toBe(403);
  for (const key of ["grid", "coast"]) expect((await publish(snapshot(), key)).status).toBe(404);
  expect((await request("/api/observations", {method: "POST"})).status).toBe(401);
  expect((await publish(snapshot())).status).toBe(204);
  expect((await publish(snapshot())).status).toBe(204);
  expect((await publish(snapshot(issue - 1800))).status).toBe(400);
  const revised = snapshot();
  revised.leads[0].wet_probability[0][0] = 0.7;
  expect((await publish(revised)).status).toBe(409);
  expect((await publish(snapshot(issue - 300))).status).toBe(409);
  expect(writes).toEqual(["champion-coast84"]);
});

test("invalid snapshots cannot replace or impersonate the active champion", async () => {
  const good = snapshot();
  const {request, publish, writes} = setup(null);
  const malformed = await request("/publish/champion", {
    method: "PUT", body: "{", headers: {Authorization: "Bearer test-only"}
  });
  expect(malformed.status).toBe(400);
  const first = good.leads[0];
  for (const patch of [
    {model: "tel_aviv_unified_v1"}, {model: "regional_phase64_horizons"}, {coast_cell: [1, 4]}, {coast_cell: [0, 5]}, {private: true},
    {grid: {...bounds, west: 32}}, {grid: {...bounds, image_size: 941}},
    {grid: {...bounds, width: 5}}, {grid: {...bounds, north: bounds.south}},
    {issue_time: issue + 1, scan_time: issue - 599}, {scan_time: issue}, snapshot(issue + 600),
    {intermediate: undefined}, {intermediate: {}}, {intermediate: {...good.intermediate, "5": [[0.4]]}},
    {intermediate: {...good.intermediate, "55": matrix(-1)}}, {intermediate: {...good.intermediate, debug: matrix(1)}},
    {leads: good.leads.slice(1)}, {leads: [...good.leads].reverse()},
    ...[{wet_probability: [[0.1]]}, {wet_probability: matrix(1.1)}, {wet_shares: matrix([1,0,1,0])},
      {wet_shares: [0,0,0,-1]}, {private: "private"}].map(row => ({leads: [{...first, ...row}, ...good.leads.slice(1)]}))
  ]) {
    const invalid = {...good, ...patch};
    expect((await publish(invalid)).status).toBe(400);
    const response = await setup(invalid).forecast();
    expect(response.status).toBe(503);
    expect((await response.json()).grid.forecasts).toEqual([]);
  }
  expect(writes).toEqual([]);
});

test("missing snapshots and storage failures return a structured outage", async () => {
  for (const [input, reason] of [[null, "missing"], [new Error("Storage unavailable"), "read_failed"]] as const) {
    const response = await setup(input).forecast();
    expect(response.status).toBe(503);
    const result = await response.json();
    expect(result.grid.reason).toBe(reason);
    expect(result.coast.reason).toBe(reason);
  }
});

test("regional and matched Coast expiry use the original issue until a newer publication", async () => {
  const start = Date.parse("2026-12-18T05:40:00Z") / 1000;
  const {forecast, publish} = setup(snapshot(start));
  const original = Date.now;
  try {
    for (const age of [360, 361, 899, 900, 1799, 1800, 3600]) {
      Date.now = () => (start + age) * 1000;
      for (const point of [city, station]) {
        const response = await forecast(point);
        const body = await response.json();
        const expired = age >= (point === station ? 900 : 1800);
        const valid = age > 360 ? "delayed" : "fresh";
        expect(response.status).toBe(expired ? 503 : 200);
        expect(body.grid.status).toBe(expired ? "unavailable" : valid);
        expect(body.coast.status).toBe(age >= 900 ? "unavailable" : valid);
        for (const view of [body.grid, body.coast]) {
          expect(view.issued_at).toBe("2026-12-18T05:40:00.000Z");
          if (view.status === "unavailable") expect(view).toMatchObject({reason: "expired", forecasts: []});
        }
      }
    }
    expect((await publish(snapshot(start + 3600))).status).toBe(204);
    for (const point of [city, station]) {
      const response = await forecast(point);
      expect(response.status).toBe(200);
      const body = await response.json();
      for (const view of [body.grid, body.coast]) {
        expect(view).toMatchObject({status: "fresh", issued_at: "2026-12-18T06:40:00.000Z"});
      }
    }
  } finally {
    Date.now = original;
  }
});

test("the nine intermediate rows use the selected cell, conditional mass and its own decision policy", async () => {
  const data = snapshot();
  data.intermediate[5][4][0] = policies.coast.thresholds["5"];
  data.intermediate[5][0][3] = policies.grid.thresholds["5"];
  const {forecast} = setup(data);
  for (const [point, policy] of [[station, policies.coast], [city, policies.grid]] as const) {
    const {grid} = await (await forecast(point)).json();
    expect(grid.forecasts).toHaveLength(4);
    expect(grid.intermediate.map((r: {lead_minutes: number}) => r.lead_minutes)).toEqual([5, 10, 20, 25, 35, 40, 45, 50, 55]);
    const first = grid.intermediate[0];
    const wet = policy.thresholds["5"];
    expect(first.rain_signal).toBe(true);
    expect(first.rain_threshold).toBe(wet);
    expect(first.target_at).toBe(new Date((issue + 300) * 1000).toISOString());
    expect(first.probabilities[0]).toBe(1 - wet);
    const expected = point === station ? [13/16, 1/16, 1/16, 1/16] : [1/12, 1/12, 1/4, 7/12];
    expected.forEach((share, i) => expect(first.probabilities[i + 1]).toBeCloseTo(wet * share, 12));
  }
});

test("motion rain between dry anchors retains the conditional intensity mix", async () => {
  const data = snapshot();
  data.leads[0].wet_probability[4][0] = 0;
  data.leads[1].wet_probability[4][0] = 0;
  const result = await (await setup(data).forecast(station)).json();
  const p = result.grid.intermediate[0].probabilities;
  expect(p[0]).toBe(.5);
  expect(p[1]).toBeCloseTo(.375, 12);
  expect(p[4]).toBeCloseTo(1/24, 12);
});

test("each regional and Coast decision includes the cutoff and excludes its predecessor", async () => {
  for (const step of [-1n, 0n, 1n]) {
    const data = snapshot();
    for (const [policy, x, y] of [[policies.grid, 3, 0], [policies.coast, 0, 4]] as const) {
      for (const [lead, cutoff] of Object.entries(policy.thresholds)) {
        const value = new Float64Array([cutoff]);
        new BigUint64Array(value.buffer)[0] += step;
        const anchor = data.leads.find(r => r.minutes === Number(lead));
        const matrix = anchor ? anchor.wet_probability : data.intermediate[lead];
        matrix[y][x] = value[0];
      }
    }
    const {forecast} = setup(data);
    for (const [point, policy] of [[city, policies.grid], [station, policies.coast]] as const) {
      const {grid} = await (await forecast(point)).json();
      const rows = [...grid.forecasts, ...grid.intermediate];
      expect(rows).toHaveLength(13);
      for (const [lead, cutoff] of Object.entries(policy.thresholds)) {
        const row = rows.find(r => r.lead_minutes === Number(lead));
        expect(row.rain_threshold).toBe(cutoff);
        expect(row.rain_signal).toBe(step >= 0n);
      }
    }
  }
});

test("old browser tabs cannot label peak rates with the accumulation legend", async () => {
  const {request, reads} = setup();
  const post = (headers: HeadersInit) => request("/api/forecast?version=2", {
    method: "POST", headers, body: JSON.stringify(city)
  });
  for (const headers of [{Origin: "https://example.org"}, {"Sec-Fetch-Site": "same-origin"}]) {
    const res = await post(headers);
    expect(res.status).toBe(409);
    expect((await res.json()).error.message).toContain("Reload");
  }
  expect(reads).toHaveLength(0);
  expect((await post({Origin: "https://example.org", "X-Rain-Scale": "peak3-v1"})).status).toBe(409);
  expect((await post({Origin: "https://example.org", "X-Rain-Scale": "peak3-v2"})).status).toBe(200);
});
