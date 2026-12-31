import assert from "node:assert/strict";
import {resolve} from "node:path";

const root = process.argv[2];
const {default: worker} = await import(resolve(process.argv[3], "public/worker.ts"));
const forecasts = new Map<string, unknown>();
const env = {
  PUBLISH_KEY: "offline",
  FORECASTS: {
    async put(key: string, value: string) { forecasts.set(key, JSON.parse(value)); },
    async get(key: string) { return forecasts.get(key) ?? null; }
  }
};
const request = (path: string, body: unknown, method: string) =>
  worker.fetch(new Request("https://example.org" + path, {
    headers: {Authorization: "Bearer offline"}, method, body: JSON.stringify(body)
  }), env);

let count = 0;
let maximum = 0;
const cases = await Bun.file(resolve(root, "cases.jsonl")).text();
for (const line of cases.trim().split("\n")) {
  const [snapshot, expected] = JSON.parse(line);
  Date.now = () => 1000 * (snapshot.issue_time + 120);
  assert.equal((await request("/publish/champion", snapshot, "PUT")).status, 204);
  const response = await request("/api/forecast?version=2", {latitude: 32.058, longitude: 34.7588}, "POST");
  assert.equal(response.status, 200);
  const result = await response.json();
  assert.equal(result.model, snapshot.model);
  const all = [...result.grid.forecasts, ...result.grid.intermediate].sort((a,b) => a.lead_minutes - b.lead_minutes);
  assert.equal(all.length, 13);
  for (const [j, row] of all.entries()) {
    for (const key of ["lead_minutes", "rain_signal", "rain_threshold"]) assert.equal(row[key], expected[j][key]);
    assert.equal(row.probabilities.length, 5);
    row.probabilities.forEach((p: number, i: number) => {
      maximum = Math.max(maximum, Math.abs(p - expected[j].probabilities[i]));
    });
    count++;
  }
}
assert.equal(count, 1217 * 13);
assert.ok(maximum < 1e-12);
console.log({count, maximum});
