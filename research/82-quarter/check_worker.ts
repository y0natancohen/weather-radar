import assert from "node:assert/strict";
import {resolve} from "node:path";

const folder = resolve(process.argv[2], "reader82");
const {default: worker} = await import(resolve(folder, "serving/public/worker.ts"));
const cases = await Bun.file(resolve(folder, "tests.json")).json();
let count = 0, diff = 0;
for (const {snapshot, phones} of cases) {
  Date.now = () => 1000 * (snapshot.issue_time + 120);
  const kv = new Map();
  const env = {
    PUBLISH_KEY: "offline",
    FORECASTS: {
      async put(key: string, value: string) { kv.set(key, JSON.parse(value)); },
      async get(key: string) { return kv.get(key) ?? null; }
    }
  };
  const request = (path: string, body: unknown, method = "POST") =>
    worker.fetch(new Request("https://example.org" + path, {
      headers: {Authorization:"Bearer offline"}, method, body: JSON.stringify(body)
    }), env);
  for (let n = 0; n < 2; n++) {
    assert.equal((await request("/publish/champion", snapshot, "PUT")).status, 204);
  }
  assert.deepEqual([...kv.keys()], ["champion-quarter82"]);
  for (const [i, point] of [{latitude:32.058, longitude:34.7588}, {place:"home"}].entries()) {
    const res = await request("/api/forecast?version=2", point);
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.model, "quarter82_spatial");
    for (const key of ["forecasts", "intermediate"]) {
      const actual = data.grid[key];
      assert.equal(actual.length, phones[i][key].length);
      for (const [j,row] of actual.entries()) {
        const expected = phones[i][key][j];
        for (const field of ["lead_minutes","rain_signal","rain_threshold"]) {
          assert.equal(row[field], expected[field]);
        }
        assert.equal(row.probabilities.length, 5);
        row.probabilities.forEach((p:number,k:number) => {
          diff = Math.max(diff, Math.abs(p - expected.probabilities[k]));
        });
        count++;
      }
    }
  }
}
assert.equal(count, 78);
assert.ok(diff < 1e-12);
console.log({count,diff});
