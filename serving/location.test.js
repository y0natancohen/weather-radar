import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");

function openPage() {
  const timers = new Map();
  const nodes = new Map();
  const positions = [];
  const forecasts = [];

  function getElementById(id) {
    if (!nodes.has(id)) {
      nodes.set(id, {
        addEventListener(event, callback) { this[event] = callback; },
        setAttribute() {}
      });
    }
    return nodes.get(id);
  }
  runInNewContext(app, {
    document: {getElementById, addEventListener() {}},
    window: {isSecureContext: true},
    navigator: {geolocation: {getCurrentPosition(success, error) { positions.push({success, error}); }}},
    localStorage: {getItem() { return "current"; }, setItem() {}},
    fetch: (_, {body}) => {
      forecasts.push(JSON.parse(body));
      return new Promise(() => {});
    },
    setInterval() {},
    setTimeout(callback, delay) { timers.set(callback, delay); return callback; },
    clearTimeout(callback) { timers.delete(callback); },
    AbortController
  });
  function advance(ms) {
    for (const [callback, delay] of timers) {
      if (delay <= ms) {
        timers.delete(callback);
        callback();
      }
    }
  }
  return {getElementById, positions, forecasts, advance};
}

test("a pending location prompt offers a retry and ignores its late result", async () => {
  const {getElementById, positions, forecasts, advance} = openPage();
  advance(30000);
  await Bun.sleep(0);
  expect(getElementById("retry").hidden).toBe(false);
  expect(getElementById("notice").textContent).toMatch(/location/i);

  getElementById("retry").click();
  positions[0].success({coords: {latitude: 1, longitude: 2}});
  positions[1].success({coords: {latitude: 3, longitude: 4}});
  await Bun.sleep(0);
  expect(forecasts).toEqual([{latitude: 3, longitude: 4}]);
  expect(getElementById("notice").textContent).toMatch(/loading.*forecast/i);
});

test("switching to Home during a location lookup keeps the home forecast selected", async () => {
  const {getElementById, positions, forecasts} = openPage();
  getElementById("home").click();
  positions[0].success({coords: {latitude: 1, longitude: 2}});
  await Bun.sleep(0);
  expect(forecasts).toEqual([{place: "home"}]);
  expect(getElementById("notice").textContent).toMatch(/home forecast/i);
});

test.each([
  [1, /permission/i],
  [2, /location services/i],
  [3, /more time/i],
])("location error %i explains how to recover", async (code, expected) => {
  const {getElementById, positions, forecasts, advance} = openPage();
  positions[0].error({code});
  await Bun.sleep(0);
  advance(30000);
  await Bun.sleep(0);
  expect(getElementById("notice").textContent).toMatch(expected);
  expect(getElementById("retry").hidden).toBe(false);
  expect(forecasts).toEqual([]);
});
