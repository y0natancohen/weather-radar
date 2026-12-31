import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const bars = readFileSync(new URL("./bars.js", import.meta.url), "utf8");
const app = readFileSync(new URL("./app.js", import.meta.url), "utf8");

function openPage({owner = false, response, now = Date.now} = {}) {
  class BrowserDate extends Date {
    static now() { return now(); }
  }
  const timers = new Map();
  let refresh;
  const nodes = new Map();
  const positions = [];
  const forecasts = [];
  const paths = [];

  function createElement() {
    return {
      children: [],
      attributes: {},
      style: {},
      append(...children) { this.children.push(...children); },
      querySelectorAll() { return []; },
      replaceChildren() { this.children = []; },
      addEventListener(event, callback) { this[event] = callback; },
      setAttribute(key, value) { this.attributes[key] = value; }
    };
  }

  function getElementById(id) {
    if (!nodes.has(id)) {
      nodes.set(id, createElement());
    }
    return nodes.get(id);
  }
  getElementById("outlook-heading").textContent = "The next hour";
  const body = {
    hasAttribute: key => owner && key === "data-owner",
    dataset: {},
    style: {
      setProperty(key, value) { this[key] = value; },
      removeProperty(key) { delete this[key]; }
    }
  };
  const document = {
    getElementById, createElement, createTextNode: text => text, body, hidden: false,
    addEventListener(name, callback) { this[name] = callback; }
  };
  runInNewContext(bars + "\n" + app, {
    ResizeObserver: class { observe() {} },
    document,
    window: {isSecureContext: true},
    navigator: {geolocation: {getCurrentPosition(success, error, options) { positions.push({success, error, options}); }}},
    localStorage: {getItem() { return "current"; }, setItem() {}},
    fetch: (path, {body, headers}) => {
      expect(headers["X-Rain-Scale"]).toBe("peak3-v2");
      paths.push(path);
      forecasts.push(JSON.parse(body));
      return response ? Promise.resolve(Array.isArray(response) ? response.shift() : response) : new Promise(() => {});
    },
    setInterval(callback) { refresh = callback; },
    setTimeout(callback, delay) { timers.set(callback, delay); return callback; },
    clearTimeout(callback) { timers.delete(callback); },
    AbortController, Date: BrowserDate
  });
  function advance(ms) {
    for (const [callback, delay] of timers) {
      if (delay <= ms) {
        timers.delete(callback);
        callback();
      }
    }
  }
  function setHidden(hidden) {
    document.hidden = hidden;
    document.visibilitychange();
  }
  return {body, getElementById, positions, forecasts, paths, advance, refresh, setHidden};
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
  const {getElementById, positions, forecasts, paths} = openPage();
  getElementById("home").click();
  positions[0].success({coords: {latitude: 1, longitude: 2}});
  await Bun.sleep(0);
  expect(forecasts).toEqual([{place: "home"}]);
  expect(paths).toEqual(["/api/forecast?version=2"]);
  expect(getElementById("notice").textContent).toMatch(/home forecast/i);
});

test.each([
  [1, /permission/i],
  [2, /location services/i],
  [3, /more time/i],
])("location error %i explains how to recover", async (code, expected) => {
  const {getElementById, positions, forecasts, advance} = openPage();
  positions[0].error({code});
  if (code !== 1) {
    expect(positions).toHaveLength(2);
    positions[1].error({code});
  } else {
    expect(positions).toHaveLength(1);
  }
  await Bun.sleep(0);
  advance(30000);
  await Bun.sleep(0);
  expect(getElementById("notice").textContent).toMatch(expected);
  expect(getElementById("retry").hidden).toBe(false);
  expect(forecasts).toEqual([]);
});

test("a second tap keeps the first lookup alive and a temporary failure gets one fresh fix", async () => {
  const {positions, forecasts, getElementById} = openPage();
  getElementById("current").click();
  expect(positions).toHaveLength(1);
  positions[0].error({code: 2});
  expect(positions).toHaveLength(2);
  expect(positions[1].options.enableHighAccuracy).toBe(true);
  expect(positions[1].options.maximumAge).toBe(0);
  positions[1].success({coords: {latitude: 3, longitude: 4, accuracy: 20}, timestamp: Date.now()});
  await Bun.sleep(0);
  expect(forecasts).toEqual([{latitude: 3, longitude: 4}]);
});

test("a late failure after Home or a deadline cannot start another location lookup", async () => {
  for (const action of ["home", "timeout"]) {
    const {positions, getElementById, advance} = openPage();
    if (action === "home") getElementById("home").click();
    else advance(30000);
    await Bun.sleep(0);
    positions[0].error({code: 2});
    expect(positions).toHaveLength(1);
  }
});

test("expired owner session offers reauthorization and never fetches the public city as Home", async () => {
  const {getElementById, paths} = openPage({owner: true, response: new Response(null, {status: 401})});
  getElementById("home").click();
  await Bun.sleep(0);
  expect(paths).toEqual(["/api/owner-forecast"]);
  expect(getElementById("owner-reconnect").hidden).toBe(false);
  expect(getElementById("notice").textContent).toContain("Owner access has expired");
  expect(getElementById("result").hidden).toBe(true);
});

test("phone forecast shows its issue time and colors the page from the current grid probabilities", async () => {
  const issue = "2026-12-13T01:05:00Z";
  const forecasts = [0, 15, 30, 60].map(lead_minutes => ({
    lead_minutes,
    target_at: new Date(Date.parse(issue) + lead_minutes * 60000).toISOString(),
    probabilities: lead_minutes === 0 ? [1, 0, 0, 0, 0] : [0.997, 0.003, 0, 0, 0]
  }));
  const response = Response.json({
    version: 2, as_of: "2026-12-13T01:07:00Z",
    grid: {status: "fresh", scan_at: issue, issued_at: issue, forecasts},
    coast: {status: "fresh", issued_at: issue, forecasts: forecasts.slice(1).map((row, i) => ({
      target_at: row.target_at, wet_probability: i === 0 ? 0.03 : 0.003
    }))}
  });
  const {body, getElementById, positions} = openPage({response, now: () => Date.parse(issue)});
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: Date.now()});
  await Bun.sleep(0);

  expect(body.style["--rain"]).toBe("0%");
  expect(body.dataset.rainTheme).toBe("light");
  expect(getElementById("issue").textContent).toBe("03:05");
  expect(getElementById("issue").dateTime).toBe(issue);
  expect(getElementById("result").hidden).toBe(false);
  const [now, next] = getElementById("chart").children;
  expect(now.children[0].children[1].textContent).toBe("0% rain");
  expect(next.children[0].children[1].textContent).toBe("<1% rain");
  expect(now.children[1].children[0].title).toBe("100% dry");
  expect(next.children[1].children[0].title).toBe(">99% dry");
  expect(next.children[1].attributes["aria-label"]).toContain("Very light <1%");
});

test.each(["fresh", "delayed"])("only a fresh wet forecast sets a dark background (%s)", async status => {
  const issued = "2026-12-13T01:05:00Z";
  const forecasts = [0, 15, 30, 60].map(lead_minutes => ({
    lead_minutes,
    target_at: new Date(Date.parse(issued) + lead_minutes * 60000).toISOString(),
    probabilities: [0.1, 0.9, 0, 0, 0]
  }));
  const response = Response.json({
    version: 2, model: "fixture_champion", as_of: status === "fresh" ? issued : "2026-12-13T01:15:00Z",
    grid: {status, issued_at: issued, forecasts}
  });
  const {body, positions, getElementById} = openPage({response, now: () => Date.parse(issued)});
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: Date.now()});
  await Bun.sleep(0);
  expect(getElementById("result").hidden).toBe(false);
  expect(body.dataset.forecastModel).toBe("fixture_champion");
  expect(getElementById("notice").hidden).toBe(status === "fresh");
  if (status === "delayed") expect(getElementById("notice").textContent).toContain("delayed");
  expect(body.dataset.rainTheme).toBe(status === "fresh" ? "dark" : undefined);
  expect(body.style["--rain"]).toBe(status === "fresh" ? "90%" : undefined);

  getElementById("current").click();
  expect(body.dataset.forecastModel).toBeUndefined();
  expect(body.dataset.rainTheme).toBeUndefined();
  expect(body.style["--rain"]).toBeUndefined();
});

test("fresh Coast data cannot mask an unavailable location forecast", async () => {
  const response = Response.json({
    version: 2, as_of: "2026-12-13T01:05:00Z",
    grid: {status: "unavailable", reason: "outside_coverage"},
    coast: {status: "fresh", forecasts: [{target_at: "2026-12-13T01:20:00Z", wet_probability: 0.03}]}
  });
  const {getElementById, positions} = openPage({response});
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: Date.now()});
  await Bun.sleep(0);

  expect(getElementById("result").hidden).toBe(true);
  expect(getElementById("notice").hidden).toBe(false);
  expect(getElementById("notice").textContent).toBe("This location is outside radar coverage.");
  expect(getElementById("retry").hidden).toBe(false);
});

test.each(["fresh", "delayed"])("only timely decisions signal rain (%s)", async status => {
  const issue = "2026-12-13T01:05:00Z";
  const forecasts = [0, 15, 30, 60].map(lead_minutes => ({
    lead_minutes, rain_signal: lead_minutes !== 30,
    target_at: new Date(Date.parse(issue) + lead_minutes * 60000).toISOString(),
    probabilities: [.8, .05, .05, .05, .05]
  }));
  const response = Response.json({version: 2, as_of: issue, grid: {status, issued_at: issue, forecasts}});
  const {positions, getElementById} = openPage({response, now: () => Date.parse(issue)});
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: Date.now()});
  await Bun.sleep(0);
  const labels = getElementById("chart").children.map(row => row.children[0].children[1].textContent);
  expect(labels[0]).toBe(status === "fresh" ? "Rain signal · 20% chance" : "20% rain");
  expect(labels[2]).toBe("20% rain");
});

test("an expired forecast clears and recovers on the next automatic check", async () => {
  const issued = "2026-12-18T06:45:00Z";
  const forecasts = [0, 15, 30, 60].map(lead_minutes => ({
    lead_minutes, target_at: new Date(Date.parse(issued) + lead_minutes * 60000).toISOString(),
    probabilities: [1, 0, 0, 0, 0]
  }));
  let now = Date.parse(issued);
  const {positions, getElementById, refresh} = openPage({now: () => now, response: [
    Response.json({version: 2, as_of: issued, grid: {
      status: "unavailable", reason: "expired", issued_at: "2026-12-18T05:40:00Z", forecasts: []
    }}, {status: 503}),
    Response.json({version: 2, as_of: issued, grid: {status: "fresh", issued_at: issued, forecasts}})
  ]});
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: now});
  await Bun.sleep(0);
  expect(getElementById("result").hidden).toBe(true);
  expect(getElementById("notice").textContent).toMatch(/temporarily unavailable.*07:40.*expired.*retry automatically/);
  expect(getElementById("retry").hidden).toBe(false);
  now += 60000;
  refresh();
  positions[1].success({coords: {latitude: 3, longitude: 4}, timestamp: now});
  await Bun.sleep(0);
  expect(getElementById("result").hidden).toBe(false);
  expect(getElementById("notice").hidden).toBe(true);
  expect(getElementById("retry").hidden).toBe(true);
  expect(getElementById("issue").textContent).toBe("08:45");
});

const issueTime = Date.parse("2026-12-13T11:50:00Z");
const minute = 60000;
function forecastData(status = "fresh", checked = issueTime + 20000) {
  const probabilities = [
    [1, 0, 0, 0, 0], [.1, .3, .15, .3, .15],
    [.4, .2, .1, .2, .1], [.6, 0, .1, .1, .2]
  ];
  const forecasts = [0, 15, 30, 60].map((lead_minutes, i) => ({
    lead_minutes, probabilities: probabilities[i], rain_signal: true,
    target_at: new Date(issueTime + lead_minutes * minute).toISOString()
  }));
  return {
    version: 2, as_of: new Date(checked).toISOString(),
    grid: {status, issued_at: new Date(issueTime).toISOString(), forecasts}
  };
}

async function homeForecast(now, data = forecastData()) {
  const page = openPage({response: Response.json(data), now});
  page.getElementById("home").click();
  await Bun.sleep(0);
  return page;
}

test("a delayed 13:50 issue starts at the phone's 14:05 minute and keeps exact targets", async () => {
  const {getElementById} = await homeForecast(() => issueTime + 15 * minute + 42000, forecastData("delayed", issueTime + 15 * minute));
  const chart = getElementById("chart").children;
  expect(getElementById("issue").textContent).toBe("13:50");
  expect(getElementById("outlook-heading").textContent).toBe("The next hour");
  expect(chart.map(row => row.children[0].children[0].textContent)).toEqual(["Now · 14:05", "14:20", "14:35", "14:50"]);
  expect(chart.map(row => row.children[0].children[1].textContent)).toEqual(["90% rain", "60% rain", "50% rain", "40% rain"]);
  expect(chart.every(row => row.children[0].children.length === 2)).toBe(true);
  expect(chart[2].children[1].attributes["aria-label"]).toBe("Dry 50%, Very light 10%, Light 10%, Moderate 15%, Heavy 15%");
  expect(getElementById("notice").textContent).toBe(
    "The next forecast is delayed. Showing the last forecast until it expires. This page checks for updates automatically."
  );
});

test("the browser minute interpolates every class, including the theme, without a synthetic rain signal", async () => {
  let now = issueTime + 5 * minute + 59000;
  const {body, getElementById, advance, forecasts} = await homeForecast(() => now);
  const chart = getElementById("chart");
  const first = chart.children[0];
  expect(first.children[0].children[0].dateTime).toBe("2026-12-13T11:55:00.000Z");
  expect(first.children[1].attributes["aria-label"]).toBe("Dry 70%, Very light 10%, Light 5%, Moderate 10%, Heavy 5%");
  expect(first.children[0].children[1].textContent).toBe("30% rain");
  expect(parseFloat(body.style["--rain"])).toBeCloseTo(30);
  expect(chart.children[1].children[0].children[1].textContent).toBe("80% rain");
  now += 1000;
  advance(1000);
  expect(chart.children[0].children[0].children[0].textContent).toBe("Now · 13:56");
  expect(chart.children[0].children[0].children[1].textContent).toBe("36% rain");
  expect(forecasts).toHaveLength(1);
});

test("an exact issue includes the +45 estimate and never extends beyond +60", async () => {
  const {getElementById} = await homeForecast(() => issueTime);
  const chart = getElementById("chart").children;
  expect(getElementById("outlook-heading").textContent).toBe("The next hour");
  expect(chart).toHaveLength(5);
  expect(chart[3].children[0].children[1].textContent).toBe("50% rain");
  expect(chart[4].children[0].children[1].textContent).toBe("Rain signal · 40% chance");
});

test("a late issue shortens the visible horizon and disappears on expiry before a retry returns", async () => {
  let now = issueTime + 19 * minute;
  const {getElementById, refresh} = await homeForecast(() => now, forecastData("delayed", now));
  expect(getElementById("outlook-heading").textContent).toBe("The next hour");
  expect(getElementById("chart").children.map(row => row.children[0].children[0].textContent))
    .toEqual(["Now · 14:09", "14:24", "14:39"]);
  now = issueTime + 30 * minute;
  refresh();
  expect(getElementById("outlook-heading").textContent).toBe("The next hour");
  expect(getElementById("result").hidden).toBe(true);
});

test("an older cached response needs a server check at the station expiry boundary", async () => {
  let now = issueTime + 14 * minute + 50000;
  const {getElementById, positions, refresh} = openPage({
    now: () => now, response: Response.json(forecastData("delayed"))
  });
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: now});
  await Bun.sleep(0);
  expect(getElementById("result").hidden).toBe(false);
  now += 10000;
  refresh();
  expect(getElementById("result").hidden).toBe(true);
  expect(positions).toHaveLength(2);
});

test("invalid times and incomplete distributions cannot produce a rolling bar", async () => {
  for (const badTime of [true, false]) {
    const data = forecastData();
    const row = data.grid.forecasts[1];
    if (badTime) row.target_at = data.grid.issued_at;
    else row.probabilities = [.1, 0, 0, 0, 0];
    const {getElementById} = await homeForecast(() => issueTime + minute, data);
    expect(getElementById("result").hidden).toBe(true);
    expect(getElementById("notice").textContent).toContain("incomplete");
  }
});

test("a forecast that crossed station expiry in transit cannot supply Now", async () => {
  const boundary = issueTime + 15 * minute;
  const {getElementById} = await homeForecast(() => boundary + 500, forecastData("delayed", boundary - 500));
  expect(getElementById("result").hidden).toBe(true);
  expect(getElementById("notice").textContent).toMatch(/expired|checking/i);
});

test("resuming a hidden phone page advances the estimate and hides expired rows", async () => {
  let now = issueTime + 4 * minute + 50000;
  const {getElementById, setHidden, positions, refresh} = openPage({
    now: () => now, response: Response.json(forecastData())
  });
  positions[0].success({coords: {latitude: 3, longitude: 4}, timestamp: now});
  await Bun.sleep(0);
  setHidden(true);
  now += 20000;
  refresh();
  setHidden(false);
  expect(getElementById("chart").children[0].children[0].children[0].textContent).toBe("Now · 13:55");
  expect(positions).toHaveLength(1);
  setHidden(true);
  now += 30 * minute;
  refresh();
  expect(positions).toHaveLength(1);
  setHidden(false);
  expect(getElementById("result").hidden).toBe(true);
  expect(positions).toHaveLength(2);
});

function timelineData() {
  const data = forecastData();
  data.grid.model = "tel_aviv_unified_v7";
  data.grid.intermediate = [5, 10, 20, 25, 35, 40, 45, 50, 55].map(lead_minutes => ({
    lead_minutes, target_at: new Date(issueTime + lead_minutes * minute).toISOString(),
    probabilities: [.2, 0, .8, 0, 0], rain_signal: true
  }));
  return data;
}

test("the phone uses issued five-minute predictions and interpolates only the intervening minutes", async () => {
  const exact = await homeForecast(() => issueTime + 5 * minute, timelineData());
  const first = exact.getElementById("chart").children[0];
  expect(first.children[0].children[0].textContent).toBe("Now · 13:55");
  expect(first.children[0].children[1].textContent).toBe("Rain signal · 80% chance");
  expect(first.children[1].attributes["aria-label"]).toContain("Light 80%");
  const between = await homeForecast(() => issueTime + 2 * minute, timelineData());
  const rows = between.getElementById("chart").children;
  expect(rows[0].children[0].children[1].textContent).toBe("32% rain");
  expect(rows[0].children[1].attributes["aria-label"]).toContain("Light 32%");
  expect(rows[1].children[0].children[1].textContent).toBe("86% rain");
  const stale = timelineData();
  stale.as_of = new Date(issueTime + 15 * minute).toISOString();
  stale.grid.status = "delayed";
  const delayed = await homeForecast(() => issueTime + 15 * minute, stale);
  expect(delayed.getElementById("chart").children.map(r => r.children[0].children[1].textContent))
    .toEqual(["90% rain", "60% rain", "80% rain", "40% rain"]);
});

test("incomplete, reordered or mixed-issue timelines cannot degrade to anchor interpolation", async () => {
  for (const change of [
    grid => delete grid.intermediate,
    grid => grid.intermediate.pop(),
    grid => grid.intermediate.reverse(),
    grid => grid.intermediate[0].target_at = grid.issued_at,
    grid => grid.intermediate[0].probabilities[0] = 1.1
  ]) {
    const data = timelineData();
    change(data.grid);
    const page = await homeForecast(() => issueTime + minute, data);
    expect(page.getElementById("result").hidden).toBe(true);
    expect(page.getElementById("notice").textContent).toContain("incomplete");
  }
});

test.each(["quarter82_spatial", "coast84_motion25"])("%s uses peak-rate labels and requires the five-minute timeline", async (model) => {
  const data = timelineData();
  data.model = data.grid.model = model;
  const page = await homeForecast(() => issueTime, data);
  expect(page.getElementById("legend").children.map(item => item.children[1]))
    .toEqual(["Dry", "Light", "Moderate", "Heavy", "Violent"]);
  expect(page.getElementById("chart").children[0].children[1].attributes["aria-label"]).toContain("Violent");
  delete data.grid.intermediate;
  expect((await homeForecast(() => issueTime, data)).getElementById("result").hidden).toBe(true);
});
