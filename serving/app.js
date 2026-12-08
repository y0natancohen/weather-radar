"use strict";

const byId = (id) => document.getElementById(id);
const zone = "Asia/Jerusalem";
const clock = new Intl.DateTimeFormat("en-GB", {timeZone: zone, hour: "2-digit", minute: "2-digit"});
const date = new Intl.DateTimeFormat("en-GB", {timeZone: zone, day: "numeric", month: "short"});
const fullDate = new Intl.DateTimeFormat("en-GB", {timeZone: zone, weekday: "short", day: "numeric", month: "short"});
const classNames = ["Dry", "Very light", "Light", "Moderate", "Heavy"];
const colors = ["dry", "very-light", "light", "moderate", "heavy"];
const leads = [15, 30, 60];
let place = "home";
let sequence = 0;
let request = null;
let busy = false;
let needsLocationAction = false;
let nextUpdate = 0;
try {
  if (localStorage.getItem("rain-place") === "current") place = "current";
} catch {
  // Storage can be disabled. Location requests still work for this visit.
}

function element(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

for (const [i, name] of classNames.entries()) {
  const item = element("li");
  const swatch = element("span", undefined, "key " + colors[i]);
  swatch.setAttribute("aria-hidden", "true");
  item.append(swatch, document.createTextNode(name));
  byId("legend").append(item);
}

function displayPercentages(probabilities) {
  // Allocate fractional hundredths together so the five displayed percentages total 100.
  const scaled = probabilities.map((p) => p * 10000);
  const units = scaled.map(Math.floor);
  const remaining = 10000 - units.reduce((a, b) => a + b, 0);
  const order = units.map((_, i) => i).sort((a, b) => (scaled[b] - units[b]) - (scaled[a] - units[a]));
  for (const i of order.slice(0, remaining)) units[i]++;
  return units.map((n) => (n / 100) + "%");
}

function localTime(stamp, now) {
  const time = new Date(stamp);
  const day = date.format(time);
  return (day === date.format(now) ? "" : day + " ") + clock.format(time);
}

function getLocation() {
  return new Promise((resolve, reject) => {
    if (!navigator.geolocation || !window.isSecureContext) {
      reject(new Error("Phone location needs a secure browser connection. Open this site over HTTPS or choose Home."));
      return;
    }
    navigator.geolocation.getCurrentPosition(
      ({coords}) => resolve({latitude: coords.latitude, longitude: coords.longitude}),
      (error) => {
        const reasons = {
          1: "Location permission is off. Allow location in your browser settings, then try again, or choose Home.",
          2: "Your phone could not determine its location. Try again or choose Home.",
          3: "The location request timed out. Try again or choose Home."
        };
        reject(new Error(reasons[error.code] || "Your phone’s location is unavailable. Try again or choose Home."));
      },
      {enableHighAccuracy: false, maximumAge: 60000, timeout: 12000}
    );
  });
}

function render(data) {
  const rows = data.forecasts;
  if (!Array.isArray(rows) || rows.length !== leads.length || rows.some((row, i) =>
    row.lead_minutes !== leads[i] || row.probabilities.length !== colors.length ||
    row.probabilities.some((p) => !Number.isFinite(p) || p < 0 || p > 1))) {
    throw new Error("The forecast response was incomplete. Try again.");
  }
  const display = rows.map((r) => displayPercentages(r.probabilities));
  const now = new Date();
  const stale = data.status === "stale";
  byId("today").textContent = fullDate.format(now);
  byId("freshness").textContent = stale ? "Delayed update" : "Up to date";
  byId("freshness").classList.toggle("stale", stale);
  byId("scan").textContent = "Radar scan " + localTime(data.scan_at, now);
  byId("issue").textContent = "Forecast issued " + localTime(data.issued_at, now);
  byId("chart").replaceChildren();
  for (const [horizon, row] of rows.entries()) {
    const panel = element("div", undefined, "forecast-row");
    const labels = element("div", undefined, "row-label");
    const title = element("div", undefined, "row-title");
    const targetTime = element("time", localTime(row.target_at, now), "clock");
    targetTime.dateTime = row.target_at;
    title.append(targetTime, element("span", "+" + row.lead_minutes + "m", "lead"));
    labels.append(title);
    if (row.experimental) labels.append(element("span", "Experimental", "exp"));
    if (new Date(row.target_at) <= now) labels.append(element("span", "Target passed", "exp"));
    const bar = element("div", undefined, "bar");
    bar.setAttribute("aria-hidden", "true");
    for (const [i, p] of row.probabilities.entries()) {
      const segment = element("span", undefined, colors[i]);
      segment.style.width = (p * 100) + "%";
      segment.title = classNames[i] + " " + display[horizon][i];
      bar.append(segment);
    }
    panel.append(labels, bar);
    byId("chart").append(panel);
  }
  byId("values").replaceChildren();
  for (const [i, name] of classNames.entries()) {
    const row = element("tr");
    const key = element("th");
    key.scope = "row";
    key.append(element("span", undefined, "key " + colors[i]), document.createTextNode(name));
    row.append(key);
    for (const values of display) row.append(element("td", values[i]));
    byId("values").append(row);
  }
  byId("result").hidden = false;
  byId("notice").hidden = true;
}

async function load(showLoading) {
  const token = ++sequence;
  request?.abort();
  busy = true;
  nextUpdate = Date.now() + 60000;
  byId("home").setAttribute("aria-pressed", String(place === "home"));
  byId("current").setAttribute("aria-pressed", String(place === "current"));
  byId("retry").hidden = true;
  if (showLoading) {
    byId("result").hidden = true;
    byId("notice").hidden = false;
    byId("notice").textContent = place === "current" ? "Getting your current location…" : "Loading home forecast…";
  }
  let timeout;
  try {
    let body = {place: "home"};
    if (place === "current") {
      try {
        body = await getLocation();
      } catch (error) {
        if (token === sequence) needsLocationAction = true;
        throw error;
      }
    }
    if (token !== sequence) return;
    const controller = new AbortController();
    request = controller;
    timeout = setTimeout(() => controller.abort(), 12000);
    const response = await fetch("/api/forecast", {
      method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body),
      cache: "no-store", signal: controller.signal
    });
    if (token !== sequence) return;
    if (!response.ok) {
      let message = "The forecast service is unavailable. Try again shortly.";
      if (response.headers.get("content-type")?.includes("application/json")) {
        const problem = await response.json();
        message = problem.error?.message || message;
      }
      throw new Error(message);
    }
    const data = await response.json();
    if (token === sequence) render(data);
  } catch (error) {
    if (token !== sequence) return;
    byId("result").hidden = true;
    byId("notice").hidden = false;
    byId("notice").textContent = error instanceof TypeError || error.name === "AbortError"
      ? "Couldn’t reach the forecast service. Check your connection and try again." : error.message;
    byId("retry").hidden = false;
  } finally {
    clearTimeout(timeout);
    if (token === sequence) busy = false;
  }
}

function select(selected) {
  place = selected;
  needsLocationAction = false;
  try { localStorage.setItem("rain-place", place); } catch {
    // The selected mode stays active in memory if persistence is unavailable.
  }
  load(true);
}

byId("home").addEventListener("click", () => select("home"));
byId("current").addEventListener("click", () => select("current"));
byId("retry").addEventListener("click", () => select(place));
function refresh() {
  if (!document.hidden && !busy && !needsLocationAction && Date.now() >= nextUpdate) load(false);
}
document.addEventListener("visibilitychange", refresh);
setInterval(refresh, 15000);
byId("today").textContent = fullDate.format(new Date());
load(true);
