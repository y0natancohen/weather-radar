"use strict";

const byId = (id) => document.getElementById(id);
const defaultPlaceLabel = byId("home").textContent?.trim() || "Home";
const ownerPage = document.body.hasAttribute("data-owner");
const forecastEndpoint = ownerPage ? "/api/owner-forecast" : "/api/forecast?version=2";
const zone = "Asia/Jerusalem";
const clock = new Intl.DateTimeFormat("en-GB", {timeZone: zone, hour: "2-digit", minute: "2-digit"});
const date = new Intl.DateTimeFormat("en-GB", {timeZone: zone, day: "numeric", month: "short"});
const fullDate = new Intl.DateTimeFormat("en-GB", {timeZone: zone, weekday: "short", day: "numeric", month: "short"});
const leads = [0, 15, 30, 60];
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

function checkOwnerSession(response) {
  if (!ownerPage) return;
  if (response.status === 401) {
    byId("owner-reconnect").hidden = false;
    throw new Error("Owner access has expired. Reconnect, then retry here.");
  }
  if (response.ok) byId("owner-reconnect").hidden = true;
}

function localTime(stamp, now) {
  const time = new Date(stamp);
  const day = date.format(time);
  return (day === date.format(now) ? "" : day + " ") + clock.format(time);
}

let lastPhoneFix = null;

function getLocation(forObservation = false, retryForecast) {
  let deadline;
  let expired = false;
  return new Promise((resolve, reject) => {
    if (!window.isSecureContext) {
      reject(new Error(`Phone location needs a secure browser connection. Open this site over HTTPS or choose ${defaultPlaceLabel}.`));
      return;
    }
    if (!navigator.geolocation) {
      reject(new Error(`This browser cannot share your location. Open the forecast in your phone’s browser or choose ${defaultPlaceLabel}.`));
      return;
    }
    // The browser's position timeout starts only after the permission prompt is answered.
    deadline = setTimeout(() => {
      expired = true;
      reject(new Error(`Your phone hasn’t shared a location yet. Check location access, then try again or choose ${defaultPlaceLabel}.`));
    }, 30000);

    function readPosition(highAccuracy) {
      navigator.geolocation.getCurrentPosition(resolve, error => {
        if (!expired && !highAccuracy && (error.code === 2 || error.code === 3) && retryForecast?.()) {
          readPosition(true);
          return;
        }
        const reasons = {
          1: `Location permission is blocked. Check this site’s permission in your browser settings, then try again or choose ${defaultPlaceLabel}.`,
          2: `Your phone couldn’t find its location. Check that location services are on, then try again or choose ${defaultPlaceLabel}.`,
          3: `Your phone needed more time to find its location. Try again or choose ${defaultPlaceLabel}.`
        };
        reject(new Error(reasons[error.code] || `Your phone’s location is unavailable. Try again or choose ${defaultPlaceLabel}.`));
      }, {enableHighAccuracy: highAccuracy, maximumAge: highAccuracy ? 0 : 60000, timeout: highAccuracy ? 20000 : 10000});
    }
    readPosition(forObservation);
  }).then(({coords, timestamp}) => {
    const point = {latitude: coords.latitude, longitude: coords.longitude};
    const fix = {...point, accuracy: coords.accuracy, fix_at: Math.round(timestamp)};
    if (!lastPhoneFix || fix.fix_at >= lastPhoneFix.fix_at) lastPhoneFix = fix;
    return forObservation ? fix : point;
  }).finally(() => clearTimeout(deadline));
}

function renderGrid(data, now) {
  const rows = data.forecasts;
  if (!Array.isArray(rows) || rows.length !== leads.length || rows.some((row, i) =>
    row.lead_minutes !== leads[i] || row.probabilities.length !== colors.length ||
    row.probabilities.some((p) => !Number.isFinite(p) || p < 0 || p > 1))) {
    throw new Error("The forecast response was incomplete. Try again.");
  }
  const stale = data.status === "delayed";
  byId("scan").textContent = "Radar scan " + localTime(data.scan_at, now);
  byId("issue").textContent = "Forecast issued " + localTime(data.issued_at, now);
  clearChart(byId("chart"));
  for (const row of rows) {
    const panel = element("div", undefined, "forecast-row");
    const labels = element("div", undefined, "row-label");
    const title = element("div", undefined, "row-title");
    const targetTime = element("time", row.lead_minutes === 0 && !stale ? "Now" : localTime(row.target_at, now), "clock");
    targetTime.dateTime = row.target_at;
    title.append(targetTime, element("span", row.lead_minutes === 0 ? "0m" : "+" + row.lead_minutes + "m", "lead"));
    labels.append(title);
    if (row.lead_minutes > 0 && new Date(row.target_at) <= now) labels.append(element("span", "Target passed", "exp"));
    panel.append(labels, probabilityBar(row.probabilities));
    byId("chart").append(panel);
  }
}

function productStatus(label, product, now) {
  if (product.reason === "outside_coverage") return "This location is outside regional radar coverage.";
  const state = product.reason === "expired" ? "expired" :
    {fresh: "updated", delayed: "delayed", unavailable: "unavailable"}[product.status];
  const issued = product.issued_at && localTime(product.issued_at, now);
  if (product.status === "fresh") return label + " updated " + issued;
  return label + " " + state + (issued ? " · last forecast " + issued : "");
}

function render(data) {
  const {grid, coast} = data;
  if (data.version !== 2 || !grid || !coast) throw new Error("The forecast response was incomplete. Try again.");
  const now = new Date(data.as_of);
  byId("today").textContent = fullDate.format(now);
  byId("freshness").textContent = productStatus("Regional radar", grid, now);
  byId("freshness").classList.toggle("stale", grid.status !== "fresh");
  byId("freshness").hidden = false;
  byId("regional").hidden = grid.status === "unavailable";
  if (grid.status !== "unavailable") {
    const radarLocation = place === "current" ? "your location" : defaultPlaceLabel;
    byId("radar-location").textContent = "Radar forecast for " + radarLocation;
    renderGrid(grid, now);
  }
  byId("coast-status").textContent = productStatus("Tel Aviv Coast station", coast, now);
  byId("coast-status").classList.toggle("stale", coast.status !== "fresh");
  const chances = byId("coast");
  chances.hidden = coast.status === "unavailable";
  if (!chances.hidden) {
    chances.textContent = "Chance of rain at the station · " + coast.forecasts.map(row =>
      localTime(row.target_at, now) + " · " + formatProbability(row.wet_probability)).join("   |   ");
  }
  byId("retry").hidden = grid.status !== "unavailable" && coast.status !== "unavailable";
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
    byId("freshness").hidden = true;
    byId("result").hidden = true;
    byId("notice").hidden = false;
    byId("notice").textContent = place === "current" ? "Finding your location… Allow location access if your browser asks." : `Loading ${defaultPlaceLabel} forecast…`;
  }
  let timeout;
  try {
    let body = {place: "home"};
    if (place === "current") {
      try {
        body = await getLocation(false, () => {
          if (token !== sequence) return false;
          if (showLoading) byId("notice").textContent = "Still locating your phone. Trying a more accurate position…";
          return true;
        });
      } catch (error) {
        if (token === sequence) needsLocationAction = true;
        throw error;
      }
    }
    if (token !== sequence) return;
    if (place === "current" && showLoading) {
      byId("notice").textContent = "Location found. Loading your forecast…";
    }
    const controller = new AbortController();
    request = controller;
    timeout = setTimeout(() => controller.abort(), 12000);
    const response = await fetch(forecastEndpoint, {
      method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body),
      cache: "no-store", signal: controller.signal
    });
    if (token !== sequence) return;
    checkOwnerSession(response);
    if (!response.ok && response.status !== 503) {
      let message = "The forecast service is unavailable. Try again shortly.";
      if (response.headers.get("content-type")?.includes("application/json")) {
        const problem = await response.json();
        message = problem.error?.message || message;
      }
      throw new Error(message);
    }
    const data = await response.json();
    if (data.error) throw new Error(data.error.message);
    if (token === sequence) render(data);
  } catch (error) {
    if (token !== sequence) return;
    byId("freshness").hidden = true;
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
  if (busy && selected === place) return;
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
