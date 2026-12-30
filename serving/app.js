"use strict";

const byId = (id) => document.getElementById(id);
const defaultPlaceLabel = byId("home").textContent?.trim() || "Home";
const ownerPage = document.body.hasAttribute("data-owner");
const forecastEndpoint = ownerPage ? "/api/owner-forecast" : "/api/forecast?version=2";
const zone = "Asia/Jerusalem";
const clock = new Intl.DateTimeFormat("en-GB", {timeZone: zone, hour: "2-digit", minute: "2-digit"});
const date = new Intl.DateTimeFormat("en-GB", {timeZone: zone, day: "numeric", month: "short"});
const anchors = [0, 15, 30, 60];
const intermediateLeads = [5, 10, 20, 25, 35, 40, 45, 50, 55];
const minute = 60000;
let displayed = null;
let minuteTimer;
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

function clearRainTheme() {
  delete document.body.dataset.rainTheme;
  document.body.style.removeProperty("--rain");
}

function forecastRows(grid, now) {
  const issue = Date.parse(grid.issued_at);
  const valid = (rows, leads) => Array.isArray(rows) && rows.length === leads.length &&
    !rows.some((row, i) => row?.lead_minutes !== leads[i] ||
        Date.parse(row.target_at) !== issue + leads[i] * minute ||
        !Array.isArray(row.probabilities) || row.probabilities.length !== colors.length ||
        row.probabilities.some(p => !Number.isFinite(p) || p < 0 || p > 1) ||
        Math.abs(row.probabilities.reduce((sum, p) => sum + p, 0) - 1) > 1e-6);
  const hasMotion = grid.intermediate !== undefined || grid.model === "tel_aviv_unified_v7" || grid.model === quarterModel;
  if (!Number.isFinite(issue) || !valid(grid.forecasts, anchors) ||
      (hasMotion && !valid(grid.intermediate, intermediateLeads))) {
    throw new Error("The forecast response was incomplete. Try again.");
  }
  if (now < issue) {
    throw new Error("The forecast does not cover the current time. Check your device clock or try again.");
  }
  const rows = hasMotion
    ? grid.forecasts.concat(grid.intermediate).sort((a, b) => a.lead_minutes - b.lead_minutes)
    : grid.forecasts;
  const leads = rows.map(row => row.lead_minutes);
  const visible = [];
  for (let target = now; target <= issue + 60 * minute; target += 15 * minute) {
    const lead = (target - issue) / minute;
    const right = leads.findIndex(value => value >= lead);
    if (leads[right] === lead) {
      visible.push(rows[right]);
      continue;
    }
    const weight = (lead - leads[right - 1]) / (leads[right] - leads[right - 1]);
    const left = rows[right - 1].probabilities;
    // Only published targets have calibrated rain signals.
    visible.push({
      target_at: new Date(target).toISOString(),
      probabilities: left.map((p, i) => p + weight * (rows[right].probabilities[i] - p))
    });
  }
  return visible;
}

function renderGrid(data, now, expires) {
  const rows = forecastRows(data, now);
  setIntensityLabels(data.model);
  const stale = data.status === "delayed" || Date.now() - Date.parse(data.issued_at) > 6 * minute;
  const issue = byId("issue");
  issue.dateTime = data.issued_at;
  issue.textContent = localTime(data.issued_at, now);
  clearChart(byId("chart"));
  for (const [index, row] of rows.entries()) {
    const panel = element("div", undefined, "forecast-row");
    const labels = element("div", undefined, "row-label");
    const time = localTime(row.target_at, now);
    const targetTime = element("time", index === 0 ? "Now · " + time : time, "clock");
    targetTime.dateTime = row.target_at;
    if (index === 0) targetTime.append(element("span", " ±2 min", "lead"));
    targetTime.title = row.lead_minutes === undefined
      ? "Estimated between published forecasts" : "Published forecast";
    labels.append(targetTime);
    const dry = row.probabilities[0];
    const chance = displayPercentages([dry, 1 - dry])[1];
    const risk = element("span", chance + " rain", "lead");
    if (row.rain_signal === true && !stale) {
      risk.textContent = "Rain signal · " + chance + " chance";
      risk.className = "rain-signal";
    }
    labels.append(risk);
    panel.append(labels, probabilityBar(row.probabilities));
    byId("chart").append(panel);
  }
  byId("notice").hidden = !stale;
  if (stale) {
    byId("notice").textContent = "The next forecast is delayed. Showing the last forecast until it expires. This page checks for updates automatically.";
    clearRainTheme();
  } else {
    const rain = 1 - rows[0].probabilities[0];
    document.body.style.setProperty("--rain", rain * 100 + "%");
    // At this point in the sand-to-slate palette, white text overtakes black in contrast.
    document.body.dataset.rainTheme = rain >= 0.726 ? "dark" : "light";
  }
  displayed = {grid: data, time: now, expires};
  clearTimeout(minuteTimer);
  minuteTimer = setTimeout(refresh, now + minute - Date.now());
}

function render(data) {
  const {grid} = data;
  if (data.version !== 2 || !grid) throw new Error("The forecast response was incomplete. Try again.");
  if (grid.status === "unavailable") {
    if (grid.reason === "outside_coverage") throw new Error("This location is outside radar coverage.");
    const last = grid.reason === "expired" && grid.issued_at
      ? ` The forecast issued at ${localTime(grid.issued_at, new Date(data.as_of))} has expired.` : "";
    throw new Error(`The radar forecast is temporarily unavailable.${last} This page will retry automatically.`);
  }
  const issue = Date.parse(grid.issued_at);
  const checked = Date.parse(data.as_of);
  if (!Number.isFinite(checked) || checked < issue) {
    throw new Error("The forecast response was incomplete. Try again.");
  }
  // Only the server knows if this cell is still eligible after 15 minutes.
  const expires = issue + (checked < issue + 15 * minute ? 15 : 30) * minute;
  const now = Date.now();
  if (now >= expires) {
    throw new Error("The forecast expired in transit. This page will retry automatically.");
  }
  renderGrid(grid, Math.floor(now / minute) * minute, expires);
  if (data.model) document.body.dataset.forecastModel = data.model;
  else delete document.body.dataset.forecastModel;
  byId("result").hidden = false;
}

function hideForecast() {
  clearTimeout(minuteTimer);
  displayed = null;
  clearRainTheme();
  delete document.body.dataset.forecastModel;
  byId("result").hidden = true;
  byId("notice").hidden = false;
}

async function load(showLoading) {
  const token = ++sequence;
  request?.abort();
  busy = true;
  nextUpdate = Date.now() + minute;
  byId("home").setAttribute("aria-pressed", String(place === "home"));
  byId("current").setAttribute("aria-pressed", String(place === "current"));
  byId("current").textContent = place === "current" ? "My location" : "Use my location";
  byId("retry").hidden = true;
  if (showLoading) {
    hideForecast();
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
    if (typeof forecastScale === "undefined") {
      throw new Error("Forecast categories have changed. Reload this page.");
    }
    const response = await fetch(forecastEndpoint, {
      method: "POST", headers: {"Content-Type":"application/json", "X-Rain-Scale": forecastScale}, body: JSON.stringify(body),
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
    hideForecast();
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
  if (document.hidden || needsLocationAction) return;
  const now = Date.now();
  const time = Math.floor(now / minute) * minute;
  if (displayed && (now >= displayed.expires || time < displayed.time)) {
    hideForecast();
    byId("notice").textContent = "Checking for a current forecast…";
    if (!busy) load(false);
    return;
  }
  if (displayed && time !== displayed.time) {
    renderGrid(displayed.grid, time, displayed.expires);
  }
  if (!busy && now >= nextUpdate) load(false);
}
document.addEventListener("visibilitychange", refresh);
setInterval(refresh, 15000);
load(true);
