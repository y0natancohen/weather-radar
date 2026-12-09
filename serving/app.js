"use strict";

const byId = (id) => document.getElementById(id);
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

function localTime(stamp, now) {
  const time = new Date(stamp);
  const day = date.format(time);
  return (day === date.format(now) ? "" : day + " ") + clock.format(time);
}

let lastPhoneFix = null;

function getLocation(forObservation = false) {
  return new Promise((resolve, reject) => {
    if (!navigator.geolocation || !window.isSecureContext) {
      reject(new Error("Phone location needs a secure browser connection. Open this site over HTTPS or choose Home."));
      return;
    }
    navigator.geolocation.getCurrentPosition(
      ({coords, timestamp}) => {
        const point = {latitude: coords.latitude, longitude: coords.longitude};
        lastPhoneFix = {...point, accuracy: coords.accuracy, fix_at: Math.round(timestamp)};
        resolve(forObservation ? lastPhoneFix : point);
      },
      (error) => {
        const reasons = {
          1: "Location permission is off. Allow location in your browser settings, then try again, or choose Home.",
          2: "Your phone could not determine its location. Try again or choose Home.",
          3: "The location request timed out. Try again or choose Home."
        };
        reject(new Error(reasons[error.code] || "Your phone’s location is unavailable. Try again or choose Home."));
      },
      {enableHighAccuracy: forObservation, maximumAge: forObservation ? 0 : 60000, timeout: 12000}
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
  const now = new Date();
  const stale = data.status === "stale";
  byId("today").textContent = fullDate.format(now);
  byId("freshness").textContent = stale ? "Delayed update" : "Up to date";
  byId("freshness").classList.toggle("stale", stale);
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
