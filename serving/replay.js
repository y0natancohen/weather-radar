"use strict";

const id = name => document.getElementById(name);
const leads = [15, 30, 60];
const names = ["Dry", "Very light", "Light", "Moderate", "Heavy"];
const colors = ["dry", "very-light", "light", "moderate", "heavy"];
const zone = "Asia/Jerusalem";
const stamp = new Intl.DateTimeFormat("en-GB", {
  timeZone: zone, year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"
});
const clock = new Intl.DateTimeFormat("en-GB", {timeZone: zone, hour: "2-digit", minute: "2-digit"});
const day = new Intl.DateTimeFormat("en-GB", {timeZone: zone, day: "numeric", month: "short"});
let frames = [];
let request;

function node(tag, text, css) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (css) element.className = css;
  return element;
}

function percentages(values) {
  const scaled = values.map(value => value * 10000);
  const units = scaled.map(Math.floor);
  const remainder = 10000 - units.reduce((a, b) => a + b, 0);
  const order = units.map((_, i) => i).sort((a, b) => (scaled[b] - units[b]) - (scaled[a] - units[a]));
  for (const i of order.slice(0, remainder)) units[i]++;
  return units.map(n => n / 100 + "%");
}

function localTime(value, issued) {
  const t = new Date(value);
  return (day.format(t) === day.format(issued) ? "" : day.format(t) + " ") + clock.format(t);
}

function show(index) {
  const frame = frames[index];
  if (!frame) return;
  const issued = new Date(frame.issued_at);
  const display = frame.forecasts.map(row => percentages(row.probabilities));
  id("issued").selectedIndex = index;
  id("prev").disabled = index === 0;
  id("next").disabled = index === frames.length - 1;
  id("chart").replaceChildren();
  id("values").replaceChildren();
  id("observations").replaceChildren(node("th", "Gauge result"));
  id("observations").firstChild.scope = "row";
  for (const [j, row] of frame.forecasts.entries()) {
    const panel = node("div", undefined, "forecast-row");
    const labels = node("div", undefined, "row-label");
    const title = node("div", undefined, "row-title");
    title.append(node("span", localTime(row.target_at, issued), "clock"), node("span", "+" + row.lead_minutes + "m", "lead"));
    labels.append(title);
    if (row.experimental) labels.append(node("span", "Experimental", "exp"));
    const bar = node("div", undefined, "bar");
    bar.setAttribute("aria-hidden", "true");
    for (const [i, probability] of row.probabilities.entries()) {
      const part = node("span", undefined, colors[i]);
      part.style.width = probability * 100 + "%";
      part.title = names[i] + " " + display[j][i];
      bar.append(part);
    }
    panel.append(labels, bar);
    id("chart").append(panel);
    const observation = Number.isInteger(row.observed) ? names[row.observed] : row.observed;
    id("observations").append(node("td", observation ?? "Unavailable"));
  }
  for (const [i, name] of names.entries()) {
    const tr = node("tr");
    const key = node("th"); key.scope = "row";
    key.append(node("span", undefined, "key " + colors[i]), document.createTextNode(name));
    tr.append(key, ...display.map(column => node("td", column[i])));
    id("values").append(tr);
  }
  id("issue").textContent = "Forecast issued " + clock.format(issued);
  id("scan").textContent = "Radar scan " + localTime(frame.scan_at, issued);
  const range = new URLSearchParams({start: loadedStart, end: loadedEnd, at: frame.issued_at});
  history.replaceState(null, "", location.pathname + "?" + range.toString());
}

let loadedStart, loadedEnd;
async function load(preferredTime) {
  if (request) request.abort();
  const controller = new AbortController();
  request = controller;
  const start = id("start").value, end = id("end").value;
  id("result").hidden = true;
  id("notice").hidden = false;
  id("notice").textContent = "Loading archive…";
  try {
    const days = (Date.parse(end) - Date.parse(start)) / 86400000;
    if (!Number.isInteger(days) || days < 0 || days > 6) throw new Error("Choose a range of one to seven days.");
    const response = await fetch("/api/history?" + new URLSearchParams({start, end}), {signal: controller.signal});
    const body = await response.json();
    if (!response.ok) throw new Error(body.error?.message || "The archive request failed.");
    if (controller !== request) return;
    frames = body.frames;
    if (!frames.length) {
      id("notice").textContent = "No complete forecasts were archived for this range. Try another date.";
      return;
    }
    if (frames.some(frame => frame.forecasts.length !== leads.length ||
      frame.forecasts.some((row, i) => row.lead_minutes !== leads[i] || row.probabilities.length !== names.length))) {
      throw new Error("The archive returned incomplete forecasts.");
    }
    loadedStart = start; loadedEnd = end;
    id("issued").replaceChildren(...frames.map(f => new Option(stamp.format(new Date(f.issued_at)), f.issued_at)));
    const demo = start === "2026-12-02" && end === start;
    const requestedIssue = preferredTime || (demo ? "2026-12-01T23:10:00Z" : null);
    let index = frames.findIndex(f => f.issued_at === requestedIssue);
    if (index < 0 && demo) {
      // The demonstration opens on a shower confirmed by the coastal gauge.
      frames.forEach((f, n) => {
        const row = f.forecasts[0];
        if (row.observed && row.observed !== "dry" &&
            (index < 0 || row.probabilities[0] < frames[index].forecasts[0].probabilities[0])) index = n;
      });
    }
    if (index < 0) index = 0;
    show(index);
    id("notice").hidden = true;
    id("result").hidden = false;
  } catch (error) {
    if (controller === request) id("notice").textContent = error.message || "The archive could not be loaded.";
  }
}

const requested = new URLSearchParams(location.search);
for (const field of ["start", "end"]) {
  const value = requested.get(field);
  if (/^\d{4}-\d{2}-\d{2}$/.test(value || "")) id(field).value = value;
}
id("range").addEventListener("submit", event => {event.preventDefault(); load();});
id("issued").addEventListener("change", () => show(id("issued").selectedIndex));
id("prev").addEventListener("click", () => show(id("issued").selectedIndex - 1));
id("next").addEventListener("click", () => show(id("issued").selectedIndex + 1));
load(requested.get("at"));
