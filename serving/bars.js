"use strict";

const forecastScale = "peak3-v2";
const peakModels = new Set(["quarter82_spatial", "coast84_motion25"]);
const classNames = ["Dry", "Very light", "Light", "Moderate", "Heavy"];
const rateNames = ["Dry", "Light", "Moderate", "Heavy", "Violent"];
let displayNames;
const colors = ["dry", "very-light", "light", "moderate", "heavy"];
function element(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function setIntensityLabels(model) {
  const names = peakModels.has(model) ? rateNames : classNames;
  if (displayNames === names) return;
  displayNames = names;
  document.getElementById("legend").replaceChildren();
  for (const [i, name] of displayNames.entries()) {
    const item = element("li");
    const swatch = element("span", undefined, "key " + colors[i]);
    swatch.setAttribute("aria-hidden", "true");
    item.append(swatch, document.createTextNode(name));
    document.getElementById("legend").append(item);
  }
}
setIntensityLabels();

function displayPercentages(probabilities) {
  // Apportion whole percentage points before formatting values near 0% and 100%.
  const scaled = probabilities.map((p) => p * 100);
  const units = scaled.map(Math.floor);
  const remaining = 100 - units.reduce((a, b) => a + b, 0);
  const order = units.map((_, i) => i).sort((a, b) => (scaled[b] - units[b]) - (scaled[a] - units[a]));
  for (const i of order.slice(0, remaining)) units[i]++;
  return probabilities.map((probability, i) => {
    if (probability > 0 && probability < 0.01) return "<1%";
    if (probability > 0.99 && probability < 1) return ">99%";
    return units[i] + "%";
  });
}


const labelFit = new ResizeObserver(entries => {
  for (const {target, contentRect} of entries) {
    const label = target.firstElementChild;
    label.style.visibility = label.offsetWidth + 6 <= contentRect.width ? "visible" : "hidden";
  }
});

function clearChart(chart) {
  for (const segment of chart.querySelectorAll(".bar > span")) labelFit.unobserve(segment);
  chart.replaceChildren();
}

function probabilityBar(probabilities) {
  const values = displayPercentages(probabilities);
  const bar = element("div", undefined, "bar");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", displayNames.map((name, i) => name + " " + values[i]).join(", "));
  for (const [i, p] of probabilities.entries()) {
    const segment = element("span", undefined, colors[i]);
    const label = element("b", values[i] + " " + displayNames[i].toLowerCase());
    segment.style.width = p * 100 + "%";
    segment.title = label.textContent;
    segment.append(label);
    bar.append(segment);
    labelFit.observe(segment);
  }
  return bar;
}
