"use strict";

const classNames = ["Dry", "Very light", "Light", "Moderate", "Heavy"];
const colors = ["dry", "very-light", "light", "moderate", "heavy"];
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
  document.getElementById("legend").append(item);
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
  bar.setAttribute("aria-label", classNames.map((name, i) => name + " " + values[i]).join(", "));
  for (const [i, p] of probabilities.entries()) {
    const segment = element("span", undefined, colors[i]);
    const label = element("b", values[i] + " " + classNames[i].toLowerCase());
    segment.style.width = p * 100 + "%";
    segment.title = label.textContent;
    segment.append(label);
    bar.append(segment);
    labelFit.observe(segment);
  }
  return bar;
}
