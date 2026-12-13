import {expect, test} from "bun:test";
import {renderPage} from "./page";

const canonical = await Bun.file(new URL("../index.html", import.meta.url)).text();
const asset = () => new Response(canonical, {headers: {
  "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=86400",
  ETag: '"template"', "Last-Modified": new Date().toUTCString(),
}});

test("guest can choose city centre and current location and find owner access", async () => {
  const page = renderPage(asset(), false);
  const html = await page.text();
  expect(html).toContain('href="/owner">Owner access</a>');
  expect(html).toContain('id="home-label">Tel Aviv</span>');
  expect(html).toContain('id="current"');
  expect(html).toContain('id="chart"');
  expect(html).not.toContain("observations.js");
  expect(html).not.toContain('href="/replay"');
  expect(html).not.toContain('id="conditions"');
  expect(html).not.toContain("manifest.webmanifest");
});

test("owner receives the private phone page with all existing controls", async () => {
  const page = renderPage(asset(), true);
  const html = await page.text();
  expect(html).toContain("data-owner=");
  expect(html).toContain('id="owner-reconnect"');
  for (const control of ['href="/replay"', "observations.js", 'id="conditions"',
                         'id="retry-tag"', 'id="expiry-reminder"', "manifest.webmanifest"]) {
    expect(html).toContain(control);
  }
});

test("account-dependent pages require a fresh session check on every navigation", () => {
  for (const owner of [false, true]) {
    const headers = renderPage(asset(), owner).headers;
    expect(headers.get("cache-control")).toBe("private, no-store");
    expect(headers.get("vary")).toContain("Cookie");
    expect(headers.has("etag")).toBe(false);
    expect(headers.has("last-modified")).toBe(false);
  }
});

test("guest and owner forecast pages have the Rain Radar heading and a single issue timestamp beside the outlook heading", async () => {
  for (const owner of [false, true]) {
    const html = await renderPage(asset(), owner).text();
    expect(html).toContain("<title>Rain Radar</title>");
    expect(html).toMatch(/<h1 class="brand">[\s\S]*?Rain Radar\s*<\/h1>/);
    expect(html.match(/id="issue"/g)).toHaveLength(1);
    expect(html).toMatch(/The next hour<\/h2>\s*<p class="forecast-issued">Issued <time id="issue">/);
    expect(html).not.toMatch(/id="(?:today|scan|freshness|coast|coast-status)"/);
  }
});
