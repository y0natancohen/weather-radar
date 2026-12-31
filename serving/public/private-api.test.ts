import {expect, test} from "bun:test";
import {privateApi} from "./private-api";

const origin = "https://radar.example";
const submit = (path: string, body: string, headers = {}) => new Request(origin + path, {
  method: "POST", body, headers: {Origin: origin, "Content-Type": "application/json", ...headers}
});

test("forwards the owner forecast to the private versioned forecast endpoint", async () => {
  const body = JSON.stringify({place: "home"});
  const response = await privateApi(submit("/api/owner-forecast", body, {Cookie: "private", Authorization: "private", "X-Rain-Scale": "peak3-v2"}), {
    async fetch(req) {
      expect(req.url).toBe("https://weather.internal/call");
      expect(await req.json()).toEqual({action: "forecast", input: {place: "home"}});
      expect(req.headers.has("Cookie")).toBe(false);
      expect(req.headers.has("Authorization")).toBe(false);
      return Response.json({version: 2});
    }
  });
  expect(await response.json()).toEqual({version: 2});
  expect(response.headers.get("Cache-Control")).toContain("no-store");
});

test("rejects foreign-origin, oversized and non-JSON submissions before reaching the service", async () => {
  const path = "/api/observations";
  expect((await privateApi(submit(path, "{}", {Origin: "https://elsewhere.example"}), undefined)).status).toBe(403);
  expect((await privateApi(submit(path, "x".repeat(1025)), undefined)).status).toBe(413);
  expect((await privateApi(submit(path, "{}", {"Content-Type": "text/plain"}), undefined)).status).toBe(415);
  expect((await privateApi(submit(path, "{}"), undefined)).status).toBe(503);
});

test("only history can pass a query and a private origin redirect is never followed", async () => {
  const query = "?start=2026-12-02&end=2026-12-03";
  const history = await privateApi(new Request(origin + "/api/history" + query), {
    async fetch(req) {
      expect(await req.json()).toEqual({action: "stormReplay", input: {start: "2026-12-02", end: "2026-12-03"}});
      expect(req.redirect).toBe("manual");
      return Response.redirect("https://example.org");
    }
  });
  expect(history.status).toBe(503);
  expect((await privateApi(new Request(origin + "/api/push/key" + query), undefined)).status).toBe(400);
});

test("an old owner tab gets a reload prompt before any forecast is forwarded", async () => {
  const response = await privateApi(submit("/api/owner-forecast", "{}"), undefined);
  expect(response.status).toBe(409);
  expect((await response.json()).error.message).toContain("Reload");
  const crossSite = submit("/api/owner-forecast", "{}", {Origin: "https://elsewhere.example"});
  expect((await privateApi(crossSite, undefined)).status).toBe(403);
});
