import {afterEach, expect, setSystemTime, test} from "bun:test";
import {Database} from "bun:sqlite";
import {execFileSync} from "node:child_process";
import {chmodSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {isOwner, openOwnerSession} from "./owner";
import {WeatherOwner} from "./weather-owner";

const site = "https://weather.example.test";
const key = "test-owner-session-key-with-32-or-more-characters";

function setup() {
  const db = new Database(":memory:");
  const state = {storage: {sql: {exec(query: string, ...args: (string | number)[]) {
    const rows = db.query(query).all(...args);
    return {toArray: () => rows};
  }}}};
  const durable = new WeatherOwner(state as unknown as DurableObjectState);
  const env = {OWNER_SESSION_KEY: key, WEATHER_OWNER: {getByName(name: string) {
    expect(name).toBe("owner");
    return durable;
  }}};
  const post = (code: string, origin = site) => openOwnerSession(new Request(site + "/owner", {
    method: "POST", headers: {Origin: origin, "Content-Type": "application/json"}, body: JSON.stringify({code})
  }), env);
  const read = (cookie: string, base = site) => isOwner(new Request(base + "/api/observations/status", {
    headers: {Cookie: cookie}
  }), env);
  return {env, post, read, db};
}

function issueCode() {
  const dir = mkdtempSync(join(tmpdir(), "weather-owner-test-"));
  try {
    const output = join(dir, "pair.link");
    writeFileSync(join(dir, "origin"), site + "\n");
    writeFileSync(join(dir, "key"), key + "\n", {mode: 0o600});
    const args = [join(import.meta.dir, "pair_owner.py"), "--origin-file", join(dir, "origin"),
      "--key-file", join(dir, "key"), "--output", output];
    expect(execFileSync("python3", args, {encoding: "utf8"})).toBe("");
    expect(statSync(output).mode & 0o777).toBe(0o600);
    const enrollment = new URL(readFileSync(output, "utf8").trim());
    expect(enrollment.origin + enrollment.pathname).toBe(site + "/owner");
    expect(enrollment.search).toBe("");
    expect(enrollment.hash).toMatch(/^#p1\./);
    expect(() => execFileSync("python3", args, {stdio: "ignore"})).toThrow();
    rmSync(output);
    chmodSync(join(dir, "key"), 0o644);
    expect(() => execFileSync("python3", args, {stdio: "ignore"})).toThrow();
    return enrollment.hash.slice(1);
  } finally {rmSync(dir, {recursive: true});}
}

afterEach(() => {setSystemTime();});

test("private issuer link pairs one browser atomically and the session survives subsequent visits", async () => {
  const {env, post, read, db} = setup();
  try {
    const code = issueCode();
    const page = await openOwnerSession(new Request(site + "/owner#" + code), env);
    expect(page.status).toBe(200);
    expect(page.headers.get("cache-control")).toContain("no-store");
    expect(page.headers.get("referrer-policy")).toBe("no-referrer");
    expect(await page.text()).not.toContain(code);
    const responses = await Promise.all([post(code), post(code)]);
    expect(responses.map(r => r.status).sort()).toEqual([204, 409]);
    const set = responses.find(r => r.ok)!.headers.get("set-cookie")!;
    for (const flag of ["Path=/", "Secure", "HttpOnly", "SameSite=Lax", "Max-Age=2592000"]) {
      expect(set).toContain(flag);
    }
    expect(set).not.toContain("Domain=");
    const cookie = set.split(";")[0];
    expect(await read("other=cookie; " + cookie)).toBe(true);
    expect(await read(cookie, "https://other.example.test")).toBe(false);
    expect(await read(cookie, "http://weather.example.test")).toBe(false);
    expect(await read(cookie + "; " + cookie)).toBe(false);
    expect(await read(cookie.slice(0, -9) + "tampered!")).toBe(false);
    expect(await read("__Host-radar-owner=" + code)).toBe(false);
    expect((await post(cookie.split("=")[1])).status).toBe(403);
    expect(await isOwner(new Request(site, {headers: {Cookie: cookie}}), {...env, OWNER_SESSION_KEY: key + "new"})).toBe(false);
    setSystemTime(new Date(Date.now() + 30 * 86400_000 + 1000));
    expect(await read(cookie)).toBe(false);
  } finally {db.close();}
});

test("pairing rejects foreign origins, expired, tampered, and oversized submissions before consumption", async () => {
  const {env, post, db} = setup();
  try {
    const code = issueCode();
    expect((await post(code, "https://other.example.test")).status).toBe(403);
    expect((await post(code.slice(0, -10) + "invalidSig")).status).toBe(403);
    expect((await post("x".repeat(1500))).status).toBe(413);
    expect((await openOwnerSession(new Request(site + "/owner?code=" + code), env)).status).toBe(400);
    expect((await openOwnerSession(new Request(site + "/owner"), {})).status).toBe(503);
    expect((await openOwnerSession(new Request(site + "/owner", {method:"POST", headers:{Origin:site}, body:code}), env)).status).toBe(415);
    setSystemTime(new Date(Date.now() + 901_000));
    expect((await post(code)).status).toBe(403);
    expect(db.query("SELECT count(*) AS n FROM used_pairings").get()).toEqual({n:0});
  } finally {db.close();}
});
