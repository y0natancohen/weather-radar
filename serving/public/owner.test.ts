import {afterEach, expect, setSystemTime, spyOn, test} from "bun:test";
import {exportJWK, generateKeyPair, SignJWT} from "jose";
import {isOwner, openOwnerSession} from "./owner";

const origin = "https://weather.example.test";
const env = {
  ACCESS_ISSUER: "https://example.cloudflareaccess.com", ACCESS_AUD: "weather-audience",
  OWNER_EMAIL: "owner@example.test", OWNER_SESSION_KEY: "fixture-only-session-key-of-at-least-32-bytes"
};
const keys = await generateKeyPair("RS256");
const otherKeys = await generateKeyPair("RS256");
const jwk = {...await exportJWK(keys.publicKey), alg: "RS256", use: "sig", kid: "first"};
const otherJwk = {...await exportJWK(otherKeys.publicKey), alg: "RS256", use: "sig", kid: "second"};

async function assertion(claims: Record<string, unknown> = {}, key = keys.privateKey, kid = "first") {
  const now = Math.floor(Date.now() / 1000);
  return new SignJWT({
    iss: env.ACCESS_ISSUER, aud: [env.ACCESS_AUD], email: env.OWNER_EMAIL, type: "app",
    sub: "test-user", iat: now, nbf: now - 1, exp: now + 3600, ...claims
  }).setProtectedHeader({alg: "RS256", kid}).sign(key);
}

function signIn(token: string, config = env) {
  return openOwnerSession(new Request(origin + "/owner", {headers: {"Cf-Access-Jwt-Assertion": token}}), config);
}

function read(cookie: string, base = origin, config = env) {
  return isOwner(new Request(base + "/api/observations/status", {headers: {Cookie: cookie}}), config);
}

// MOCK: Cloudflare's certificate service has no sandbox for locally signed assertions.
function keyService(published = [jwk], status = 200) {
  return spyOn(globalThis, "fetch").mockImplementation((async (url: string | URL) => {
    expect(new URL(url).pathname).toBe("/cdn-cgi/access/certs");
    return Response.json({keys: published}, {status});
  }) as typeof fetch);
}
afterEach(() => {setSystemTime();});

test("verified owner gets a host-only session tied to the host, Access identity, app and expiration", async () => {
  const remote = keyService();
  try {
    const response = await signIn(await assertion());
    expect(response.status).toBe(303);
    expect(response.headers.get("location")).toBe("/");
    expect(response.headers.get("cache-control")).toContain("no-store");
    const set = response.headers.get("set-cookie")!;
    for (const flag of ["Path=/", "Secure", "HttpOnly", "SameSite=Lax"]) expect(set).toContain(flag);
    expect(set).not.toContain("Domain=");
    const cookie = set.split(";")[0];
    expect(await read("other=cookie; " + cookie)).toBe(true);
    expect(await read(cookie, "https://another.example.test")).toBe(false);
    expect(await read(cookie, "http://weather.example.test")).toBe(false);
    expect(await read(cookie, origin, {...env, OWNER_EMAIL: "other@example.test"})).toBe(false);
    expect(await read(cookie, origin, {...env, ACCESS_AUD: "other-audience"})).toBe(false);
    expect(await read(cookie, origin, {...env, OWNER_SESSION_KEY: env.OWNER_SESSION_KEY + "new"})).toBe(false);
    expect(await read(cookie + "; " + cookie)).toBe(false);
    expect(await read(cookie.slice(0, -12) + "invalid")).toBe(false);
    setSystemTime(new Date(Date.now() + 3_601_000));
    expect(await read(cookie)).toBe(false);
  } finally {remote.mockRestore();}
});

test("Access assertion must be an original, current owner application token for this audience", async () => {
  const remote = keyService();
  try {
    const now = Math.floor(Date.now() / 1000);
    for (const changes of [
      {sub: ""}, {sub: 5}, {email: "guest@example.test"}, {type: "org"}, {iss: origin},
      {aud: ["other"]}, {exp: undefined}, {exp: now}, {nbf: now + 90}, {iat: now + 90}
    ]) {
      const response = await signIn(await assertion(changes));
      expect(response.status).toBe(403);
      expect(response.headers.get("set-cookie")).toBeNull();
    }
    expect((await signIn(await assertion({}, otherKeys.privateKey))).status).toBe(403);
    expect((await signIn("malformed")).status).toBe(403);
    expect((await signIn("x".repeat(16385))).status).toBe(403);
    const unsignedIdentity = new Request(origin + "/owner", {headers: {"Cf-Access-Authenticated-User-Email": env.OWNER_EMAIL}});
    expect((await openOwnerSession(unsignedIdentity, env)).status).toBe(403);
    expect((await openOwnerSession(unsignedIdentity, {})).status).toBe(503);
    expect(await isOwner(unsignedIdentity, {})).toBe(false);
  } finally {remote.mockRestore();}
});

test("a rotating key becomes eligible after the JWKS cooldown; identity service outages fail closed", async () => {
  const changing = {...env, ACCESS_ISSUER: "https://rotation.cloudflareaccess.com"};
  const published = [jwk];
  const remote = keyService(published);
  try {
    const claims = {iss: changing.ACCESS_ISSUER};
    expect((await signIn(await assertion(claims), changing)).status).toBe(303);
    published.push(otherJwk);
    const rotated = await assertion(claims, otherKeys.privateKey, otherJwk.kid);
    expect((await signIn(rotated, changing)).status).toBe(403);
    setSystemTime(new Date(Date.now() + 31_000));
    expect((await signIn(rotated, changing)).status).toBe(303);
    expect(remote).toHaveBeenCalledTimes(2);
  } finally {remote.mockRestore();}
  const offline = keyService([], 503);
  try {
    const config = {...env, ACCESS_ISSUER: "https://unavailable.cloudflareaccess.com"};
    const result = await signIn(await assertion({iss: config.ACCESS_ISSUER}), config);
    expect(result.status).toBe(503);
    expect(result.headers.get("set-cookie")).toBeNull();
  } finally {offline.mockRestore();}
});
