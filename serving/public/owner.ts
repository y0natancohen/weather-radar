import {apiError, readBody} from "./private-api";

export type OwnerEnv = {
  OWNER_SESSION_KEY?: string;
  WEATHER_OWNER?: {getByName(name: string): {fetch(request: Request): Promise<Response>}};
};

const encoder = new TextEncoder();
const cookieName = "__Host-radar-owner";
const lifetime = {p1: 15 * 60, s1: 30 * 86400};
type TokenKind = keyof typeof lifetime;

function base64url(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

function validKey(key: string | undefined): key is string {
  return typeof key === "string" && /^[!-~]{32,256}$/.test(key);
}

async function signOrVerifyKey(secret: string) {
  return crypto.subtle.importKey("raw", encoder.encode(secret), {name: "HMAC", hash: "SHA-256"}, false, ["sign", "verify"]);
}

async function verify(token: string, kind: TokenKind, origin: string, secret: string) {
  const match = /^([ps]1)\.(\d{10})\.([A-Za-z0-9_-]{22})\.([A-Za-z0-9_-]{43})$/.exec(token);
  if (!match || match[1] !== kind) return null;
  const expires = Number(match[2]);
  const now = Math.floor(Date.now() / 1000);
  if (expires <= now || expires > now + lifetime[kind]) return null;
  const signature = Uint8Array.from(atob(match[4].replaceAll("-", "+").replaceAll("_", "/")), char => char.charCodeAt(0));
  const message = encoder.encode(origin + "\n" + token.slice(0, token.lastIndexOf(".")));
  if (!await crypto.subtle.verify("HMAC", await signOrVerifyKey(secret), signature, message)) return null;
  return {nonce: match[3], expires};
}

function pairingPage(): Response {
  const nonce = base64url(crypto.getRandomValues(new Uint8Array(16)));
  const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pair this browser · Tel Aviv Radar</title><link rel="stylesheet" href="/style.css"></head>
<body><main><h1>Pair this browser</h1>
<form id="pair"><label for="code">One-time pairing link or code</label>
<input id="code" type="password" autocomplete="off" spellcheck="false" required>
<button type="submit">Enable weather tagging</button></form>
<p id="status" role="status">Use the private pairing link from your Mac. It expires in 15 minutes.</p>
<a href="/">Back to forecast</a></main>
<script nonce="${nonce}">
const field = document.getElementById("code");
const form = document.getElementById("pair");
const status = document.getElementById("status");
if (location.hash) {
  field.value = location.hash.slice(1);
  history.replaceState(null, "", location.pathname);
}
form.addEventListener("submit", async event => {
  event.preventDefault();
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    const input = field.value.trim();
    const code = input.slice(input.lastIndexOf("#") + 1);
    const result = await fetch("/owner", {method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({code})});
    if (result.ok) { location.replace("/"); return; }
    status.textContent = (await result.json()).error.message;
  } catch {
    status.textContent = "Could not confirm pairing. Check your connection and try again.";
  } finally { button.disabled = false; }
});
</script></body></html>`;
  return new Response(html, {headers: {
    "Content-Type": "text/html; charset=utf-8", "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": `default-src 'none'; script-src 'nonce-${nonce}'; style-src 'self'; connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'`
  }});
}

export async function openOwnerSession(request: Request, env: OwnerEnv): Promise<Response> {
  const url = new URL(request.url);
  if (url.protocol !== "https:" || url.search) return apiError(400, "Open the HTTPS pairing link.");
  if (!validKey(env.OWNER_SESSION_KEY) || !env.WEATHER_OWNER) return apiError(503, "Owner pairing is unavailable.");
  if (request.method === "GET") return pairingPage();
  if (request.method !== "POST") return apiError(405, "Pair from the forecast page.");
  if (request.headers.get("Origin") !== url.origin || request.headers.get("Sec-Fetch-Site") === "cross-site") {
    return apiError(403, "Open the pairing page on this site.");
  }
  if (request.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json") {
    return apiError(415, "Send the pairing code as JSON.");
  }
  const body = await readBody(request, 1024);
  if (body instanceof Response) return body;
  let payload;
  try { payload = JSON.parse(new TextDecoder().decode(body)); }
  catch (error) {
    if (error instanceof SyntaxError) return apiError(400, "Invalid pairing request.");
    throw error;
  }
  const pairing = typeof payload?.code === "string" &&
    await verify(payload.code, "p1", url.origin, env.OWNER_SESSION_KEY);
  if (!pairing) return apiError(403, "This pairing code is invalid or expired. Get a new link from your Mac.");
  let consumed: Response;
  try {
    consumed = await env.WEATHER_OWNER.getByName("owner").fetch(new Request("https://internal/consume", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(pairing)
    }));
  } catch {
    return apiError(503, "Pairing could not be confirmed. Please try again.");
  }
  if (consumed.status === 409) return apiError(409, "This code has already been used. Get a new link from your Mac.");
  if (consumed.status !== 204) return apiError(503, "Pairing could not be confirmed. Please try again.");

  const expires = Math.floor(Date.now() / 1000) + lifetime.s1;
  const fields = `s1.${expires}.${base64url(crypto.getRandomValues(new Uint8Array(16)))}`;
  const mac = await crypto.subtle.sign("HMAC", await signOrVerifyKey(env.OWNER_SESSION_KEY),
    encoder.encode(url.origin + "\n" + fields));
  const cookie = `${cookieName}=${fields}.${base64url(new Uint8Array(mac))}`;
  return new Response(null, {status: 204, headers: {
    "Cache-Control": "private, no-store",
    "Set-Cookie": `${cookie}; Path=/; Max-Age=${lifetime.s1}; Secure; HttpOnly; SameSite=Lax`
  }});
}

export async function isOwner(request: Request, env: OwnerEnv): Promise<boolean> {
  const url = new URL(request.url);
  if (!validKey(env.OWNER_SESSION_KEY) || url.protocol !== "https:") return false;
  const cookie = request.headers.get("Cookie");
  if (!cookie || cookie.length > 16384) return false;
  const prefix = cookieName + "=";
  const matches = cookie.split(";").map(item => item.trim()).filter(item => item.startsWith(prefix));
  return matches.length === 1 && Boolean(await verify(matches[0].slice(prefix.length), "s1", url.origin, env.OWNER_SESSION_KEY));
}
