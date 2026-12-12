import {createRemoteJWKSet, errors, jwtVerify, SignJWT} from "jose";

export type OwnerEnv = {
  ACCESS_ISSUER?: string;
  ACCESS_AUD?: string;
  OWNER_EMAIL?: string;
  OWNER_SESSION_KEY?: string;
};

const cookieName = "__Host-radar-owner";
const sessionType = "radar-owner+jwt";
const encoder = new TextEncoder();
let accessKeys: {issuer: string; get: ReturnType<typeof createRemoteJWKSet>} | undefined;

function configured(env: OwnerEnv): env is Required<OwnerEnv> {
  return typeof env.ACCESS_ISSUER === "string" &&
    /^https:\/\/[a-z0-9-]+\.cloudflareaccess\.com$/.test(env.ACCESS_ISSUER) &&
    Boolean(env.ACCESS_AUD && env.OWNER_EMAIL) &&
    typeof env.OWNER_SESSION_KEY === "string" && env.OWNER_SESSION_KEY.length >= 32;
}

function keysFor(issuer: string) {
  if (accessKeys?.issuer !== issuer) {
    accessKeys = {issuer, get: createRemoteJWKSet(new URL("/cdn-cgi/access/certs", issuer))};
  }
  return accessKeys.get;
}

function sessionAudience(request: Request, env: Required<OwnerEnv>) {
  return new URL(request.url).origin + "#" + env.ACCESS_AUD;
}

function authorizationError(status: number, message: string) {
  return new Response(message, {
    status, headers: {"Cache-Control": "private, no-store", "Content-Type": "text/plain; charset=utf-8"}
  });
}

function invalidToken(error: unknown) {
  return error instanceof errors.JWSInvalid || error instanceof errors.JWTInvalid ||
    error instanceof errors.JWTClaimValidationFailed || error instanceof errors.JWTExpired ||
    error instanceof errors.JWSSignatureVerificationFailed || error instanceof errors.JOSEAlgNotAllowed ||
    error instanceof errors.JWKSNoMatchingKey || error instanceof errors.JOSENotSupported;
}

export async function openOwnerSession(request: Request, env: OwnerEnv): Promise<Response> {
  if (!configured(env)) return authorizationError(503, "Owner access has not been configured.");
  if (request.method !== "GET" || new URL(request.url).protocol !== "https:") {
    return authorizationError(403, "Open Owner access from the HTTPS forecast page.");
  }
  const assertion = request.headers.get("Cf-Access-Jwt-Assertion");
  if (!assertion || assertion.length > 16384) return authorizationError(403, "Sign in with the owner account.");
  let expiration: number;
  try {
    const {payload} = await jwtVerify(assertion, keysFor(env.ACCESS_ISSUER), {
      algorithms: ["RS256"], issuer: env.ACCESS_ISSUER, audience: env.ACCESS_AUD,
      requiredClaims: ["exp", "iat", "sub", "type", "email"]
    });
    if (payload.type !== "app" || typeof payload.sub !== "string" || !payload.sub ||
        typeof payload.iat !== "number" || payload.iat > Math.floor(Date.now() / 1000) ||
        typeof payload.email !== "string" ||
        payload.email.toLowerCase() !== env.OWNER_EMAIL.toLowerCase() ||
        !Number.isSafeInteger(payload.exp) || typeof payload.exp !== "number") {
      return authorizationError(403, "Sign in with the owner account.");
    }
    expiration = payload.exp;
  } catch (error) {
    if (invalidToken(error)) return authorizationError(403, "Sign in with the owner account.");
    if (error instanceof errors.JOSEError || error instanceof TypeError) {
      return authorizationError(503, "The identity service is unavailable. Try again.");
    }
    throw error;
  }

  const session = await new SignJWT({})
    .setProtectedHeader({alg: "HS256", typ: sessionType})
    .setIssuer(env.ACCESS_ISSUER).setAudience(sessionAudience(request, env))
    .setSubject(env.OWNER_EMAIL.toLowerCase()).setExpirationTime(expiration)
    .sign(encoder.encode(env.OWNER_SESSION_KEY));
  const maxAge = expiration - Math.floor(Date.now() / 1000);
  if (maxAge <= 0) return authorizationError(403, "Your session expired. Sign in again.");
  return new Response(null, {status: 303, headers: {
    Location: "/", "Cache-Control": "private, no-store",
    "Set-Cookie": `${cookieName}=${session}; Path=/; Max-Age=${maxAge}; Secure; HttpOnly; SameSite=Lax`
  }});
}

export async function isOwner(request: Request, env: OwnerEnv): Promise<boolean> {
  if (!configured(env) || new URL(request.url).protocol !== "https:") return false;
  const cookie = request.headers.get("Cookie");
  if (!cookie || cookie.length > 16384) return false;
  const prefix = cookieName + "=";
  const matches = cookie.split(";").map(item => item.trim()).filter(item => item.startsWith(prefix));
  if (matches.length !== 1 || matches[0].length > 2048) return false;
  try {
    await jwtVerify(matches[0].slice(prefix.length), encoder.encode(env.OWNER_SESSION_KEY), {
      algorithms: ["HS256"], typ: sessionType, issuer: env.ACCESS_ISSUER, audience: sessionAudience(request, env),
      subject: env.OWNER_EMAIL.toLowerCase(), requiredClaims: ["exp"]
    });
    return true;
  } catch (error) {
    if (invalidToken(error)) return false;
    throw error;
  }
}
