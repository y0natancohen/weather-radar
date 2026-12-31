import {weatherActions} from "./weather-actions.mjs";

interface PrivateService {
  fetch(request: Request): Promise<Response>;
}

const routes = new Map(Object.entries(weatherActions).map(([action, [method, target]]) =>
  [action === "forecast" ? "/api/owner-forecast" : target, {action, method}]));

export function isPrivateApi(path: string): boolean {
  return routes.has(path);
}

export function apiError(status: number, message: string): Response {
  return Response.json({error: {message}}, {status, headers: {"Cache-Control": "private, no-store"}});
}

// Tabs can keep polling across a rollout. The old legend would mislabel all four wet classes.
export function checkForecastScale(request: Request): Response | undefined {
  const browser = request.headers.has("Origin") || request.headers.has("Sec-Fetch-Site");
  if (browser && request.headers.get("X-Rain-Scale") !== "peak3-v2")
    return apiError(409, "Forecast categories have changed. Reload this page.");
}

export async function readBody(request: Request, limit: number): Promise<Uint8Array | Response> {
  const size = Number(request.headers.get("Content-Length"));
  if (size > limit) return apiError(413, "Request too large.");
  const reader = request.body?.getReader();
  if (!reader) return apiError(400, "Missing request body.");
  const buffer = new Uint8Array(limit);
  let length = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if (length + value.length > limit) {
      await reader.cancel();
      return apiError(413, "Request too large.");
    }
    buffer.set(value, length);
    length += value.length;
  }
  return buffer.slice(0, length);
}

export async function privateApi(request: Request, service: PrivateService | undefined): Promise<Response> {
  const url = new URL(request.url);
  const route = routes.get(url.pathname);
  const method = route?.method;
  if (!route || method !== request.method) return apiError(405, "Method unavailable.");
  if (url.pathname !== "/api/history" && url.search) return apiError(400, "Unexpected query.");
  let input: unknown = null;
  if (route.action === "stormReplay") {
    const params = url.searchParams;
    if (Array.from(params).length !== 2 || !params.has("start") || !params.has("end")) return apiError(400, "Invalid replay range.");
    input = {start: params.get("start"), end: params.get("end")};
  }
  if (method === "POST") {
    if (request.headers.get("Origin") !== url.origin || request.headers.get("Sec-Fetch-Site") === "cross-site")
      return apiError(403, "Open the forecast page to submit this request.");
    if (request.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json")
      return apiError(415, "Send a JSON request.");
    if (route.action === "forecast") {
      const error = checkForecastScale(request);
      if (error) return error;
    }
    const limit = url.pathname.startsWith("/api/push/") ? 4096 : 1024;
    const data = await readBody(request, limit);
    if (data instanceof Response) return data;
    try { input = JSON.parse(new TextDecoder().decode(data)); }
    catch { return apiError(400, "Invalid JSON."); }
  }
  if (!service) return apiError(503, "The private weather service is unavailable. Please retry.");
  try {
    const upstream = await service.fetch(new Request("https://weather.internal/call", {
      method: "POST", body: JSON.stringify({action: route.action, input}),
      headers: {"Content-Type": "application/json"}, redirect: "manual", signal: AbortSignal.timeout(10000)
    }));
    if (upstream.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json")
      return apiError(503, "The private weather service is unavailable. Please retry.");
    return new Response(upstream.body, {status: upstream.status, headers: {
      "Content-Type": "application/json", "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"
    }});
  } catch {
    return apiError(503, "The private weather service is unavailable. Please retry.");
  }
}
