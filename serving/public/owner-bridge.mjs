import {readFile} from "node:fs/promises";
import {pathToFileURL} from "node:url";
import {setTimeout as sleep} from "node:timers/promises";
import {weatherActions} from "./weather-actions.mjs";

export async function weatherReply(message, fetchWeather = fetch) {
  const {id, action, input} = message;
  if (typeof id !== "string" || id.length !== 36 || !Object.hasOwn(weatherActions, action))
    throw new Error("Invalid weather operation");
  const [method, path] = weatherActions[action];
  const url = new URL(path, "http://127.0.0.1:8767");
  if (action === "stormReplay") {
    for (const key of ["start", "end"]) {
      if (typeof input?.[key] !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(input[key]))
        return {id, status: 400, body: JSON.stringify({error:{message:"Invalid replay date."}})};
      url.searchParams.set(key, input[key]);
    }
  }
  const response = await fetchWeather(url, {
    method, redirect: "error", signal: AbortSignal.timeout(8000),
    headers: method === "POST" ? {"Content-Type":"application/json"} : {},
    body: method === "POST" ? JSON.stringify(input) : undefined
  });
  if (response.headers.get("Content-Type")?.split(";")[0] !== "application/json")
    throw new Error("Invalid weather service response");
  const size = Number(response.headers.get("Content-Length"));
  if (!Number.isSafeInteger(size) || size <= 0 || size > 6 * 1024 * 1024) throw new Error("Invalid weather response length");
  return {id, status: response.status, body: await response.text()};
}

function connect(url, key) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url, {headers:{Authorization:"Bearer " + key}});
    let heartbeat, awaitingPong = false, active = 0, connectedAt;
    const deadline = setTimeout(() => ws.close(), 15000);
    ws.onopen = () => {
      clearTimeout(deadline);
      connectedAt = Date.now();
      heartbeat = setInterval(() => {
        if (awaitingPong) { ws.close(); return; }
        awaitingPong = true;
        ws.send("weather-ping");
      }, 45000);
    };
    ws.onmessage = async ({data}) => {
      if (data === "weather-pong") { awaitingPong = false; return; }
      if (typeof data !== "string" || data.length > 16384 || active >= 12) { ws.close(1008); return; }
      let message;
      active++;
      try {
        message = JSON.parse(data);
        const reply = await weatherReply(message);
        if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(reply));
      } catch {
        if (ws.readyState === WebSocket.OPEN && typeof message?.id === "string")
          ws.send(JSON.stringify({id:message.id, status:503, body:'{"error":{"message":"The weather service is unavailable. Please retry."}}'}));
        console.error("Weather request failed");
      } finally { active--; }
    };
    ws.onerror = () => { console.error("Weather connection failed"); };
    ws.onclose = () => {
      clearTimeout(deadline);
      clearInterval(heartbeat);
      if (!connectedAt) reject(new Error("Weather connection was not established"));
      else resolve(Date.now() - connectedAt);
    };
  });
}

async function main() {
  const [originFile, keyFile] = process.argv.slice(2);
  const origin = new URL((await readFile(originFile, "utf8")).trim());
  const key = (await readFile(keyFile, "utf8")).trim();
  if (origin.protocol !== "https:" || origin.href !== origin.origin + "/" || key.length < 32)
    throw new Error("Invalid private weather connection configuration");
  const url = new URL("/_weather/connect", origin);
  url.protocol = "wss:";
  let delay = 1000;
  for (;;) {
    try {
      if (await connect(url, key) > 45000) delay = 1000;
    } catch { console.error("Retrying weather connection"); }
    await sleep(delay + Math.random() * 500);
    delay = Math.min(60000, delay * 2);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main();
