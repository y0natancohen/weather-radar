import {apiError} from "./private-api";

type Pending = {socket: WebSocket; finish(response: Response): void};

export class WeatherOwner {
  private pending = new Map<string, Pending>();

  constructor(private state: DurableObjectState) {
    state.storage.sql.exec("CREATE TABLE IF NOT EXISTS used_pairings(nonce TEXT PRIMARY KEY, expires INTEGER NOT NULL)");
  }

  async fetch(request: Request): Promise<Response> {
    const path = new URL(request.url).pathname;
    if (path === "/consume" && request.method === "POST") {
      const {nonce, expires} = await request.json() as {nonce: string; expires: number};
      const now = Math.floor(Date.now() / 1000);
      if (typeof nonce !== "string" || nonce.length > 128 || !Number.isSafeInteger(expires) || expires <= now)
        return new Response(null, {status: 400});
      const sql = this.state.storage.sql;
      sql.exec("DELETE FROM used_pairings WHERE expires <= ?", now);
      const inserted = sql.exec("INSERT OR IGNORE INTO used_pairings VALUES (?, ?) RETURNING nonce", nonce, expires);
      return new Response(null, {status: inserted.toArray().length ? 204 : 409});
    }
    if (path === "/connect" && request.headers.get("Upgrade")?.toLowerCase() === "websocket") {
      const sockets = new WebSocketPair();
      for (const previous of this.state.getWebSockets("jetson")) {
        this.disconnected(previous);
        previous.close(1000, "New connection");
      }
      this.state.setWebSocketAutoResponse(new WebSocketRequestResponsePair("weather-ping", "weather-pong"));
      this.state.acceptWebSocket(sockets[1], ["jetson"]);
      return new Response(null, {status: 101, webSocket: sockets[0]});
    }
    if (path !== "/call" || request.method !== "POST") return new Response(null, {status: 404});
    const {action, input} = await request.json() as {action: string; input: unknown};
    const socket = this.state.getWebSockets("jetson").find(ws => ws.readyState === 1);
    if (!socket || this.pending.size >= 12) return this.unavailable();
    const id = crypto.randomUUID();
    return new Promise(resolve => {
      const finish = (response: Response) => {
        clearTimeout(timer);
        this.pending.delete(id);
        resolve(response);
      };
      const timer = setTimeout(() => finish(this.unavailable()), 9000);
      this.pending.set(id, {socket, finish});
      try {
        socket.send(JSON.stringify({id, action, input}));
      } catch {
        finish(this.unavailable());
      }
    });
  }

  webSocketMessage(socket: WebSocket, message: string | ArrayBuffer) {
    if (typeof message !== "string" || message.length > 16 * 1024 * 1024) {
      socket.close(1009, "Invalid reply");
      return;
    }
    const reply = JSON.parse(message);
    const wait = this.pending.get(reply.id);
    if (!wait || wait.socket !== socket) return;
    if (typeof reply.body !== "string" || !Number.isInteger(reply.status) || reply.status < 200 || reply.status > 599) {
      wait.finish(this.unavailable());
      return;
    }
    wait.finish(new Response(reply.body, {status: reply.status, headers: {"Content-Type": "application/json"}}));
  }

  webSocketClose(socket: WebSocket, code: number) {
    this.disconnected(socket);
    if (code !== 1006) socket.close(1000);
  }

  webSocketError(socket: WebSocket) { this.disconnected(socket); }

  private unavailable() { return apiError(503, "The Jetson is unavailable. Please retry."); }

  private disconnected(socket: WebSocket) {
    for (const call of this.pending.values()) {
      if (call.socket === socket) call.finish(this.unavailable());
    }
  }
}
