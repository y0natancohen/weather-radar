from __future__ import annotations

from datetime import datetime
from http.client import HTTPConnection
import os
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time


from publish import project
from predictor import CHAMPION
from test_predictor import inputs
from mobile import forecast_v2


PROBE_WORKER = """
import worker from './worker';
export { WeatherOwner } from './worker';

export default {
  async fetch(request, env) {
    const result = await worker.fetch(request, env);
    const response = new Response(result.body, result);
    response.headers.set('X-Routing-Probe', 'worker');
    return response;
  }
};
"""


def wait_for_port(process: subprocess.Popen, log: Path) -> int:
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        match = re.search(r"Ready on http://127\.0\.0\.1:(\d+)", log.read_text())
        if match:
            return int(match.group(1))
        time.sleep(0.1)
    raise RuntimeError("Wrangler did not start on loopback")


def check_champion(connection: HTTPConnection) -> None:
    issue = int(time.time()) // 300 * 300
    grid, coast = inputs(issue)
    grid["published_at"] = coast["published_at"] = issue
    snapshot = CHAMPION.predict(grid, coast, issue)
    connection.request("PUT", "/publish/champion", json.dumps(project(snapshot)),
                       {"Authorization": "Bearer test-only"})
    response = connection.getresponse()
    assert response.status == 204, response.read()
    response.read()
    for lat, lon in [(32.058, 34.7588), (32.058, 34.755)]:
        private = forecast_v2(snapshot, (lat, lon), "current", issue)
        connection.request("POST", "/api/forecast?version=2",
                           json.dumps({"latitude": lat, "longitude": lon}))
        response = connection.getresponse()
        public = json.loads(response.read())
        assert response.status == 200 and public["model"] == private["model"]
        assert len(private["grid"]["intermediate"]) == 9
        for a, b in zip(public["grid"]["intermediate"], private["grid"]["intermediate"], strict=True):
            assert datetime.fromisoformat(a["target_at"]) == datetime.fromisoformat(b["target_at"])
            for key in ("lead_minutes", "rain_threshold", "rain_signal", "probabilities"):
                assert a[key] == b[key], ("intermediate", key)
        for product in ("grid", "coast"):
            assert public[product]["status"] == "fresh"
            for a, b in zip(public[product]["forecasts"], private[product]["forecasts"], strict=True):
                for key in ("lead_minutes", "rain_threshold", "rain_signal",
                            "probabilities" if product == "grid" else "wet_probability"):
                    assert a[key] == b[key], (product, key)


def check_routes(port: int) -> None:
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        check_champion(connection)
        for path in (
            "/app.js", "/bars.js", "/style.css", "/observations.js", "/sw.js",
            "/manifest.webmanifest", "/icon-192.png", "/icon-512.png", "/replay.css", "/replay.js",
        ):
            connection.request("GET", path)
            response = connection.getresponse()
            assert response.status == 200 and response.read(), path
            assert response.getheader("X-Routing-Probe") is None, f"{path} invoked the Worker"

        for path in ("/", "/index.html"):
            connection.request("GET", path)
            response = connection.getresponse()
            assert response.status == 200 and b"data-city" in response.read(), path
            assert response.getheader("X-Routing-Probe") == "worker", path

        for path in ("/replay", "/replay/", "/replay.html"):
            connection.request("GET", path)
            response = connection.getresponse()
            response.read()
            assert response.status == 303 and response.getheader("Location") == "/owner", path
            assert response.getheader("X-Routing-Probe") == "worker", path
    finally:
        connection.close()


def main() -> None:
    source = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temporary:
        staging = Path(temporary)
        serving = staging / "serving"
        ignore = shutil.ignore_patterns(
            ".assets", ".wrangler", "__pycache__", "node_modules",
            ".dev.vars", ".dev.vars.*", ".env", ".env.*",
        )
        shutil.copytree(source, serving, ignore=ignore)
        worker_dir = serving / "public"
        (worker_dir / ".dev.vars").write_text("PUBLISH_KEY=test-only\n")
        (worker_dir / "routing-probe.ts").write_text(PROBE_WORKER)
        log = staging / "wrangler.log"
        command = [
            "bunx", "wrangler@4.173.1", "dev", "routing-probe.ts", "--local",
            "--ip", "127.0.0.1", "--port", "0", "--inspector-port", "0",
            "--show-interactive-dev-session=false",
        ]
        with log.open("w") as output:
            process = subprocess.Popen(
                command, cwd=worker_dir, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True, env={**os.environ, "WRANGLER_SEND_METRICS": "false"},
            )
            try:
                check_routes(wait_for_port(process, log))
            except (AssertionError, OSError, RuntimeError) as error:
                raise RuntimeError(f"{error}\n{log.read_text()}") from error
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                    raise


if __name__ == "__main__":
    main()
