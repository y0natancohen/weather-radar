"""Loopback HTTP inference for the five-class and Coast binary champions (Python 3.6+)."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path

import coast_binary
import coast_blend

LOCK = Path(__file__).resolve().parents[1] / "research/37-transitions/lock.json"
DIGEST = "0fbc6d6c50e21653ce794fc0c343eea628391c99464d0a0480b7b2c30753465c"
CLASSES = ["dry", "very light", "light", "moderate", "heavy"]


def load_model(path=LOCK):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != DIGEST:
        raise ValueError("Champion parameter checksum mismatch")
    lock = json.loads(body)
    return lock["growth_coefficients"], lock["wet_shares"]


def predict(model, growth):
    if type(growth) not in (int, float) or not 0 <= growth <= 1:
        raise ValueError("growth must be a finite radar score between 0 and 1")
    coefficients, shares = model
    z = (growth - coefficients["mean"][0]) / coefficients["scale"][0]
    offset, slope = coefficients["beta"]
    rain = 1 / (1 + math.exp(-(offset + slope * max(-10, min(10, z)))))
    return dict(model="calibrated_radar_growth", lock_sha256=DIGEST, lead_minutes=15,
                classes=CLASSES, probabilities=[1-rain] + [rain*s for s in shares])


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def reply(self, status, value):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status":"ready", "lock_sha256":DIGEST, "coast_binary_sha256":coast_blend.DIGEST, "coast_binary_model":coast_blend.MODEL})
        else:
            self.reply(404, {"error":"Unknown endpoint"})

    def do_POST(self):
        if self.path not in ("/predict", "/predict/coast"):
            self.reply(404, {"error":"Unknown endpoint"})
            return
        try:
            size = int(self.headers["Content-Length"])
            limit = 16384 if self.path == "/predict/coast" else 1024
            if not 0 < size <= limit:
                raise ValueError("Expected a JSON body of at most %d bytes" % limit)
            data = json.loads(self.rfile.read(size))
            if self.path == "/predict/coast":
                required = {"lead_minutes", "reference_wet_probability", "active", "features"}
                if not isinstance(data, dict) or set(data) not in (required, required | {"subsets"}):
                    raise ValueError("Expected lead_minutes, reference_wet_probability, active and features")
                result = coast_blend.predict(self.server.coast_blend, self.server.coast_model, **data)
            else:
                if not isinstance(data,dict) or set(data) != {"growth"}:
                    raise ValueError("Expected one field named growth")
                result = predict(self.server.model, data["growth"])
        except (ValueError, TypeError) as exc:
            self.reply(400, {"error":str(exc)})
            return
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    model = load_model()
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    server.model = model
    server.coast_model = coast_binary.load_model()
    server.coast_blend = coast_blend.load_model()
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
