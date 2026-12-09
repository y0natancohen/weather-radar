"""Send one private, content-free Web Push reminder for an expired weather tag."""
import argparse
import base64
from contextlib import closing, contextmanager
from functools import lru_cache
from http.client import HTTPSConnection, HTTPException
import json
import logging
import os
import re
import sqlite3
import time
from urllib.parse import urlsplit

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

import eyewitness


class InvalidSubscription(ValueError):
    pass


def millis():
    return int(time.time() * 1000)


@contextmanager
def database(path):
    # sqlite3 opens new files using the process umask. The database contains device tokens.
    os.close(os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600))
    with closing(sqlite3.connect(str(path))) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, pem BLOB NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS subscriptions (
                endpoint TEXT PRIMARY KEY, enrolled INTEGER NOT NULL,
                attempted TEXT, retry_at INTEGER NOT NULL DEFAULT 0)""")
        yield db


def identity(db):
    row = db.execute("SELECT pem FROM identity WHERE id=1").fetchone()
    if row:
        return row[0]
    key = ec.generate_private_key(ec.SECP256R1(), default_backend())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    with db:
        db.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (pem,))
    return db.execute("SELECT pem FROM identity WHERE id=1").fetchone()[0]


def encoded(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def public_point(key):
    numbers = key.public_key().public_numbers()
    return encoded(b"\x04" + numbers.x.to_bytes(32, "big") + numbers.y.to_bytes(32, "big"))


def public_key(path):
    with database(path) as db:
        pem = identity(db)
    return public_point(serialization.load_pem_private_key(pem, None, default_backend()))


def endpoint_from(payload):
    if not isinstance(payload, dict):
        raise InvalidSubscription("Supply a push subscription.")
    endpoint = payload.get("endpoint")
    if not isinstance(endpoint, str) or not re.fullmatch(r"[!-~]{1,3072}", endpoint):
        raise InvalidSubscription("Invalid notification endpoint.")
    try:
        address = urlsplit(endpoint)
        host = address.hostname or ""
    except ValueError:
        raise InvalidSubscription("Invalid notification endpoint.")
    trusted = (host == "fcm.googleapis.com" or host == "updates.push.services.mozilla.com"
               or host.endswith(".push.apple.com") or host.endswith(".notify.windows.com"))
    if (not trusted or address.scheme != "https" or address.netloc != host
            or not address.path.startswith("/") or len(address.path) < 2
            or address.fragment or "\\" in endpoint):
        raise InvalidSubscription("This notification provider is unsupported.")
    return endpoint


def subscribe(path, payload, now=None):
    endpoint = endpoint_from(payload)
    with database(path) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM subscriptions WHERE endpoint=?", (endpoint,)).fetchone():
            return
        if db.execute("SELECT count(*) FROM subscriptions").fetchone()[0] >= 32:
            raise InvalidSubscription("The device subscription limit has been reached.")
        db.execute("INSERT INTO subscriptions(endpoint,enrolled) VALUES (?,?)",
                   (endpoint, millis() if now is None else now))


def unsubscribe(path, payload):
    with database(path) as db, db:
        db.execute("DELETE FROM subscriptions WHERE endpoint=?", (endpoint_from(payload),))


@lru_cache(maxsize=16)
def authorization(pem, audience, contact, hour):
    key = serialization.load_pem_private_key(pem, None, default_backend())
    claims = dict(aud=audience, sub=contact, exp=(hour + 12) * 3600)
    header = encoded(b'{"typ":"JWT","alg":"ES256"}')
    body = encoded(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    token = header + "." + body
    signature = key.sign(token.encode("ascii"), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(signature)
    raw = encoded(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    return "vapid t={}.{}, k={}".format(token, raw, public_point(key))


def send(endpoint, pem, contact, now, ttl):
    address = urlsplit(endpoint_from({"endpoint": endpoint}))
    auth = authorization(pem, "https://" + address.netloc, contact, now // 3600000)
    headers = {"Authorization": auth, "TTL": str(ttl), "Urgency": "high", "Topic": "weather-tag-expiry"}
    target = address.path + ("?" + address.query if address.query else "")
    # Connect directly to the verified provider. A redirect cannot receive this device token.
    with closing(HTTPSConnection(address.hostname, timeout=5)) as connection:
        connection.request("POST", target, body=b"", headers=headers)
        response = connection.getresponse()
        retry = response.getheader("Retry-After", "30")
        delay = int(retry) if re.fullmatch(r"[0-9]{1,7}", retry) else 60
        return response.status, max(15, delay)


GRACE_MS = 5 * 60 * 1000


def run_once(path, observations_path, now_ms=None, contact=None, sender=send):
    now = millis() if now_ms is None else now_ms
    latest = eyewitness.status(observations_path, now)["latest"]
    if latest is None or latest["condition"] == "no data":
        return
    expiry = latest["expires_at"]
    if not expiry <= now < expiry + GRACE_MS:
        return
    with database(path) as db:
        devices = db.execute("""SELECT endpoint FROM subscriptions WHERE enrolled <= ?
            AND (attempted IS NOT ? OR (retry_at > 0 AND retry_at <= ?))""",
                             (expiry, latest["id"], now)).fetchall()
        if not devices:
            return
        pem = identity(db)
        for (endpoint,) in devices:
            now = millis() if now_ms is None else now_ms
            current = eyewitness.status(observations_path, now)["latest"]
            ttl = (expiry + GRACE_MS - now) // 1000
            if current is None or current["id"] != latest["id"] or ttl <= 0:
                return
            # Commit the attempt before dispatch. Ambiguous delivery (e.g. worker loss)
            # must not produce duplicate reminders after restart.
            with db:
                changed = db.execute("""UPDATE subscriptions SET attempted=?,retry_at=0
                    WHERE endpoint=? AND enrolled <= ?
                    AND (attempted IS NOT ? OR (retry_at > 0 AND retry_at <= ?))""",
                    (latest["id"], endpoint, expiry, latest["id"], now)).rowcount
            if not changed:
                continue
            try:
                code, delay = sender(endpoint, pem, contact, now, ttl)
            except (OSError, HTTPException) as exc:
                logging.warning("Push network failure (%s); delivery unconfirmed", type(exc).__name__)
                continue
            with db:
                if code in (404, 410):
                    db.execute("DELETE FROM subscriptions WHERE endpoint=? AND attempted=?",
                               (endpoint, latest["id"]))
                elif code == 429 or 500 <= code < 600:
                    logging.warning("Push provider returned HTTP %d; scheduling retry", code)
                    db.execute("UPDATE subscriptions SET retry_at=? WHERE endpoint=? AND attempted=?",
                               (now + delay * 1000, endpoint, latest["id"]))
                elif not 200 <= code < 300:
                    logging.error("Push provider rejected reminder with HTTP %d", code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--contact", default=os.environ.get("WEATHER_PUSH_CONTACT"))
    args = parser.parse_args()
    if not args.contact or not args.contact.startswith(("https://", "mailto:")):
        parser.error("Supply an HTTPS or mailto contact for Web Push.")
    while True:
        run_once(args.db, args.observations, contact=args.contact)
        time.sleep(5)


if __name__ == "__main__":
    main()
