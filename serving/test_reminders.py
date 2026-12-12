import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

import eyewitness
import reminders


def decoded(value):
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class RemindersTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "reminders.sqlite3"
        self.obs = Path(folder.name) / "observations.sqlite3"
        self.start = 1800000000000
        eyewitness.initialize(self.obs)
        self.device = {"endpoint": "https://web.push.apple.com/synthetic-device"}
        self.contact = "https://example.org/weather"
        self.calls = []
        self.codes = [201]

    def record(self, condition, at):
        loc = None if condition == "no data" else {"place": "home"}
        eyewitness.save(self.obs, {"id": str(uuid4()), "condition": condition,
                                      "observed_at": at, "location": loc}, (1, 1), at)

    def tick(self, offset):
        # MOCK: Web Push services require a real, permissioned device registration.
        def push(endpoint, pem, contact, now, ttl):
            self.calls.append((endpoint, now, ttl))
            return self.codes.pop(0), 30
        reminders.run_once(self.db, self.obs, self.start + offset, self.contact, push)

    def test_key_is_private_durable_and_signature_verifies(self):
        pub = reminders.public_key(self.db)
        self.assertEqual(reminders.public_key(self.db), pub)
        self.assertEqual(self.db.stat().st_mode & 0o777, 0o600)
        with reminders.database(self.db) as db:
            pem = reminders.identity(db)
        hour = self.start // 3600000
        auth = reminders.authorization(pem, "https://web.push.apple.com", self.contact, hour)
        jwt, token_pub = auth[len("vapid t="):].split(", k=")
        self.assertEqual(token_pub, pub)
        header, content, signature = jwt.split(".")
        self.assertEqual(json.loads(decoded(header)), {"typ": "JWT", "alg": "ES256"})
        self.assertEqual(json.loads(decoded(content)), {"aud": "https://web.push.apple.com",
                         "sub": self.contact, "exp": (hour + 12) * 3600})
        rawkey = decoded(pub)
        self.assertEqual((len(rawkey), rawkey[0]), (65, 4))
        public = ec.EllipticCurvePublicNumbers(int.from_bytes(rawkey[1:33], "big"),
                                               int.from_bytes(rawkey[33:], "big"),
                                               ec.SECP256R1()).public_key(default_backend())
        raw = decoded(signature)
        sig = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
        public.verify(sig, (header + "." + content).encode("ascii"), ec.ECDSA(hashes.SHA256()))

    def test_endpoints_accept_only_supported_https_providers(self):
        for url in ("http://web.push.apple.com/device", "https://localhost/test",
                    "https://fcm.googleapis.com.evil.invalid/a", "https://evil@fcm.googleapis.com/path",
                    "https://web.push.apple.com:123/a", "https://web.push.apple.com/token#fragment",
                    "https://web.push.apple.com/\r\nx", "https://web.push.apple.com/\\other"):
            with self.subTest(url=url), self.assertRaises(reminders.InvalidSubscription):
                reminders.subscribe(self.db, {"endpoint": url})
        for url in ("https://fcm.googleapis.com/fcm/send/device",
                    "https://updates.push.services.mozilla.com/wpush/v2/device"):
            reminders.subscribe(self.db, {"endpoint": url}, self.start)

    def test_renew_exact_deadline_optout_and_no_data(self):
        reminders.subscribe(self.db, self.device, self.start)
        self.record("light", self.start)
        self.record("light", self.start + 15 * 60000)
        self.tick(20 * 60000)
        self.assertEqual(len(self.calls), 0)
        self.tick(35 * 60000)
        self.tick(35 * 60000 + 1000)
        self.assertEqual(self.calls, [(self.device["endpoint"], self.start + 35 * 60000, 300)])
        self.record("dry", self.start + 40 * 60000)
        self.record("no data", self.start + 41 * 60000)
        self.tick(60 * 60000)
        self.record("heavy", self.start + 64 * 60000)
        reminders.unsubscribe(self.db, self.device)
        self.tick(84 * 60000)
        self.assertEqual(len(self.calls), 1)

    def test_retries_explicit_temporary_failure_and_prunes_dead_devices(self):
        reminders.subscribe(self.db, self.device, self.start)
        self.record("dry", self.start)
        self.codes = [503, 410]
        self.tick(eyewitness.WINDOW)
        self.tick(eyewitness.WINDOW + 29000)
        self.assertEqual(len(self.calls), 1)
        self.tick(eyewitness.WINDOW + 30000)
        self.record("light", self.start + 60 * 60000)
        self.tick(80 * 60000)
        self.assertEqual(len(self.calls), 2)

    def test_discard_expired_work_and_do_not_notify_new_subscriber_retroactively(self):
        self.record("heavy", self.start)
        reminders.subscribe(self.db, self.device, self.start + eyewitness.WINDOW + 1)
        self.tick(eyewitness.WINDOW + 1000)
        self.record("dry", self.start + 40 * 60000)
        self.tick(60 * 60000 + reminders.GRACE_MS)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
