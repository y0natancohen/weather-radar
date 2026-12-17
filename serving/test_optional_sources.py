from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from datetime import UTC, datetime
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from optional_sources import (
    GFS_UNITS,
    LOCAL,
    VARIABLES,
    PartialCoverage,
    airport,
    gfs,
    infrared,
    personal_station,
    pws_records,
    pws_samples,
    pws_transport,
    sounding,
)
from PIL import Image
from source_store import SourceStore


class SourcesTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.store=SourceStore(t.name)

    def test_metar_correction_keeps_latest(self):
        r=dict(icaoId="LLBG",obsTime=60,rawOb="initial",receiptTime="2026-01-01T00:01:00Z",
               temp=10,dewp=10,visib="6+",wspd=5)
        corr=dict(r,wxString="RA",rawOb="corrected",receiptTime="2026-01-01T00:02:00Z")
        airport(self.store,100,lambda u:(json.dumps([corr,r]),{}))
        value=self.store.rows("metar",0,200,2**40)[0].value
        self.assertEqual((value["rain"],value["raw"],value["relh"]),(1,"corrected",100))

    def test_metar_revision_order_uses_utc_instants(self):
        first = dict(icaoId="LLBG", obsTime=600, receiptTime="1970-01-01T02:12:00+02:00",
                     rawOb="LLBG 010010Z CAVOK")
        corrected = dict(first, receiptTime="1970-01-01T00:14:00Z", rawOb="LLBG 010010Z RA", wxString="RA")
        for rows, changed in [([corrected, first], 1), ([first, corrected], 0)]:
            self.assertEqual(airport(self.store, 900, lambda url: (json.dumps(rows), {})), changed)
            value = self.store.rows("metar", 0, 900, 2**40)[0].value
            self.assertEqual(value["rain"], 1)
            self.assertEqual(value["provider_receipt"], corrected["receiptTime"])

    def test_metar_distinguishes_observation_from_trend_and_missing_code(self):
        cases = [
            ("CAVOK NOSIG", None, None),
            ("CAVOK TEMPO 4000 RA", "M", 0),
            ("9999 BKN030", None, None),
            ("9999 BKN030 TEMPO CAVOK", None, None),
            ("9999 BKN030 BECMG CAVOK", None, None),
            ("9999 BKN030 RMK CAVOK", None, None),
            ("9999 BKN030 PROB30 CAVOK", None, None),
            ("9999 BKN030 FM010600 CAVOK", None, None),
            ("5000 -RA TEMPO CAVOK", "-RA", 1),
            ("7000 DZ", "DZ", 1),
            ("5000 BR", "BR", 0),
        ]
        reports = []
        for i, (tokens, code, _) in enumerate(cases):
            moment = datetime.fromtimestamp(i * 60, UTC)
            report = {
                "icaoId": "LLBG",
                "obsTime": i * 60,
                "receiptTime": moment.isoformat(),
                "rawOb": f"METAR LLBG {moment:%d%H%M}Z 24004KT {tokens}",
            }
            if code is not None:
                report["wxString"] = code
            reports.append(report)
        airport(self.store, 3600, lambda url: (json.dumps(reports).encode(), {}))
        saved = self.store.rows("metar", 0, 3600, 2**40)
        self.assertEqual([r.value["rain"] for r in saved], [v for _, _, v in cases])
        self.assertEqual([r.value["observed_cavok"] for r in saved],
                         [tokens.startswith("CAVOK") for tokens, _, _ in cases])

    def test_metar_rejects_invalid_records_before_sorting_or_writing(self):
        valid = {
            "icaoId": "LLBG",
            "obsTime": 600,
            "rawOb": "LLBG 010010Z CAVOK",
            "receiptTime": "1970-01-01T00:12:00Z",
        }
        for row in [
            None,
            {},
            {**valid, "receiptTime": None},
            {**valid, "receiptTime": "1970-01-01T00:14:00"},
            {**valid, "receiptTime": "1970-01-01T02:12:00+02:00", "rawOb": "LLBG 010010Z RA"},
            {**valid, "obsTime": True},
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                airport(
                    self.store,
                    900,
                    Mock(return_value=(json.dumps([valid, row]).encode(), {})),
                )
        self.assertEqual(self.store.rows("metar", 0, 900, 2**40), [])

    def test_partial_gfs_exposes_missing_count_and_idempotent_writes(self):
        point = {
            "latitude": 32.08,
            "longitude": 34.78,
            "utc_offset_seconds": 0,
            "hourly_units": {
                "time": "iso8601",
                **{k + "_previous_day1": v for k, v in GFS_UNITS.items()},
            },
            "hourly": {
                "time": ["1970-01-01T09:00", "1970-01-01T10:00"],
                **{k + "_previous_day1": [0, None] for k in VARIABLES},
            },
        }
        body = json.dumps([point, {**point, "longitude": 34.4}]).encode()
        for changed in (2, 0):
            with self.assertRaises(PartialCoverage) as failure:
                gfs(self.store, 0, Mock(return_value=(body, {})))
            self.assertEqual(failure.exception.missing_hours, 2)
            self.assertEqual(failure.exception.saved, changed)
        self.assertEqual(self.store.rows("gfs", 36000, 36000, 2**40), [])

    def test_unavailable_gfs_location_rejects_whole_batch(self):
        units = {
            "time": "iso8601",
            **{k + "_previous_day1": v for k, v in GFS_UNITS.items()},
        }
        times = ["1970-01-01T09:00"]
        onshore = {
            "latitude": 32.08,
            "longitude": 34.78,
            "utc_offset_seconds": 0,
            "hourly": {"time": times, **{k + "_previous_day1": [0] for k in VARIABLES}},
            "hourly_units": units,
        }
        for stamps, fields in [([], []), (times, [None])]:
            with self.subTest(stamps=stamps):
                hourly = {
                    "time": stamps,
                    **{k + "_previous_day1": fields for k in VARIABLES},
                }
                offshore = {**onshore, "longitude": 34.40, "hourly": hourly}
                with self.assertRaisesRegex(ValueError, "GFS"):
                    response = json.dumps([onshore, offshore]).encode()
                    gfs(self.store, 0, Mock(return_value=(response, {})))
                self.assertEqual(self.store.rows("gfs", 0, 86400, 2**40), [])

    def test_infrared_rejects_substitution(self):
        with self.assertRaisesRegex(ValueError,"time"):
            infrared(self.store,18000,lambda url:(b"",{"warning":"nearest value used: time=1970-01-01T00:00:00Z ISO8601"}))
        tile=io.BytesIO()
        Image.new("L",(160,112),2).save(tile,format="PNG")
        def get(url):
            from urllib.parse import parse_qs, urlparse
            stamp=parse_qs(urlparse(url).query)["TIME"][0]
            return tile.getvalue(),{"warning":f"Nearest value used: time={stamp} ISO8601 (mtg_fd:ir105_hrfi)"}
        infrared(self.store,18000,get)
        self.assertEqual(len(self.store.rows("infrared",0,18000,2**40)),2)

    def test_partial_gfs(self):
        fields={k+"_previous_day1":[None if k=="cloud_cover_low" else 0] for k in VARIABLES}
        point=dict(latitude=32.08,longitude=34.8,utc_offset_seconds=0,
                   hourly=dict(time=["1970-01-01T09:00"],**fields),
                   hourly_units={"time":"iso8601", **{k+"_previous_day1":v for k,v in GFS_UNITS.items()}})
        gfs(self.store,0,lambda u:(json.dumps([point,dict(point,longitude=34.4)]),{}))
        result=self.store.rows("gfs",0,2**38,2**40)
        self.assertEqual(len(result),2)
        self.assertIsNone(result[0].value["fields"]["cloud_cover_low"])

    def test_sounding_unavailable(self):
        with self.assertRaisesRegex(ValueError,"unavailable"):
            sounding(self.store,18000,lambda u:(b"busy",{}))

    def test_stale_or_distant_sounding(self):
        label = "1970-01-01 00:00:00"
        def payload(stamp, lon):
            return f"time,longitude,latitude,pressure_hPa\n{stamp},{lon},32.0,850\n".encode()
        for stamp, lon, message in [("1969-12-31 11:55:00", 34.81, "time"),
                                    (label, 34.50, "location")]:
            with self.assertRaisesRegex(ValueError, message):
                sounding(self.store, 18000, lambda url: (payload(stamp, lon), {}))
        sounding(self.store, 18000, lambda url: (payload("1969-12-31 23:22:00", 34.81), {}))
        self.assertEqual(self.store.rows("sounding", 0, 0, 2**40)[0].observed, 0)

    def test_infrared_rejects_transparent_or_colorized_image(self):
        for color in [(2, 2, 2, 0), (255, 0, 0, 255)]:
            tile = io.BytesIO()
            Image.new("RGBA", (160,112), color).save(tile,format="PNG")
            with self.assertRaisesRegex(ValueError, "brightness"):
                infrared(self.store, 1800, lambda url: (tile.getvalue(), {
                    "warning": "Nearest value used: time=1970-01-01T00:00:00Z ISO8601 (mtg_fd:ir105_hrfi)"}))

    def test_gfs_rejects_wrong_clock_and_units(self):
        fields = {k+"_previous_day1": [0] for k in VARIABLES}
        units = {"time": "iso8601", **{k+"_previous_day1":v for k,v in GFS_UNITS.items()}}
        for stamp, chosen, message in [("1970-01-01T00:30", units, "time"),
                                       ("1970-01-01T00:00", dict(units, precipitation_previous_day1="inch"), "units")]:
            point = dict(latitude=32.08, longitude=34.78, utc_offset_seconds=0,
                         hourly=dict(time=[stamp], **fields), hourly_units=chosen)
            with self.assertRaisesRegex(ValueError, message):
                gfs(self.store, 0, lambda url: (json.dumps([point,dict(point,longitude=34.4)]), {}))

    @staticmethod
    def obs(stamp, amount, station="IGIVAT1", qc=1, freq=5):
        time = datetime.fromtimestamp(stamp, UTC)
        return dict(stationID=station, epoch=stamp, obsTimeUtc=time.isoformat(),
                    obsTimeLocal=time.astimezone(LOCAL).isoformat(), qcStatus=qc,
                    realtimeFrequency=freq, metric={"precipTotal": amount})

    def test_pws_intervals(self):
        start = int(datetime(2026, 12, 10, 13, tzinfo=UTC).timestamp())
        values = [self.obs(start+i*300, amt) for i, amt in enumerate([1, 1, 1.1, 1.3])]
        def outcome(rows):
            points = pws_samples(json.dumps({"observations": rows}), "IGIVAT1", start+86400)
            r = pws_records(points, "IGIVAT1", min(points))[-1]
            return r.value["rain_mm_15min"], r.value["interval_quality"]
        self.assertEqual(outcome(values), (.3, "measured"))
        self.assertEqual(outcome(values[:1] + values[2:]), (None, "missing_interval"))
        self.assertEqual(outcome([values[0], dict(values[1],metric={"precipTotal":.1}), *values[2:]]),
                         (None, "counter_reset"))
        for qc in (-1, 0):
            self.assertEqual(outcome([values[0],dict(values[1],qcStatus=qc),*values[2:]]),
                             (None, "invalid_observation"))
        self.assertEqual(outcome([dict(v,metric={"precipTotal":0}) for v in values]), (0, "zero_counter_unconfirmed"))
        self.assertEqual(outcome([dict(values[i],realtimeFrequency=15) for i in (0,3)]), (.3,"measured"))
        midnight = int(datetime(2026, 12, 11, tzinfo=LOCAL).timestamp())
        self.assertEqual(outcome([self.obs(midnight-900+i*300, 1) for i in range(4)]), (None, "day_boundary"))

    def test_pws_consent_transport_and_identity(self):
        key_path = self.store.root / "test-api-key"
        key_path.write_text("fixture-private-key")
        calls = []
        def get(url, *, transport):
            calls.append(url)
            self.assertNotIn("apiKey", url)
            self.assertNotIn("fixture-private-key", url)
            station = url.split("stationId=")[1].split("&")[0]
            return json.dumps({"observations":[self.obs(60000, 1, station)]}).encode(), {}
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(PermissionError):
                personal_station(self.store, 60000, get, "IGIVAT1")
            self.assertEqual(calls, [])
            with patch.dict(os.environ, WEATHER_PWS_USE_ALLOWED="1", WEATHER_PWS_KEY_FILE=str(key_path)):
                for site in ("IGIVAT1","IHERZL11","ITELAV7"):
                    personal_station(self.store, 60000, get, site)
                with self.assertRaisesRegex(ValueError,"Unsupported"):
                    personal_station(self.store, 60000, get, "IRAMAT39")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(self.store.rows("pws",60000,60000,2**40)),3)
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            pws_transport("fixture-private-key")("https://untrusted.invalid")

    def test_pws_previous_rain_qualifies_later_dry_morning_without_future_leakage(self):
        first = int(datetime(2026,12,9,12,tzinfo=UTC).timestamp())
        prior = [self.obs(first + i*300,a) for i, a in enumerate([0,0,.2,.2])]
        points = pws_samples(json.dumps({"observations": prior}), "IGIVAT1", first+900)
        prior_records = pws_records(points,"IGIVAT1",first)
        self.store.put("pws", prior_records, received=first+1000)
        start = first+86400
        def get(url, *, transport):
            observations = [self.obs(start+i*300,0) for i in range(4)]
            return json.dumps({"observations":observations}), {}
        key_path = self.store.root / "mock-key"
        key_path.write_text("test-only")
        with patch.dict(os.environ, WEATHER_PWS_USE_ALLOWED="1", WEATHER_PWS_KEY_FILE=str(key_path)):
            personal_station(self.store,start+900,get,"IGIVAT1")
        dry = self.store.rows("pws",start+900,start+900,2**40)[0].value
        self.assertEqual((dry["rain_mm_15min"],dry["interval_quality"],dry["last_counter_increase"]),
                         (0,"measured",first+900))
        dry_points = pws_samples(json.dumps({"observations":[self.obs(start+i*300,0) for i in range(4)]}),
                                 "IGIVAT1",start+900)
        stale = pws_records(dry_points,"IGIVAT1",start,start-8*86400)[-1].value
        self.assertEqual((stale["rain_mm_15min"],stale["interval_quality"]), (0,"zero_counter_unconfirmed"))

    def test_pws_transport_keeps_key_out_of_errors_and_rejects_redirect(self):
        safe_url = "https://api.weather.com/v2/pws/observations/all/1day?stationId=IGIVAT1"
        with patch("optional_sources.http.client.HTTPSConnection") as connect:
            client = connect.return_value
            result = client.getresponse.return_value
            result.status = 302
            result.headers = {"Location":"https://untrusted.invalid"}
            with self.assertRaises(HTTPError) as failure:
                pws_transport("not-a-real-key")(safe_url)
            self.assertNotIn("not-a-real-key", str(failure.exception))
            self.assertEqual(failure.exception.url, safe_url)
            self.assertEqual(connect.call_count, 1)
            self.assertIn("apiKey=not-a-real-key", client.request.call_args.args[1])
            client.close.assert_called_once()
