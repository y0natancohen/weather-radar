import unittest
from datetime import UTC, datetime, timedelta

import numpy as np
import weather_gps as weather

ISSUE = datetime(2026, 12, 1, 12, 50, tzinfo=UTC)
PIXELS = np.array([weather.radar_cell(*coords) for coords in weather.SITES.values()])
MOTION = np.zeros((len(PIXELS), 4, 2))


def snapshot():
    records = []
    for sid, site in weather.IDS.items():
        step = 5 if site == "kfar" else 10
        for age in range(30, 100, step):
            stamp = (ISSUE - timedelta(minutes=age)).astimezone(weather.WINTER)
            row = {
                "sid": sid,
                "date_for_sort": stamp.strftime("%Y%m%d%H%M"),
                "Rain": 0.5 if site == "kfar" and age == 30 else 0,
                "RH": 90 - (age - 30),
            }
            if site != "kfar":
                row.update(WS=4.5, WD=270)
            records.append(row)
    return {
        "issue_utc": ISSUE.isoformat(),
        "station_records": records,
        "coast_mm": [0.0] * 59 + [0.1],
        "airport": [82, 6, 10, 1],
        "airport_observed_utc": "2026-12-01T14:30:00+02:00",
        "gfs": {str(h): [2, 50, 4, 0, 50, 0, 30, 1, 0, 10] for h in (15, 30, 60)},
    }


def column(x, name):
    return x[..., weather.NAMES.index(name)]


class WeatherGPSTest(unittest.TestCase):
    def test_native_intervals_wind_and_timezones(self):
        x = weather.extract(snapshot(), PIXELS, MOTION)
        self.assertEqual(x.shape, (5, 4, len(set(weather.NAMES))))
        np.testing.assert_allclose(
            column(x, "gauge_nearest")[:, 0], np.log1p([1.2, 6, 0, 0, 0])
        )
        np.testing.assert_allclose(column(x, "gauge_age")[:, 0], [20, 30, 30, 30, 30])
        np.testing.assert_allclose(column(x, "gauge_upwind"), column(x, "gauge_local"))
        np.testing.assert_allclose(column(x, "gauge_humidity_trend"), 30)
        np.testing.assert_allclose(column(x, "gauge_wind_east"), 4.5)
        np.testing.assert_allclose(column(x, "gauge_wind_south"), 0, atol=1e-14)
        np.testing.assert_allclose(column(x, "metar_age"), 20)

    def test_motion_tracks_upwind_gauge_at_observation_time(self):
        motion = MOTION.copy()
        # +15 at Coast is nine five-minute steps from Kfar's latest report.
        motion[0, 1] = (PIXELS[0] - PIXELS[1]) / 9
        x = weather.extract(snapshot(), PIXELS, motion)
        self.assertGreater(
            column(x, "gauge_upwind")[0, 1], column(x, "gauge_local")[0, 1]
        )
        np.testing.assert_array_equal(
            x[1:], weather.extract(snapshot(), PIXELS[1:], motion[1:])
        )

    def test_excluded_station_cannot_change_any_derived_feature(self):
        for sid, site in weather.IDS.items():
            with self.subTest(site=site):
                packet = snapshot()
                before = weather.extract(packet, PIXELS, MOTION, exclude=site)
                packet["network_gauge_rates"] = packet["coast_network_minutes"] = None
                packet["sounding"] = [9999]
                if site == "coast":
                    del packet["coast_mm"]
                for row in packet["station_records"]:
                    if row["sid"] == sid:
                        row.update(Rain=42, WS=50, WD=100, RH=0)
                np.testing.assert_array_equal(
                    before, weather.extract(packet, PIXELS, MOTION, exclude=site)
                )

    def test_delay_recomputes_histories_without_recent_observations(self):
        packet = snapshot()
        delayed = weather.extract(packet, PIXELS, MOTION, delay=25)
        np.testing.assert_allclose(
            column(delayed, "gauge_age")[:, 0], [45, 55, 60, 60, 60]
        )
        np.testing.assert_array_equal(column(delayed, "gauge_nearest"), 0)
        packet["coast_mm"][-25:] = [3.0] * 25
        for row in packet["station_records"]:
            if row["date_for_sort"] > "202612011355":
                row.update(Rain=20, RH=10, WS=1)
        np.testing.assert_array_equal(
            delayed, weather.extract(packet, PIXELS, MOTION, delay=25)
        )
        packet["coast_mm"][-26] = 0.2
        self.assertGreater(
            column(weather.extract(packet, PIXELS, MOTION, delay=25), "gauge_nearest")[
                0, 0
            ],
            0,
        )

    def test_forecast_location_and_hour(self):
        points = np.array([[400, 459], [460, 459], [480, 459]])
        x = weather.extract(snapshot(), points, MOTION[:3])
        rain = column(x, "gfs_rain")[:, 0]
        self.assertEqual(rain[0], 0)
        self.assertTrue(0 < rain[1] < 2)
        self.assertEqual(rain[2], 2)
        np.testing.assert_array_equal(
            column(x, "gfs_hour_offset")[0], [10, -5, -20, -50]
        )

    def test_explicit_outages_and_absent_measurements(self):
        packet = snapshot()
        packet.update(gfs=None, airport=None, airport_observed_utc=None)
        np.testing.assert_array_equal(
            weather.extract(packet, PIXELS, MOTION, exclude="all"), 0
        )
        for row in packet["station_records"]:
            row.update(RH="-", WS="-")
            if row["sid"] == "275":
                row["Rain"] = "-"
        x = weather.extract(packet, PIXELS, MOTION)
        np.testing.assert_array_equal(column(x, "gauge_coverage"), 0.8)
        np.testing.assert_array_equal(column(x, "gauge_humidity_available"), 0)
        np.testing.assert_array_equal(column(x, "gauge_wind_available"), 0)
        self.assertGreater(column(x, "gauge_distance")[1, 0], 0)

    def test_reject_invalid_snapshots(self):
        for invalidate in (
            lambda s: s.update(issue_utc="2026-12-01T12:50:00"),
            lambda s: s.update(airport_observed_utc="2026-12-01T12:31Z"),
            lambda s: s.update(airport_observed_utc="2026-12-01T10:49Z"),
            lambda s: s.update(airport=[23, 34, 0, 0.5]),
            lambda s: s.update(airport=[23, True, 0, 1]),
            lambda s: s["station_records"][0].update(date_for_sort="202612011425"),
            lambda s: s["station_records"].append(s["station_records"][0]),
            lambda s: s["station_records"][0].update(WD=380),
            lambda s: s.update(coast_mm=[0] * 59),
            lambda s: s.update(coast_mm=[np.nan] * 60),
            lambda s: s["gfs"]["60"].__setitem__(0, 100),
        ):
            packet = snapshot()
            invalidate(packet)
            with self.subTest(invalidate=invalidate), self.assertRaises(ValueError):
                weather.extract(packet, PIXELS, MOTION)

    def test_reject_bad_options_or_coordinates(self):
        for options in [{"delay": 31}, {"exclude": "foo"}, {"delay": -1}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                weather.extract(snapshot(), PIXELS, MOTION, **options)
        for coords, vectors in [
            (PIXELS + 0.5, MOTION),
            (PIXELS, MOTION * np.nan),
            (PIXELS, MOTION[:1]),
        ]:
            with self.assertRaises(ValueError):
                weather.extract(snapshot(), coords, vectors)


class PacketFeaturesTest(unittest.TestCase):
    def test_verify_radar_schema_and_velocity(self):
        import packet_features as packets

        radar = packets.radar
        shape = (2, len(radar.PIXELS), 4)
        issues = [100, 400]
        cache = {
            "issue": issues,
            "pixels": radar.PIXELS,
            "benchmark": radar.CONTENT_SHA256,
            "names": radar.NAMES,
            "motion": np.zeros((*shape, 2)),
            "X": np.zeros((*shape, len(radar.NAMES))),
        }
        np.testing.assert_array_equal(packets.verified_motion(cache, issues), 0)
        for key, value in [
            ("issue", issues[::-1]),
            ("pixels", radar.PIXELS[::-1]),
            ("benchmark", ""),
            ("names", radar.NAMES[::-1]),
            ("motion", np.ones_like(cache["motion"])),
            ("motion", np.full_like(cache["motion"], np.nan)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                packets.verified_motion(cache | {key: value}, issues)

    def test_require_unique_complete_pairs(self):
        import gzip
        from io import BytesIO
        from unittest.mock import Mock

        import packet_features as packets

        bench = Mock()
        for leads in [(15, 30), (15, 30, 60, 15), (15, 30, 90)]:
            csv = "issue_utc,lead_min,snapshot\n" + "".join(
                f"{ISSUE.isoformat()},{lead},packet\n" for lead in leads
            )
            bench.verified.side_effect = [
                BytesIO(gzip.compress(csv.encode())),
                BytesIO(gzip.compress(b"issue_utc,lead_min,snapshot\n")),
            ]
            with self.subTest(leads=leads), self.assertRaises(ValueError):
                packets.snapshot_index(bench)
