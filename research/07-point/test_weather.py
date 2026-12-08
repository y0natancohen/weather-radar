import math
import unittest
from datetime import datetime, timedelta, timezone

import weather


class WeatherTiming(unittest.TestCase):
    def test_join_never_reads_future_or_expired_observations(self):
        t = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        rows = [t-timedelta(minutes=n) for n in (121, 30, 5)]
        self.assertEqual(weather.recent_time(rows,t,20,120), rows[1])
        self.assertIsNone(weather.recent_time(rows[:1],t,20,120))
        self.assertIsNone(weather.recent_time(rows[2:],t,20,120))

    def test_dst_requires_offset(self):
        with self.assertRaises(ValueError):
            weather.utc_scan("202610250130")
        t = datetime(2026,10,25,1,30,tzinfo=weather.LOCAL,fold=1)
        self.assertEqual(weather.utc_scan(t).hour, 23)

    def test_no_sources_outside_archive(self):
        row = weather.weather_features("201101011200")
        self.assertEqual(set(row), set(weather.COLUMNS))
        self.assertTrue(all(math.isnan(x) for x in row.values()))

    def test_subhourly_joins(self):
        a = weather.weather_features("202512221200")
        b = weather.weather_features("202512221205")
        self.assertEqual(a["gfs_land_rain"], b["gfs_land_rain"])
        self.assertTrue(math.isfinite(a["coast_rh"]))
        self.assertTrue(math.isfinite(a["metar_rh"]))
