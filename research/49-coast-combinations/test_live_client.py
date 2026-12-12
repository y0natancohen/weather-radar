import unittest
from datetime import datetime

import numpy as np
from live_client import WINTER, Network, observation_panel, packets


class LiveClientTest(unittest.TestCase):
    def test_donor_visibility_and_time_cutoff(self):
        first = 29940000
        issue = first + 260

        def reading(t, station, **values):
            return dict(
                sid=station,
                date_for_sort=datetime.fromtimestamp(t * 60, WINTER).strftime(
                    "%Y%m%d%H%M"
                ),
                **values,
            )

        rows = [reading(t, "275", Rain=0.5) for t in range(first, issue - 29, 5)]
        rows.extend(
            [
                reading(issue - 30, "178", RH=90),
                reading(issue - 30, "54", RH=50),
                reading(issue - 25, "275", Rain=100),
            ]
        )
        data = observation_panel(issue, first, rows, {})
        packet = next(packets(Network(data, first), np.array([52]), 15))
        self.assertEqual(packet["features"]["surface_rh"], 70)
        self.assertEqual(packet["subsets"]["without_coast_surface"]["surface_rh"], 50)
        self.assertAlmostEqual(
            packet["subsets"]["kfar_peers"]["peer_mean30"], np.log1p(6), places=6
        )
        self.assertAlmostEqual(
            packet["subsets"]["kfar_peers"]["peer_nearestrate"], np.log1p(6), places=6
        )
        late = observation_panel(issue + 5, first, rows[:-1], {})
        packet = next(packets(Network(late, first), np.array([53]), 15))
        self.assertEqual(packet["subsets"]["kfar_peers"], {})
