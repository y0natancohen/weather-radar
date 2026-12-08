import json
from pathlib import Path
import unittest

import numpy as np
from predictors import COLUMNS, FROZEN, FUSION, RESEARCH, SEQUENCE, X, Y, fusion_fields, input_stamps, one


class InputTests(unittest.TestCase):
    def test_clock_transition(self):
        self.assertEqual(input_stamps("202610250130"), ())
        self.assertEqual(input_stamps("202603270300"), ())
        self.assertEqual(input_stamps("202510270000"),
                         ("202510262345", "202510262350", "202510262355", "202510270000"))

    def test_at_coastal_gauge_against_frozen_forecast(self):
        stamp = "202512231400"
        paths = [RESEARCH/"data"/(t+".png") for t in input_stamps(stamp)]
        reference = SEQUENCE/"cache/selection"/(stamp+".npz")
        if not reference.exists() or not all(p.exists() for p in paths):
            self.skipTest("Archived reference not installed")
        status, rows = one((stamp,paths,"manifest"))
        self.assertEqual(status, "ok")
        result = {r[1]:dict(zip(COLUMNS,r)) for r in rows}
        with np.load(reference) as cache:
            i = list(cache["minutes"]).index(15)
            for name, key in (("live","live"),("combined","growth")):
                self.assertAlmostEqual(result[15][key], cache[name][i,Y,X], places=6)
            self.assertAlmostEqual(result[15]["lag5"], cache["combined"][i-1,Y,X], places=6)
            cases = json.loads((FUSION/"joined/selection-cases.json").read_text())
            env = next(r["features"] for r in cases if r["origin"]==stamp)
            total = sum(k * (env[key] or 0) for key, k in FROZEN["rules"])
            field = fusion_fields(cache,i,stamp)[FROZEN["arch"]]
            expected = np.clip(field[Y,X]-.005*np.clip(np.rint(total),-24,24),0,1)
            self.assertAlmostEqual(result[15]["fusion"], expected, places=6)
        self.assertEqual(sorted(result), [10,15,20,25,35,40,65,70])
        self.assertTrue(all(0<=v<=1 for row in result.values() for k,v in row.items() if k in COLUMNS[3:]))


if __name__ == "__main__":
    unittest.main()
