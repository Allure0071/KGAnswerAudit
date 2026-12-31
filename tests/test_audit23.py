"""Check the published paired comparisons without loading study libraries."""

import unittest

from v2.audit_release import read


class AuditTests(unittest.TestCase):
    def test_effects(self):
        for name, counts, net in [
            ("audit_final22", [23, 942, 35], 28),
            ("audit_replication", [7, 479, 14], 9),
        ]:
            panel = read(name)
            self.assertEqual([v["n"] for v in panel["shifts"]], counts)
            self.assertEqual(sum(v["wins"] - v["losses"] for v in panel["shifts"]), net)
            for key in ("clean", "drop"):
                a, b = panel[key]["means"]
                for x, y, delta in zip(a, b, panel[key]["delta"]):
                    self.assertAlmostEqual(x - y, delta)
            self.assertAlmostEqual(panel["clean"]["delta"][0], net / panel["n"])

    def test_calibration(self):
        for row in read("audit_final22")["risk"].values():
            a = row["all"]
            gap = sum(n * abs(p - y) for n, p, y in a["curve"])
            self.assertAlmostEqual(gap / a["n"], a["ece"])
            misses = sum(s["n"] * s["rate"] for s in row["stages"].values())
            self.assertAlmostEqual(misses / a["n"], a["rate"])
