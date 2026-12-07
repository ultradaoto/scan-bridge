import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from helpers import CASE_BACK, CASE_BACK_MIRRORED, LID_WHITE, MIRRORED_POSE

from scan_bridge.gate import evaluate, parse_report, pose_problems

REPORT = """== Loading scans
  reference scans\\x\\scan1.ply
    mesh, 673,481 points, size 203.4 x 47.4 x 31.3 mm, spacing 0.066 mm, roughness 0.003 mm
  detail    scans\\x\\scan2.ply
    mesh, 585,715 points, size 203.0 x 49.2 x 28.6 mm, spacing 0.067 mm, roughness 0.0025 mm

== Aligning to 'scan1' (registration voxel 0.73 mm)
  scan2                overlap  54.7%   rmse 0.134 mm   (best pose cost 0.416, next-best different pose 0.794)
    ! another pose 180 deg away fits almost as well (cost 0.420 vs 0.416) - check report.png, or use --manual

== Agreement with the reference after alignment
  scan2                median {median} mm   95% within 0.880 mm   (69% of points near the reference)

== Fusing points
  scan2                  269,136 points used
  scan1                   25,407 points used

== Poisson surface reconstruction
  depth 10 (cell 0.17 mm), 2,350,998 triangles, {closed}
  {filled}% of the surface is more than 1 mm from any scanned point (bridged gaps)
  size 204.76 x 49.20 x 30.94 mm  (8.061 x 1.937 x 1.218 in)
  volume 22.69 cm^3
{balloon}
== Writing results
  out\\merged_mesh.stl  (also .ply), fused_points.ply, aligned_*.ply, transforms.json, report.png

Done in 127 s
"""
BALLOON = """  ! the surface ballooned past the scanned points: the scans disagree about which side is
    inside, which almost always means one scan is misaligned. Check report.png and the
    agreement numbers above; try --manual for the scan that looks off."""


def report(median="0.085", closed="closed (no holes)", filled="1.6", balloon=""):
    return REPORT.format(median=median, closed=closed, filled=filled, balloon=balloon)


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [146.2, 29.4, 345.7]
    return T


def write_result(folder, text, detail_T, median=0.085):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.txt").write_text(text)
    (folder / "transforms.json").write_text(json.dumps({
        "scan1": {"file": "scan1.ply", "role": "reference", "matrix_to_reference": np.eye(4).tolist()},
        "scan2": {"file": "scan2.ply", "role": "detail", "matrix_to_reference": np.asarray(detail_T).tolist(),
                  "dev_median_mm": median, "dev_p95_mm": 0.88},
    }))


class ParseReportTest(unittest.TestCase):
    def test_numbers(self):
        r = parse_report(report())
        self.assertEqual(r["agreement"]["scan2"]["median_mm"], 0.085)
        self.assertEqual(r["alignment"]["scan2"], {"overlap_pct": 54.7, "rmse_mm": 0.134})
        self.assertEqual(r["fused_points"]["scan2"], 269136)
        self.assertEqual(r["triangles"], 2350998)
        self.assertTrue(r["closed"])
        self.assertEqual(r["filled_pct"], 1.6)
        self.assertEqual(r["size_mm"], [204.76, 49.2, 30.94])
        self.assertEqual(r["volume_cm3"], 22.69)
        self.assertEqual(r["seconds"], 127)
        self.assertFalse(r["ballooned"])
        self.assertEqual(len(r["warnings"]), 1)        # the ambiguity note is kept, not gated

    def test_open_and_ballooned(self):
        r = parse_report(report(closed="1,204 open edges", balloon=BALLOON))
        self.assertFalse(r["closed"])
        self.assertEqual(r["open_edges"], 1204)
        self.assertTrue(r["ballooned"])


class PoseTest(unittest.TestCase):
    def test_rotation_ok(self):
        self.assertEqual(pose_problems(rot_z(30)), [])

    def test_mirror_refused(self):
        M = rot_z(30) @ np.diag([1, -1, 1, 1])
        self.assertTrue(any("mirror" in p for p in pose_problems(M)))

    def test_scale_refused(self):
        S = rot_z(10) @ np.diag([1.01, 1.01, 1.01, 1])
        self.assertTrue(any("not rigid" in p for p in pose_problems(S)))

    def test_bad_shape(self):
        self.assertTrue(pose_problems(np.eye(3)))


class GateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "result"

    def tearDown(self):
        self.tmp.cleanup()

    def gate(self, **kw):
        T = kw.pop("T", rot_z(30))
        median = kw.pop("median", 0.085)
        write_result(self.dir, report(median=f"{median:.3f}", **kw), T, median=median)
        return evaluate(self.dir, expected_scans=["scan1", "scan2"])

    def test_pass(self):
        g = self.gate()
        self.assertTrue(g["pass"], g["reasons"])
        self.assertEqual(g["verdict"], "pass")
        self.assertEqual(g["reasons"], [])

    def test_median_over_limit(self):
        g = self.gate(median=0.16)
        self.assertFalse(g["pass"])
        self.assertIn("median:scan2", [c["check"] for c in g["checks"] if not c["pass"]])

    def test_filled_at_limit_fails(self):
        g = self.gate(filled="3.0")
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["filled"])

    def test_open_fails(self):
        g = self.gate(closed="12 open edges")
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["closed"])

    def test_ballooned_fails(self):
        g = self.gate(balloon=BALLOON)
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["not_ballooned"])

    def test_mirrored_transform_fails(self):
        g = self.gate(T=rot_z(30) @ np.diag([-1, 1, 1, 1]))
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["right_handed:scan2"])
        self.assertIn("mirror", " ".join(g["reasons"]))

    def test_missing_files(self):
        self.dir.mkdir(parents=True)
        g = evaluate(self.dir)
        self.assertFalse(g["pass"])
        self.assertEqual({c["check"] for c in g["checks"] if not c["pass"]}, {"report_present", "transforms_present"})

    def test_previous(self):
        write_result(self.dir, report(), rot_z(30))
        prev = {"median_mm": 0.031, "other": "old"}
        g = evaluate(self.dir, previous=prev)
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["matches_previous"])
        self.assertTrue(evaluate(self.dir, previous={"median_mm": 0.012, "other": "old"})["pass"])

    @unittest.skipUnless(MIRRORED_POSE.is_file() and LID_WHITE.is_dir(), "scan data not on this machine")
    def test_real_mirrored_pose_in_a_real_report(self):
        """A merge whose detail transform is the mirrored case-back pose fails on det, whatever else it says."""
        write_result(self.dir, (LID_WHITE / "report.txt").read_text(), np.load(MIRRORED_POSE))
        g = evaluate(self.dir)
        self.assertFalse(g["pass"])
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["right_handed:scan2"])


@unittest.skipUnless(LID_WHITE.is_dir() and CASE_BACK_MIRRORED.is_dir(), "merge results not on this machine")
class RealResultsTest(unittest.TestCase):
    def test_white_lid_passes(self):
        g = evaluate(LID_WHITE)
        self.assertTrue(g["pass"], g["reasons"])

    def test_mirrored_case_back_fails_only_on_det(self):
        """The mirrored back-plate merge passed every numeric check; only det(T) catches it."""
        g = evaluate(CASE_BACK_MIRRORED)
        self.assertFalse(g["pass"])
        self.assertEqual([c["check"] for c in g["checks"] if not c["pass"]], ["right_handed:scan2"])
        det = next(s["det"] for s in g["scans"] if s["name"] == "scan2")
        self.assertAlmostEqual(det, -1.0, places=3)

    @unittest.skipUnless(CASE_BACK.is_dir(), "corrected case-back merge not on this machine")
    def test_corrected_case_back_is_right_handed(self):
        g = evaluate(CASE_BACK)
        self.assertTrue(all(c["pass"] for c in g["checks"] if c["check"].startswith("right_handed")))


if __name__ == "__main__":
    unittest.main()
