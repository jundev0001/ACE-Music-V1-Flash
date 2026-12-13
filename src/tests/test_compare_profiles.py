"""Tests for src/tools/compare_profiles.py using `acemusic profile` report fixtures."""

import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import compare_profiles as cp  # noqa: E402


def sample(first, wall, audio, music_tokens, music_seconds):
    return {
        "id": "01",
        "status": "ok",
        "audio_seconds": audio,
        "generation_seconds": wall,
        "first_pcm_seconds": first,
        "stages": {"music": {"tokens": music_tokens, "seconds": music_seconds, "tok_s": music_tokens / music_seconds}},
    }


def report(first, wall, audio, tok_s, gpu="Apple M5 Max", precision="4-bit", memory=None, drafter=None):
    samples = [sample(first, wall, audio, tok_s * 10, 10.0)]
    row = {
        "index": 0,
        "backend": "MLX",
        "precision": precision,
        "mode": "stream",
        "concurrency": 1,
        "status": "ok",
        "samples": samples,
        "summary": {
            "succeeded": 1,
            "first_pcm_median": first,
            "mean_seconds": wall,
            "stages": {"music": {"tokens": tok_s * 10, "active_seconds": 10.0, "tok_s": tok_s}},
        },
        "memory": memory if memory is not None else {"process_lifetime_peak_sum_mib": 17494.0},
        "configuration": {},
    }
    if drafter is not None:
        row["drafter"] = drafter
    return {"schema": 2, "rows": [row], "device": {"gpu": {"name": gpu, "runtime": "metal"}}}


class CompareProfilesTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def write(self, name, data):
        path = self.dir / name
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return str(path)

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cp.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def fixtures(self):
        base = self.write("base.json", report(10.0, 40.0, 100.0, 100.0, memory={"peak_device_used_mib": 9000.0, "device_peak_increase_mib": 5000.0}))
        fast = self.write("fast.json", report(5.0, 20.0, 100.0, 150.0, drafter=True))
        slow = self.write("slow.json", report(12.5, 50.0, 100.0, 80.0, precision="8-bit"))
        return base, fast, slow

    def test_delta_and_speedup_math_for_two_candidates(self):
        base, fast, slow = self.fixtures()
        rows = cp.build_rows(base, [fast, slow])
        b, f, s = rows
        self.assertAlmostEqual(b["rtf"], 0.4)
        self.assertAlmostEqual(f["ttfa_delta_s"], -5.0)
        self.assertAlmostEqual(f["ttfa_delta_pct"], -50.0)
        self.assertAlmostEqual(f["wall_delta_pct"], -50.0)
        self.assertAlmostEqual(f["rtf_speedup"], 2.0)
        self.assertAlmostEqual(f["tokens_per_s_gain_pct"], 50.0)
        self.assertEqual(f["drafter"], "on")
        self.assertAlmostEqual(s["ttfa_delta_s"], 2.5)
        self.assertAlmostEqual(s["rtf_speedup"], 0.8)
        self.assertAlmostEqual(s["tokens_per_s_gain_pct"], -20.0)
        self.assertEqual(s["lm_precision"], "8-bit")
        self.assertEqual(b["hardware"], "Apple M5 Max")
        self.assertEqual(b["peak_increase_mib"], 5000.0)
        self.assertIsNone(b["ttfa_delta_s"])

    def test_markdown_stdout_and_file_outputs(self):
        base, fast, slow = self.fixtures()
        md, csv_path = self.dir / "out.md", self.dir / "out.csv"
        code, out, err = self.run_main("--baseline", base, "--candidates", fast, slow, "--out-md", str(md), "--out-csv", str(csv_path))
        self.assertEqual(code, 0, err)
        self.assertIn("| Profile |", out)
        self.assertIn("base.json (baseline)", out)
        self.assertIn("2.00x", out)
        self.assertIn("-50.0%", out)
        self.assertEqual(md.read_text(encoding="utf-8"), out)
        with open(csv_path, newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        self.assertEqual([r["label"] for r in records], ["base.json", "fast.json", "slow.json"])
        self.assertEqual(float(records[1]["rtf_speedup"]), 2.0)
        self.assertEqual(records[0]["rtf_speedup"], "N/A")

    def test_missing_optional_fields_are_na(self):
        bare = {"rows": [{"index": 0, "status": "ok", "samples": [], "summary": {}}]}
        base = self.write("bare.json", bare)
        other = self.write("other.json", report(5.0, 20.0, 100.0, 150.0))
        code, out, err = self.run_main("--baseline", base, "--candidates", other)
        self.assertEqual(code, 0, err)
        row = cp.build_rows(base, [other])[1]
        self.assertIsNone(row["ttfa_delta_s"])
        self.assertIsNone(row["rtf_speedup"])
        self.assertIn("N/A", out)

    def test_zero_division_is_safe(self):
        zero = report(0.0, 0.0, 100.0, 0.0)
        base = self.write("zero.json", zero)
        other = self.write("other.json", report(5.0, 20.0, 100.0, 150.0))
        rows = cp.build_rows(base, [other, base])
        self.assertIsNone(rows[1]["ttfa_delta_pct"])  # baseline TTFA of 0
        self.assertIsNone(rows[1]["tokens_per_s_gain_pct"])  # baseline rate of 0
        self.assertIsNone(rows[2]["rtf_speedup"])  # candidate RTF of 0
        self.assertEqual(self.run_main("--baseline", base, "--candidates", other, base)[0], 0)

    def test_corrupt_and_missing_files_exit_nonzero(self):
        good = self.write("good.json", report(5.0, 20.0, 100.0, 150.0))
        bad = self.write("bad.json", "{not json")
        code, out, err = self.run_main("--baseline", good, "--candidates", bad)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("invalid JSON", err)
        code, _, err = self.run_main("--baseline", good, "--candidates", str(self.dir / "absent.json"))
        self.assertEqual(code, 1)
        self.assertIn("cannot read", err)
        code, _, err = self.run_main("--baseline", bad, "--candidates", good)
        self.assertEqual(code, 1)
        listy = self.write("list.json", "[1]")
        self.assertEqual(self.run_main("--baseline", good, "--candidates", listy)[0], 1)

    def test_no_usable_row_and_row_selection(self):
        failed = self.write("failed.json", {"rows": [{"index": 0, "status": "oom"}]})
        good = self.write("good.json", report(5.0, 20.0, 100.0, 150.0))
        self.assertEqual(self.run_main("--baseline", good, "--candidates", failed)[0], 1)
        self.assertEqual(self.run_main("--baseline", good, "--candidates", good, "--row", "7")[0], 1)
        self.assertEqual(self.run_main("--baseline", good, "--candidates", good, "--row", "0")[0], 0)

    def test_reference_report_schema_loads(self):
        reference = Path(__file__).resolve().parents[2] / "acemusic" / "profile" / "reference-20261129.json"
        row = cp.extract(str(reference), cp.load(reference))
        self.assertEqual(row["backend"], "MLX")
        self.assertEqual(row["hardware"], "Apple M5 Max")
        self.assertAlmostEqual(row["ttfa_s"] > 0 and 1, 1)
        self.assertIsNotNone(row["tokens_per_s"])


if __name__ == "__main__":
    unittest.main()
