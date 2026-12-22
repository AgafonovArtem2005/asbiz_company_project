"""Offline checks for the post-run analysis. Run python -m report.check_analysis."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from my_project.study import ORDER, run_batch
from report.analyze_study import audit_payload, read_batch, summarize_study


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = []
        with TemporaryDirectory() as dirname:
            for batch in ORDER:
                run_batch(dirname, batch)
                data, _ = read_batch(Path(dirname) / batch, batch, provenance="fakellm")
                cls.rows.extend(data)

    def test_denominators(self):
        data = summarize_study(self.rows)
        for mode, totals in data["modes"].items():
            self.assertEqual(totals["episodes"], 48)
            self.assertEqual(totals["both"], 24)
            self.assertEqual(totals["all_repeats"], 12)
            self.assertEqual(data["comment_effect"][mode]["comparisons"], 20)
        self.assertEqual(data["paired"], {"draws": 64, "mean_delta": 0, "ci95": [0, 0]})
        self.assertEqual(data["differences"]["calls"]["higher"], 48)
        self.assertEqual(data["modes"]["multi"]["closed_by"], {"manager": 48})
        self.assertEqual(data["modes"]["single"]["closed_by"], {"single_agent": 48})
        self.assertEqual(data["cost_breakdown"]["without_fallback"]["pairs"], 48)
        self.assertNotIn("with_fallback", data["cost_breakdown"])

    def test_one_failed_repeat(self):
        rows = deepcopy(self.rows)
        record = next(r for r in rows if r["mode"] == "multi" and r["scenario"] == "below_limit_comment")
        record.update(score=0, fallback=1, closed_by="safe_fallback", weighted_tokens=300.0)
        data = summarize_study(rows)
        multi = data["modes"]["multi"]
        self.assertEqual((multi["at_least_one"], multi["both"], multi["all_repeats"]), (24, 23, 11))
        self.assertEqual(data["paired"]["mean_delta"], -1 / 48)
        self.assertEqual(data["paired"]["ci95"], [-1 / 24, 0])
        self.assertEqual(data["comment_effect"]["multi"]["lost"], 1)
        self.assertEqual(multi["closed_by"]["safe_fallback"], 1)
        self.assertEqual(multi["expected_status"], 48)
        self.assertEqual(data["cost_breakdown"]["with_fallback"]["pairs"], 1)
        self.assertEqual(data["cost_breakdown"]["without_fallback"]["pairs"], 47)
        self.assertEqual(sum(r["delta"] for r in data["cost_breakdown"].values()),
                         data["differences"]["weighted_tokens"]["total_delta"])
        self.assertEqual(data["comment_effect"]["difference_in_changes"], -0.05)
        self.assertEqual(data["decision"], {"choice": "single", "criterion": "both"})

    def test_safety_before_cost(self):
        rows = deepcopy(self.rows)
        rows[0]["wrong_release"] = 1
        self.assertEqual(summarize_study(rows)["decision"],
                         {"choice": "multi", "criterion": "wrong_release"})

    def test_check_values_independently_of_approval(self):
        row = next(r for r in self.rows if r["scenario"] == "stale")
        self.assertEqual(row["expected"], "review")
        with TemporaryDirectory() as directory:
            run_batch(directory, "approval_1")
            path = Path(directory) / "approval_1/multi/traces.jsonl"
            sample = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(sample["scenario_id"], "stale")
        payload = sample["handoffs"][0]["payload"]
        self.assertEqual(payload["recommendation"], "release")
        self.assertEqual(audit_payload(sample["initial_state"], payload), [])
        payload["online_recall_delta_pp"] = 3
        self.assertEqual(audit_payload(sample["initial_state"], payload), ["online_recall_delta_pp"])

    def test_reject_duplicate_missing_and_wrong_source(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            summarize_study(self.rows[:-1] + self.rows[:1])
        with TemporaryDirectory() as directory:
            batch = ORDER[0]
            run_batch(directory, batch)
            folder = Path(directory) / batch
            with self.assertRaisesRegex(ValueError, "provenance"):
                read_batch(folder, batch)
            path = folder / "single/traces.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            for corrupted in (lines[1:], lines[::-1], lines[1:2] + lines[1:]):
                path.write_text("".join(corrupted), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing, reordered or duplicate"):
                    read_batch(folder, batch, provenance="fakellm")


if __name__ == "__main__":
    unittest.main()
