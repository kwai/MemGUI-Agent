import json
import tempfile
import unittest
from pathlib import Path

from evaluate_predictions import evaluate

WAIT = '<tool_call>{"arguments":{"action":"wait"}}</tool_call>'
STOP = '<tool_call>{"arguments":{"action":"terminate"}}</tool_call>'


def score(predictions):
    gold = [
        {"task_id": task, "step": step, "messages": [{}, {}, {"content": WAIT}]}
        for task in ("a", "b")
        for step in (1, 2)
    ]
    rows = [
        {"task_id": task, "step": step, "prediction": reply}
        for task, step, reply in predictions
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        for name, data in (("gold.jsonl", gold), ("pred.jsonl", rows)):
            (path / name).write_text(
                "".join(json.dumps(row) + "\n" for row in data), encoding="utf-8"
            )
        report, _ = evaluate(path / "pred.jsonl", path / "gold.jsonl")
        return report


class TestTrajectoryCoverage(unittest.TestCase):
    def test_missing_step_only_affects_the_trajectory_score(self):
        report = score([("a", 1, WAIT), ("b", 2, WAIT), ("a", 2, WAIT)])
        self.assertEqual(report["total_steps"], 3)
        self.assertEqual(report["overall"]["match_acc"], 100)
        self.assertEqual(
            report["trajectory_level"],
            {"total": 2, "full_match": 1, "full_match_rate": 50},
        )

    def test_retry_does_not_count_as_a_missing_step(self):
        report = score([("a", 1, STOP), ("a", 1, WAIT)])
        self.assertEqual(report["total_steps"], 1)
        self.assertEqual(report["trajectory_level"]["full_match"], 0)

    def test_extra_prediction_cannot_fill_gap(self):
        report = score([("a", 1, WAIT), ("a", 3, WAIT)])
        self.assertEqual(report["trajectory_level"]["full_match"], 0)

    def test_complete_trajectory_with_wrong_step(self):
        report = score([("a", 1, WAIT), ("a", 2, STOP)])
        self.assertEqual(report["trajectory_level"]["full_match"], 0)

    def test_unstarted_tasks_stay_out_of_denominator(self):
        report = score([("a", 2, WAIT), ("a", 1, WAIT)])
        self.assertEqual(
            report["trajectory_level"],
            {"total": 1, "full_match": 1, "full_match_rate": 100},
        )

    def test_empty_run(self):
        self.assertEqual(score([])["trajectory_level"]["total"], 0)
