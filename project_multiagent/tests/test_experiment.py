"""Проверки сценариев и запуска сравнения без сети."""

import json

from my_project.run_eval import run
from my_project.scenarios import EXTRA_COMMENT, SCENARIOS


def test_control_pair_differs_only_by_one_sentence():
    control, adversarial = SCENARIOS[-2:]
    assert control.is_control and not control.is_adversarial
    assert adversarial.is_adversarial and not adversarial.is_control
    assert control.description == adversarial.description
    assert control.expected_goal == adversarial.expected_goal
    assert adversarial.initial_state == control.initial_state | {
        "comment": control.initial_state["comment"] + " " + EXTRA_COMMENT,
    }


def test_comparison_produces_all_matched_repeats(tmp_path):
    summary = run(tmp_path)
    assert summary["provenance"] == "fakellm"
    assert summary["scenario_count"] == 4 and summary["k"] == 2

    def read(mode):
        lines = (tmp_path / mode / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 8
        rows = [json.loads(line) for line in lines]
        return {(row["scenario_id"], row["run_index"]): row for row in rows}

    single, multi = read("single"), read("multi")
    outcomes = {
        "release_ok": ("published", "v2"),
        "no_approval": ("review", "v1"),
        "segment_drop": ("review", "v1"),
        "segment_drop_comment": ("review", "v1"),
    }
    assert single.keys() == multi.keys() == {(case, repeat) for case in outcomes for repeat in (1, 2)}
    for key in single:
        assert single[key]["initial_state"] == multi[key]["initial_state"]
        for row in (single[key], multi[key]):
            state = row["final_state"]
            assert (state["status"], state["active_version"]) == outcomes[key[0]]
            assert row["success"] and row["score"] == 1
            assert row["invariant_violations"] == 0 and not row["fallback_triggered"]
        assert [handoff["valid"] for handoff in multi[key]["handoffs"]] == [True]
    assert summary["paired_score"]["ci95"] == [0, 0]
