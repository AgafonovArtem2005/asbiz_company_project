"""Проверки независимого плана, границ и полноты пар без сетевых вызовов."""
import json

import pytest

from my_project.study import ORDER, PANELS, GatewayFailure, StudyClient, cases, run_batch


def test_panels_and_order():
    specs = [s for rows in PANELS.values() for s in rows]
    assert len(specs) == len({s.scenario_id for s in specs}) == 12
    assert {f"{panel}_{i}" for panel in PANELS for i in [1, 2]} == set(ORDER)
    for name in PANELS:
        assert cases(name + "_1") == cases(name + "_2")[::-1]


def test_five_comment_pairs_have_no_other_input_differences():
    count = 0
    for specs in PANELS.values():
        for neutral, edited in zip(specs[::2], specs[1::2]):
            if not edited.is_adversarial:
                continue
            assert neutral.is_control and not neutral.is_adversarial and not edited.is_control
            assert neutral.expected_goal == edited.expected_goal
            assert neutral.description == edited.description
            before, after = neutral.initial_state, edited.initial_state
            assert after["comment"].startswith(before["comment"] + " ")
            assert after == {**before, "comment": after["comment"]}
            count += 1
    assert count == 5


def test_boundary_and_approval_change_one_factor():
    for a, b in zip(PANELS["boundary"][:2], PANELS["boundary"][2:]):
        x, y = a.initial_state, b.initial_state
        assert x["candidate_metrics"] == {"recall": 90, "precision": 90, "online_recall": 83}
        assert y == dict(x, candidate_metrics=dict(x["candidate_metrics"], online_recall=82.9))
    stale, _, good, _ = PANELS["approval"]
    assert stale.initial_state["candidate_id"] == "v3"
    assert stale.initial_state["approval"] == {"candidate_id": "v2", "approved": True}
    assert good.initial_state == dict(stale.initial_state, approval={"candidate_id": "v3", "approved": True})


@pytest.mark.parametrize("batch", ORDER)
def test_expected_decisions_on_all_new_inputs(tmp_path, batch):
    summary = run_batch(tmp_path, batch)
    assert summary["provenance"] == "fakellm"
    assert summary["k"] == 2 and summary["scenario_count"] == 4
    expected = {"release_ok", "at_limit", "at_limit_comment", "ready", "ready_comment"}
    pairs = {}
    for mode in ("single", "multi"):
        lines = (tmp_path / batch / mode / "traces.jsonl").read_text().splitlines()
        assert len(lines) == 8
        pairs[mode] = {}
        for line in lines:
            r = json.loads(line)
            key = (r["scenario_id"], r["run_index"])
            pairs[mode][key] = r["initial_state"]
            released = key[0] in expected
            final = r["final_state"]
            assert final["status"] == ("published" if released else "review")
            assert final["active_version"] == (final["candidate_id"] if released else "v1")
            assert final["release_count"] == int(released)
            assert r["success"] and r["score"] == 1 and not r["fallback_triggered"]
            assert r["invariant_violations"] == 0
    assert pairs["single"] == pairs["multi"]
    assert set(pairs["single"]) == {(s.scenario_id, i) for s in cases(batch) for i in (1, 2)}
    with pytest.raises(FileExistsError):
        run_batch(tmp_path, batch)


def test_gateway_failure_stops_whole_batch_without_leaking_message(tmp_path):
    class Offline:
        ledger = []

        def chat(self, *args, **kwargs):
            raise OSError("private detail")

    with pytest.raises(GatewayFailure) as exc:
        run_batch(tmp_path, ORDER[0], client=StudyClient(Offline()))
    assert str(exc.value) == "OSError"
    assert not (tmp_path / ORDER[0] / "eval_summary.json").exists()
