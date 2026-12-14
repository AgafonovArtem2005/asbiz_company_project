import json

import pytest

from company.runner import run_suite
from company.scenarios import generate_scenarios
from tests.fakes import FakeLLM
from tools.analyze_traces import analyze, main, render


TEAM_ID = "team_01"


def tool(name, **args):
    return {"tool": name, "args": args}


def test_analyze_runner_trace_with_repairs_and_repeated_reads(tmp_path):
    # S1's accepted order on day 1 must be able to arrive on day 3.
    scenario = generate_scenarios(1, TEAM_ID, count=1, days=3)
    llm = FakeLLM([
        {"tools": [
            tool("get_state"),
            tool("get_state", scope="all"),
            tool("place_order", supplier_id="S1", qty=0),
            tool("place_order", supplier_id="S1", qty=3),
            tool("get_state"),
        ]},
        {"tools": [tool("verify_report", event_id="RPT-99"), tool("commit_day")]},
        tool("commit_day"),
        "Закрытие пропущено",
    ])
    result = run_suite(1, TEAM_ID, "both", scenario, llm=llm, save_dir=tmp_path, tag="v0")
    report = analyze(tmp_path / "v0")
    total = report["total"]
    episode, = result["starter"]

    assert report["pass_k"] is None
    assert total["traced_episodes"] == 1
    assert total["tool_calls"]["get_state"] == 3
    assert total["snapshot_read_calls"] == 3
    assert total["repeated_read_calls"] == 1
    assert total["repeated_read_rate"] == pytest.approx(1 / 3)
    assert total["day_statuses"] == {"committed": 2, "no_commit": 1}
    assert [total[name] for name in ("retry_true", "retry_false", "recovered")] == [1, 1, 1]
    assert total["recovery_rate"] == 1.0
    assert total["profit_per_1000_weighted_tokens"] == pytest.approx(
        1000 * episode.net_profit / episode.weighted_tokens
    )
    error = next(finding for finding in total["findings"] if finding.get("retry") is True)
    assert (error["run"], error["day"], error["step"], error["corrected_at_step"]) == (
        "v0", 1, 3, 4
    )


def test_three_runs_read_pass_k_and_keep_per_run_metrics(tmp_path, capsys):
    scenario = generate_scenarios(1, TEAM_ID, count=1, days=2)
    run_suite(
        1, TEAM_ID, "both", scenario, llm=FakeLLM([tool("commit_day")] * 2),
        save_dir=tmp_path, tag="v1",
    )
    llm = FakeLLM([tool("commit_day")] * 6)
    results = run_suite(
        1, TEAM_ID, "both", scenario, llm=llm, save_dir=tmp_path,
        tag="v1", runs=3, no_cache=True
    )
    assert main([str(tmp_path / "v1"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pass_k"] == results["pass_k"]
    assert [run["name"] for run in report["runs"]] == ["run_1", "run_2", "run_3"]
    assert report["total"]["episodes"] == 3
    assert report["total"]["llm_calls"] == 6
    assert report["total"]["day_statuses"] == {"committed": 6}
    assert "pass^3" in render(report)

    pass_path = tmp_path / "v1" / "pass_k.json"
    stale = json.loads(pass_path.read_text(encoding="utf-8"))
    stale["run_mean_profits"][0] += 100
    pass_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="расходится со сводками"):
        analyze(tmp_path / "v1")


def test_baseline_has_no_trace_or_token_rate(tmp_path):
    scenario = generate_scenarios(1, TEAM_ID, split="dev")
    run_suite(1, TEAM_ID, "baseline", scenario, save_dir=tmp_path)
    report = analyze(tmp_path / "baseline")
    assert report["total"]["mean_profit"] == 15802.58
    assert report["total"]["profit_per_1000_weighted_tokens"] is None
    assert report["total"]["traced_episodes"] == 0
    assert report["total"]["recovery_rate"] is None


def test_invalid_trace_names_file_and_line(tmp_path, capsys):
    (tmp_path / "summary.json").write_text('{"episodes":[]}', encoding="utf-8")
    (tmp_path / "traces.jsonl").write_text("\n{", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path)])
    assert error.value.code == 2
    assert "traces.jsonl:2" in capsys.readouterr().err
