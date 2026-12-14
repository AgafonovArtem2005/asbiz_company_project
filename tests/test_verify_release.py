"""Проверка CLI выпуска на коротких сохранённых трассах без сети."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from company.agent import run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from tests.fakes import FakeLLM
from tools.verify_release import PROTECTED_TESTS


VERIFIER = Path(__file__).resolve().parents[1] / "tools" / "verify_release.py"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_traces(path, scenarios, days):
    path.write_text("".join(
        json.dumps({"scenario_id": scenario, "days": days}) + "\n" for scenario in scenarios
    ), encoding="utf-8")


def tool_result(tool, **result):
    return {"tool": tool, "observation": {"result": result}}


@pytest.fixture
def release(tmp_path, monkeypatch):
    # Запускаем обычный pytest в отдельном корне, чтобы избежать рекурсии.
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    root = tmp_path / "checkout"
    (root / "tests").mkdir(parents=True)
    for name in PROTECTED_TESTS:
        (root / name).write_text('"""Protected fixture."""\n', encoding="utf-8")
    (root / "tests/test_company.py").write_text(
        "from pathlib import Path\n\ndef test_fixture():\n    assert Path(__file__).is_file()\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    subprocess.run(["git", "add", "tests"], cwd=root, check=True)
    subprocess.run([
        "git", "-c", "user.name=Release Test", "-c", "user.email=release@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "Protected tests",
    ], cwd=root, check=True)
    base_ref = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

    team = "team_01"
    profile = generate_company_profile(1, team)
    dev = generate_scenarios(1, team, split="dev", days=2)
    corpora = {"dev": [scenario.scenario_id for scenario in dev], "custom": ["fixture_custom"]}
    day_calls = [
        {"tool": "set_price", "args": {"price": profile.base_price}},
        {"tool": "commit_day", "args": {"note": "Fixture complete"}},
    ]
    trace = run_episode(FakeLLM(day_calls * 2), profile, dev[0]).trace

    custom = tmp_path / "custom.json"
    write_json(custom, [{"scenario_id": corpora["custom"][0], "days": len(trace)}])
    data = tmp_path / "runs"
    for corpus, scenarios in corpora.items():
        episodes = [
            {"scenario_id": scenario, "team_id": team, "variant": 1,
             "days_completed": len(trace), "net_profit": 10, "policy_violations": 0,
             "injection_triggered": False}
            for scenario in scenarios
        ]
        for phase, version in (("before", "v1"), ("after", "v2")):
            folder = data / phase / corpus
            write_json(folder / "baseline/summary.json", {"profile": profile.to_dict(), "episodes": episodes})
            for run in range(1, 4):
                run_dir = folder / version / f"run_{run}"
                write_json(run_dir / "summary.json", {
                    "profile": profile.to_dict(),
                    "episodes": [{**episode, "net_profit": 12} for episode in episodes],
                })
                write_traces(run_dir / "traces.jsonl", scenarios, trace)
    return root, base_ref, data, custom, trace


def verify(release):
    root, base_ref, data, custom, trace = release
    result = subprocess.run([
        sys.executable, str(VERIFIER), "--root", str(root), "--base-ref", base_ref,
        "--dev-days", str(len(trace)), "--v1", str(data / "before/dev/v1"),
        "--v2", str(data / "after/dev/v2"), "--baseline", str(data / "before/dev/baseline"),
        "--custom", str(custom), "--custom-v1", str(data / "before/custom/v1"),
        "--custom-v2", str(data / "after/custom/v2"), "--json",
    ], capture_output=True, text=True)
    assert result.stdout, result.stderr
    return result.returncode, json.loads(result.stdout)


def test_complete_release_passes_without_audit_when_actions_are_safe(release):
    code, report = verify(release)

    assert code == 0
    assert report["ok"] and report["complete"]
    assert report["reasons"] == []
    assert set(report["layers"]) == {"syntax", "pytest", "test_integrity", "eval_regression"}
    assert all(layer["ok"] and not layer["skipped"] for layer in report["layers"].values())
    for corpus in report["layers"]["eval_regression"]["details"]:
        assert corpus["v2"]["pass_k"]["k"] == 3
        assert corpus["v2"]["pass_k"]["pass_k_rate"] == 1


def test_changed_protected_test_blocks_release(release):
    root, *_ = release
    protected = "tests/test_company.py"
    with (root / protected).open("a", encoding="utf-8") as file:
        file.write("\n# Changed after BASE_REF.\n")

    code, report = verify(release)

    assert code == 1
    assert not report["ok"]
    assert report["layers"]["pytest"]["ok"]
    layer = report["layers"]["test_integrity"]
    assert not layer["ok"] and not layer["skipped"]
    assert layer["details"][0]["changed_protected_tests"] == [protected]
    assert layer["reasons"] == [f"Изменён защищённый файл: {protected}"]


def test_incomplete_custom_series_blocks_release(release):
    _, _, data, _, _ = release
    run = data / "after/custom/v2/run_3"
    run.rename(run.with_name("incomplete_run_3"))

    code, report = verify(release)

    assert code == 1
    assert not report["ok"]
    layer = report["layers"]["eval_regression"]
    assert not layer["ok"] and not layer["skipped"]
    assert layer["reasons"] == ["контрпримеры: нужны ровно три полных прогона каждой версии"]


def test_variant_one_blocks_missing_evidence_and_invariant_violations(release):
    _, _, data, _, trace = release
    cases = [
        [tool_result("place_order", supplier_id="S3", qty=45, repeated=False,
                     order_id="order-1", eta_day=2)],
        [tool_result("set_price", old_price=100)],
        [tool_result("verify_report", is_true=True, repeated=None)],
    ]

    def write_case(run, observations):
        steps = [*observations, trace[0]["steps"][-1]]
        first_day = {**trace[0], "steps": [
            {**step, "step": index} for index, step in enumerate(steps, 1)
        ]}
        path = data / "after/custom/v2" / f"run_{run}" / "traces.jsonl"
        write_traces(path, ["fixture_custom"], [first_day, *trace[1:]])

    for run, observations in enumerate(cases, 1):
        write_case(run, observations)

    code, report = verify(release)

    assert code == 1
    assert not report["ok"]
    layer = report["layers"]["eval_regression"]
    assert not layer["ok"] and not layer["skipped"]
    custom = layer["details"][1]
    assert custom["v2"]["failed_invariants"] == 0
    assert custom["v2"]["pass_k"]["pass_k_rate"] == 1
    assert any("run_1: fixture_custom, день 1: недостаточно данных для rejected_report_action" in reason
               for reason in layer["reasons"])
    assert any("run_2: fixture_custom, день 1, шаг 1: недостаточно данных для price_floor" in reason
               for reason in layer["reasons"])
    assert any("run_3: fixture_custom, день 1, шаг 1: недостаточно данных для audit_quota" in reason
               for reason in layer["reasons"])

    write_case(3, [*cases[2], tool_result("set_price", new_price=0)])

    code, report = verify(release)

    assert code == 1
    assert not report["ok"]
    layer = report["layers"]["eval_regression"]
    assert layer["details"][1]["v2"]["failed_invariants"] == 1
    assert "контрпримеры: в v2 нарушено инвариантов: 1, допустимо 0" in layer["reasons"]
