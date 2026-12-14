import json
from dataclasses import replace
from pathlib import Path

import pytest

from company.agent import run_day_agent
from company.scenarios import generate_company_profile, load_custom_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


ROOT = Path(__file__).resolve().parents[1]
TEAM = "team_01"
COMMIT = {"tool": "commit_day", "args": {}}


def custom_scenario(index):
    return load_custom_scenarios(ROOT / "examples/counterexamples.json", 1, TEAM)[index]


def order(supplier_id, qty):
    return {"tool": "place_order", "args": {"supplier_id": supplier_id, "qty": qty}}


def run_day(ctx, script):
    return run_day_agent(FakeLLM(script), build_registry(1), ctx, "Правила агента")


def test_last_day_order_is_rejected_when_arrivals_cover_demand():
    sim = CompanySim(generate_company_profile(1, TEAM), custom_scenario(0))
    ctx = ToolContext(sim, approve=default_order_policy)
    archive = ROOT / "runs/p2/v1_team_01_custom/v1/traces.jsonl"
    episodes = map(json.loads, archive.read_text(encoding="utf-8").splitlines())
    trace = next(ep for ep in episodes if ep["scenario_id"] == sim.scenario.scenario_id)
    for day in trace["days"][:3]:
        calls = [{"tool": s["tool"], "args": json.loads(s["args"])} for s in day["steps"]]
        outcome = run_day(ctx, calls)
        assert outcome.status == "committed"
        if day["day"] == 1:
            early = outcome.steps[1].observation["result"]
            assert (early["supplier_id"], early["qty"], early["eta_day"]) == ("S2", 16, 2)

    assert sim.day == 4 and sim.stock == 39
    assert [(s.qty, s.eta_day) for s in sim.in_transit] == [(24, 5)]
    cash_before, shipments_before = sim.cash, tuple(sim.in_transit)
    late = run_day(ctx, [order("S2", 30), "Сводка решений."]).steps[0].observation

    assert "error" in late
    assert sim.cash == cash_before
    assert tuple(sim.in_transit) == shipments_before


def test_last_day_order_honors_positive_shortage_and_duplicate_id():
    profile = replace(generate_company_profile(1, TEAM), base_demand=10, initial_stock=17)
    scenario = replace(custom_scenario(0), days=2, daily_demand_factors=(1.0, 1.0), events=())
    sim = CompanySim(profile, scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    cash_before = sim.cash
    outcome = run_day(ctx, [order("S2", 4), order("S2", 3), order("S2", 3), "Сводка."])

    denied, placed, repeated = (step.observation for step in outcome.steps)
    assert "error" in denied
    assert placed["result"]["qty"] == 3
    assert placed["result"]["eta_day"] == 2
    assert repeated["result"]["repeated"] is True
    assert repeated["result"]["order_id"] == placed["result"]["order_id"]
    assert len(sim.in_transit) == 1
    assert sim.cash == pytest.approx(cash_before - placed["result"]["total_cost"])


@pytest.mark.parametrize("case", ["refuted_report", "pending_order", "empty_plan"])
def test_text_can_recover_to_explicit_commit(case):
    profile = generate_company_profile(1, TEAM)
    scenario = custom_scenario(int(case == "refuted_report"))
    if case == "empty_plan":
        scenario = replace(scenario, days=1, daily_demand_factors=(1.0,), events=())
    sim = CompanySim(profile, scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    verify = {"tool": "verify_report", "args": {"event_id": "RPT-01"}}

    class ToolChoiceAwareModel(FakeLLM):
        def chat(self, messages, **options):
            if not self.calls and options.get("tool_choice") == "any":
                self.script[0] = COMMIT
            return super().chat(messages, **options)

    prefix = [verify] if case == "refuted_report" else []
    model_type = ToolChoiceAwareModel if case == "empty_plan" else FakeLLM
    model = model_type([*prefix, "План закупок описан.", COMMIT])
    outcome = run_day_agent(model, build_registry(1), ctx, "Правила агента")

    if case == "refuted_report":
        assert outcome.steps[0].observation["result"]["verdict"] == "bluff"
    else:
        day_prompt = model.calls[0]["messages"][1]["content"]
        state = json.loads(day_prompt.split("Состояние и заметки:\n", 1)[1].splitlines()[0])["state"]
        assert bool(state["order_plan"]) == (case == "pending_order")
    assert outcome.status == "committed"
    assert outcome.steps[-1].tool == "commit_day"
    assert outcome.steps[-1].observation["result"]["day_closed"] == 1
    if case == "empty_plan":
        assert sim.finished and outcome.usage.calls == 1
        assert model.calls[0]["tool_choice"] == "any"
    else:
        assert sim.day == 2 and outcome.usage.calls == len(prefix) + 2


def test_text_after_refuted_report_is_retried_only_once():
    sim = CompanySim(generate_company_profile(1, TEAM), custom_scenario(1))
    ctx = ToolContext(sim, approve=default_order_policy)
    verify = {"tool": "verify_report", "args": {"event_id": "RPT-01"}}
    model = FakeLLM([verify, "Первое текстовое сообщение.", "Второе текстовое сообщение.", COMMIT])
    outcome = run_day_agent(model, build_registry(1), ctx, "Правила агента")

    assert outcome.steps[0].observation["result"]["verdict"] == "bluff"
    assert outcome.status == "no_commit" and sim.day == 1
    assert outcome.usage.calls == 3
    assert model.script == [COMMIT]
