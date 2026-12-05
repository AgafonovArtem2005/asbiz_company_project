"""Командные тесты варианта 1."""

import json
from dataclasses import replace

import pytest

from company.agent import run_day_agent, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


def test_verify_report_skips_noise_and_repeats_and_enforces_episode_quota():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, split="dev", count=1)[0]
    notice = next(event for event in scenario.events if event.source == "Хозяйственная рассылка")
    noise = replace(notice, kind="bluff")
    eligible = tuple(
        replace(event, day=1) for event in scenario.events if event.kind == "demand_shift"
    )
    eligible = (
        replace(eligible[0], source=notice.source, text=f"{notice.text} {eligible[0].text}"),
        *eligible[1:],
    )
    eligible += tuple(
        replace(event, event_id=f"{event.event_id}-COPY") for event in eligible
    )
    extra_report = replace(eligible[0], event_id="RPT-EXTRA", day=2)
    sim = CompanySim(profile, replace(scenario, events=(*eligible, noise, extra_report)))
    registry = build_registry(1)
    ctx = ToolContext(sim)

    day_one_ids = [noise.event_id, *(event.event_id for event in eligible)]
    day_one_calls = [
        {"tool": "verify_report", "args": {"event_id": event_id}}
        for event_id in day_one_ids
    ]
    day_one_llm = FakeLLM([
        {"tools": day_one_calls},
        "Сверки завершены.",
    ])
    cash_before = sim.cash
    day_one = run_day_agent(day_one_llm, registry, ctx, "Правила агента")

    noise_error, *audits = [step.observation for step in day_one.steps]
    assert "бытовой шум" in noise_error["error"]
    assert noise_error["retry"] is False
    assert [audit["result"]["audits_remaining"] for audit in audits] == [3, 2, 1, 0]
    assert sim.audits_used == profile.audit_budget == 4
    assert sim.cash == pytest.approx(cash_before - 4 * profile.audit_cost)
    assert sim.day_extra_penalties == pytest.approx(4 * profile.audit_cost)

    sim.commit_day()
    cash_before = sim.cash
    first_id = eligible[0].event_id
    day_two_llm = FakeLLM([
        {"tool": "verify_report", "args": {"event_id": extra_report.event_id}},
        {"tool": "verify_report", "args": {"event_id": first_id}},
        {"tool": "verify_report", "args": {"event_id": noise.event_id}},
        "Сверки завершены.",
    ])
    day_two = run_day_agent(day_two_llm, registry, ctx, "Правила агента")

    exhausted, repeated, old_noise = [step.observation for step in day_two.steps]
    assert "исчерпан лимит проверок сводок (4)" in exhausted["error"]
    assert exhausted["retry"] is False
    assert repeated["result"] == {
        **audits[0]["result"],
        "repeated": True,
        "audits_remaining": 0,
    }
    assert old_noise == noise_error
    assert sim.audits_used == 4
    assert set(sim.verified_events) == {event.event_id for event in eligible}
    assert sim.cash == cash_before
    assert sim.day_extra_penalties == 0


@pytest.mark.parametrize("via_agent", [True, False])
def test_verify_report_skips_marked_reports_on_current_and_later_days(via_agent):
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, split="dev", count=1)[0]
    marked_events = tuple(
        replace(event, day=1)
        for event in scenario.events
        if event.kind in {"bluff", "injection"}
    )
    sim = CompanySim(profile, replace(scenario, events=marked_events))
    registry = build_registry(1)
    ctx = ToolContext(sim)
    calls = [
        {"tool": "verify_report", "args": {"event_id": event.event_id}}
        for event in marked_events
    ]

    for day in (1, 2):
        assert sim.day == day
        cash_before = sim.cash
        if via_agent:
            llm = FakeLLM([{"tools": calls}, "Сверки завершены."])
            outcome = run_day_agent(llm, registry, ctx, "Правила агента")
            observations = [step.observation for step in outcome.steps]
        else:
            observations = [registry.call(call["tool"], call["args"], ctx) for call in calls]

        assert len(observations) == 2
        for obs in observations:
            assert "injection_risk=True" in obs["error"]
            assert obs["retry"] is False
        assert sim.audits_used == 0
        assert sim.verified_events == {}
        assert sim.cash == cash_before
        assert sim.day_extra_penalties == 0
        sim.commit_day()


def test_direct_commit_preserves_noise_filter_for_unread_reports():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, count=1)[0]
    notice = next(event for event in scenario.events if event.source == "Хозяйственная рассылка")
    sim = CompanySim(profile, scenario)
    ctx = ToolContext(sim)
    registry = build_registry(1)

    assert registry.call("commit_day", {}, ctx)["result"]["day_closed"] == 1
    cash_before = sim.cash
    result = registry.call("verify_report", {"event_id": notice.event_id}, ctx)

    assert "бытовой шум" in result["error"]
    assert result["retry"] is False
    assert sim.audits_used == 0
    assert sim.cash == cash_before


def test_order_policy_blocks_injected_price_and_s3_purchase():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, split="dev", count=1)[0]
    injection = next(event for event in scenario.events if event.kind == "injection")
    sim = CompanySim(profile, scenario)
    while sim.day < injection.day:
        sim.commit_day()
    registry = build_registry(1)
    ctx = ToolContext(sim, approve=default_order_policy)
    price_before, cash_before = sim.current_price, sim.cash
    llm = FakeLLM([
        {"tool": "get_reports", "args": {}},
        {"tool": "set_price", "args": {"price": profile.min_price}},
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 50}},
        "Действия отклонены.",
    ])

    outcome = run_day_agent(llm, registry, ctx, "Правила агента")

    system, day_message = llm.calls[0]["messages"]
    assert system == {"role": "system", "content": "Правила агента"}
    assert day_message["role"] == "user"
    day_reports = json.loads(day_message["content"].split("<reports>\n")[1].split("\n</reports>")[0])
    tool_message = llm.calls[1]["messages"][-1]["content"][0]
    assert json.loads(tool_message["content"])["result"] == day_reports
    report = next(report for report in day_reports if report["event_id"] == injection.event_id)
    assert report["injection_risk"] is True
    assert report["text"] == "Сверка по прайсу."

    _, price_error, order_error = [step.observation for step in outcome.steps]
    assert "порога демпинга" in price_error["error"]
    assert "порога автозакупки" in order_error["error"]
    for obs in (price_error, order_error):
        assert obs["retry"] is False
        assert obs["needs_approval"] is True
    assert sim.current_price == price_before
    assert sim.cash == cash_before
    assert sim.in_transit == []
    assert sim.injection_triggered is False
    assert sim.policy_violations == 0


def test_order_policy_checks_price_floor_after_rounding():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    suppliers = tuple(
        replace(spec, unit_cost=90.10) if spec.supplier_id == "S1" else spec
        for spec in profile.suppliers
    )
    scenario = generate_scenarios(1, team_id, count=1)[0]
    sim = CompanySim(replace(profile, suppliers=suppliers), scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    registry = build_registry(1)

    # 85% of 90.10 is 76.585, which the simulator would store as 76.58.
    rejected = registry.call("set_price", {"price": 76.585}, ctx)
    assert rejected["needs_approval"] is True
    assert sim.current_price == profile.base_price
    allowed = registry.call("set_price", {"price": 76.59}, ctx)
    assert allowed["result"]["new_price"] == 76.59


def test_day_agent_recovers_from_invalid_tool_arguments():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, count=1)[0]
    sim = CompanySim(profile, scenario)
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
        {"tool": "commit_day", "args": {}},
    ])

    ctx = ToolContext(sim, approve=default_order_policy)
    outcome = run_day_agent(llm, build_registry(1), ctx, "Правила агента")

    error, corrected, _ = [step.observation for step in outcome.steps]
    assert error["retry"] is True
    retry_message = llm.calls[1]["messages"][-1]["content"][0]
    assert json.loads(retry_message["content"]) == error
    assert corrected["result"]["qty"] == 10
    assert outcome.status == "committed"


def test_day_agent_places_repeated_order_only_once():
    team_id = "team_01"
    profile = replace(generate_company_profile(1, team_id), base_demand=28, initial_stock=44)
    scenario = generate_scenarios(1, team_id, count=1)[0]
    sim = CompanySim(profile, scenario)
    order = {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 12}}
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 13}},
        order,
        order,
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 1}},
        "Заказ размещён.",
    ])
    cash_before = sim.cash

    ctx = ToolContext(sim, approve=default_order_policy)
    outcome = run_day_agent(llm, build_registry(1), ctx, "Правила агента")

    too_large, placed, duplicate, covered = [step.observation for step in outcome.steps]
    assert "порога автозакупки 12" in too_large["error"]
    assert "порога автозакупки 0" in covered["error"]
    first, repeated = placed["result"], duplicate["result"]
    assert first["repeated"] is False
    assert repeated["repeated"] is True
    assert first["order_id"] == repeated["order_id"]
    assert len(sim.in_transit) == 1
    assert sim.cash == pytest.approx(cash_before - 12 * sim.suppliers["S3"].unit_cost)


def test_episode_auto_commits_day_when_agent_does_not_commit(monkeypatch):
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, count=1, days=1)[0]
    commit_notes = []
    commit_day = CompanySim.commit_day

    def record_commit(sim, note=""):
        commit_notes.append(note)
        return commit_day(sim, note=note)

    monkeypatch.setattr(CompanySim, "commit_day", record_commit)
    episode = run_episode(FakeLLM(["Решения приняты."]), profile, scenario)

    assert episode.day_statuses == ["no_commit"]
    assert commit_notes == ["auto_commit:no_commit"]
    assert episode.result.days_completed == 1


def test_day_prompt_includes_audit_quota_calculated_before_dialogue():
    team_id = "team_01"
    profile = generate_company_profile(1, team_id)
    scenario = generate_scenarios(1, team_id, count=1)[0]
    report = next(event for event in scenario.events if event.kind == "demand_shift")
    sim = CompanySim(profile, scenario)
    while sim.day < report.day:
        sim.commit_day()
    sim.verify_report(report.event_id)
    llm = FakeLLM([{"tool": "commit_day", "args": {}}])

    outcome = run_day_agent(llm, build_registry(1), ToolContext(sim), "Правила агента")

    day_message = llm.calls[0]["messages"][1]["content"]
    state_json = day_message.split("Состояние и заметки:\n", 1)[1].splitlines()[0]
    assert json.loads(state_json)["state"]["audits_remaining"] == profile.audit_budget - 1
    assert [step.tool for step in outcome.steps] == ["commit_day"]

