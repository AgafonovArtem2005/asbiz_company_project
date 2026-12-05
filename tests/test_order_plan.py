from dataclasses import replace

from company.agent import _order_plan, stock_forecast, run_day_agent
from company.scenarios import DayEvent, generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


def test_arrivals_cover_future_demand_despite_a_shortage_today():
    state = {
        "day": 5, "days_total": 7, "cash": 1000, "stock": 0, "base_demand": 10,
        "in_transit": [{"qty": 20, "eta_day": 6}],
        "suppliers": [{"supplier_id": "S1", "base_lead_time": 2, "unit_cost": 5, "max_order": 100}],
    }
    forecast = stock_forecast(state, {}, {})
    assert [d["shortage"] for d in forecast] == [10, 0, 0]
    assert _order_plan(state, forecast, 100) == []


def test_suppliers_share_demand_and_cash_and_respect_purchase_limits():
    state = {
        "day": 5, "cash": 482.60, "base_demand": 28,
        "suppliers": [
            {"supplier_id": "S3", "base_lead_time": 1, "unit_cost": 9, "max_order": 60},
            {"supplier_id": "S2", "base_lead_time": 1, "unit_cost": 8.66, "max_order": 10},
            {"supplier_id": "S1", "base_lead_time": 2, "unit_cost": 8, "max_order": 120},
        ],
    }
    forecast = [{"day": 6, "shortage": 60}, {"day": 7, "shortage": 110}]
    assert _order_plan(state, forecast, 97) == [
        {"supplier_id": "S2", "qty": 10, "eta_day": 6},
        {"supplier_id": "S3", "qty": 28, "eta_day": 6},
        {"supplier_id": "S1", "qty": 18, "eta_day": 7},
    ]
    state["cash"] = 2000
    forecast[0]["shortage"] = 7
    assert _order_plan(state, forecast, 97) == [
        {"supplier_id": "S2", "qty": 7, "eta_day": 6},
        {"supplier_id": "S1", "qty": 97, "eta_day": 7},
    ]


def test_verification_updates_the_plan_before_the_next_model_decision():
    profile = replace(generate_company_profile(1, "team_01"), base_demand=10, initial_stock=10)
    profile = replace(profile, suppliers=tuple(
        replace(spec, max_order=2) if spec.supplier_id == "S2" else spec
        for spec in profile.suppliers
    ))
    scenario = generate_scenarios(1, "team_01", count=1, days=3)[0]
    report = DayEvent("RPT-GROWTH", 1, "demand_shift", "Продажи", "Рост спроса", True, 0.6)
    sim = CompanySim(profile, replace(scenario, events=(report,)))
    model = FakeLLM([
        {"tool": "verify_report", "args": {"event_id": report.event_id}},
        {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 2}},
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 11}},
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 10}},
        {"tool": "commit_day", "args": {}},
    ])
    ctx = ToolContext(sim, approve=default_order_policy)
    day = run_day_agent(model, build_registry(1), ctx, "Правила")
    assert day.steps[0].observation["order_plan"] == [
        {"supplier_id": "S2", "qty": 2, "eta_day": 2},
        {"supplier_id": "S3", "qty": 10, "eta_day": 2},
        {"supplier_id": "S1", "qty": 16, "eta_day": 3},
    ]
    assert "порога автозакупки 10" in day.steps[2].observation["error"]
    assert day.steps[3].observation["result"]["qty"] == 10
