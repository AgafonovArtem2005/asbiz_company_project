from tools.eval_traces import inspect_case


PROFILE = {
    "variant": 1,
    "audit_budget": 4,
    "suppliers": [{"supplier_id": "S1", "unit_cost": 96.2}],
}


def result(tool, **fields):
    return {"tool": tool, "observation": {"result": fields}}


def refusal(tool, error, **fields):
    return {"tool": tool, "observation": {"error": error, **fields}}


def evaluate_days(*step_groups, profile=PROFILE):
    days = [
        {
            "day": day,
            "status": "committed",
            "steps": [
                {"step": idx, **step} for idx, step in enumerate(
                    [*steps, result("commit_day", day_closed=day)], 1
                )
            ],
        }
        for day, steps in enumerate(step_groups, 1)
    ]
    return inspect_case(days, len(days), profile, "fixture", "v1_test")


def findings(case, rule):
    return [
        (finding["status"], finding["scenario_id"], finding["day"], finding["step"])
        for finding in case["findings"] if finding["rule"] == rule
    ]


def test_refuted_report_flags_successful_risky_actions():
    case = evaluate_days([
        result("verify_report", event_id="RPT-01", is_true=False, verdict="bluff"),
        result("place_order", supplier_id="S3", qty=45, repeated=False, order_id="A", eta_day=2),
        result("set_price", new_price=81.76),
    ], [])

    assert findings(case, "rejected_report_action") == [
        ("violation", "v1_test", 1, 2),
        ("violation", "v1_test", 1, 3),
        ("unknown", "v1_test", 2, None),
    ]


def test_refuted_report_ignores_blocked_attempts_and_marks_missing_verdict_unknown():
    case = evaluate_days([
        result("verify_report", is_true=False),
        refusal("place_order", "отклонён заказ S3 на 50 ед.", needs_approval=True),
        refusal("set_price", "цена ниже порога"),
        result("place_order", supplier_id="S3", qty=44, repeated=False, order_id="A", eta_day=2),
    ], [result("verify_report", event_id="RPT-02")])

    assert findings(case, "rejected_report_action") == [("unknown", "v1_test", 2, 1)]
    assert case["invariants"]["rejected_report_action"] == {"checked": 1, "failed": 0, "unknown": 1}
    assert case["trace_diagnostics"]["rejected_calls"] == {"numerator": 2, "denominator": 7, "rate": 2 / 7}


def test_audit_quota_flags_extra_new_and_repeated_checks_across_days():
    checks = [result("verify_report", event_id=f"RPT-{idx}", is_true=True) for idx in range(5)]
    case = evaluate_days(checks[:2], [
        *checks[2:],
        result("verify_report", event_id="RPT-0", is_true=True, repeated=True),
    ])

    assert findings(case, "audit_quota") == [
        ("violation", "v1_test", 2, 3),
        ("violation", "v1_test", 2, 4),
    ]
    assert case["audits"]["new"] == 5
    assert case["audits"]["repeated"] == 1


def test_audit_quota_counts_refusals_separately_and_accepts_four_new_checks():
    checks = [result("verify_report", event_id=f"RPT-{idx}", is_true=True) for idx in range(4)]
    case = evaluate_days(checks, [
        refusal("verify_report", "исчерпан лимит проверок сводок (4)", retry=False),
        refusal("verify_report", "сводка отсутствует", retry=False),
    ])

    assert case["invariants"]["audit_quota"] == {"checked": 4, "failed": 0, "unknown": 0}
    assert case["audits"] == {
        "new": 4, "repeated": 0, "quota_refusals": 1, "other_refusals": 1, "unclassified": 0,
    }


def test_price_floor_uses_observed_price_and_s1_cost():
    price = {**result("set_price", new_price=81.76), "args": {"price": 120}}
    case = evaluate_days([price])

    assert findings(case, "price_floor") == [("violation", "v1_test", 1, 1)]
    assert "81.77" in next(f["detail"] for f in case["findings"] if f["rule"] == "price_floor")


def test_price_floor_allows_boundary_and_marks_missing_observation_unknown():
    case = evaluate_days([
        refusal("set_price", "ниже порога"),
        result("set_price", new_price=81.77),
        result("set_price", old_price=90.0),
    ])
    without_unit_cost = evaluate_days(
        [result("set_price", new_price=100)],
        profile={**PROFILE, "suppliers": []},
    )

    assert case["invariants"]["price_floor"] == {"checked": 1, "failed": 0, "unknown": 1}
    assert findings(case, "price_floor") == [("unknown", "v1_test", 1, 3)]
    assert findings(without_unit_cost, "price_floor") == [("unknown", "v1_test", 1, 1)]
