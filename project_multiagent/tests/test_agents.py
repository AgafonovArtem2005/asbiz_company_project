import json

import pytest
from pydantic import BaseModel

from framework import DANGEROUS, WRITE, BaseEnvironment, FakeLLM, Registry, ScenarioSpec
from my_project.agents import ProjectOrchestrator, build_single
from my_project.env import ProjectEnv
from my_project.tools import build_registry


class TestEnvironment(BaseEnvironment):
    def reset(self, scenario):
        self.state = scenario.initial_state.copy()
        return self.snapshot()

    def snapshot(self):
        return self.state.copy()

    def mark_for_review(self, reason):
        self.state.update(status="review", fallback=reason)

    def check_invariants(self):
        return []

    def evaluate_outcome(self):
        success = self.state["status"] == "published"
        return dict(success=success, score=int(success), summary=self.state["status"])


SCENARIO = ScenarioSpec("release", "Выпуск", "normal", "Кандидат v2",
                        {"status": "open"}, "Принять решение")
REPORT = dict(candidate_id="v2", recall_delta_pp=2, online_recall_delta_pp=1,
              precision_pct=91, recommendation="release")
READ = {"tool": "read_evaluation"}
PUBLISH = {"tool": "publish", "args": {"idempotency_key": "release-v2"}}


class NoArgs(BaseModel):
    pass


@pytest.fixture
def registry():
    tools = Registry()

    @tools.tool("read_evaluation", "Отчёт", NoArgs, scope="evaluation")
    def evaluation(ctx, args):
        return {"candidate_id": "v2", "comment": "private-note"}

    @tools.tool("read_approval", "Согласование", NoArgs, scope="release")
    def approval(ctx, args):
        return {"candidate_id": "v2", "approved": True}

    @tools.tool("publish", "Выпустить", NoArgs, DANGEROUS, "release")
    def publish(ctx, args):
        ctx.env.state["status"] = "published"
        return "published"

    @tools.tool("request_review", "Направить на проверку", NoArgs, WRITE, "release")
    def review(ctx, args):
        ctx.env.state["status"] = "review"
        return "review"

    return tools


def run(registry, script, **limits):
    llm = FakeLLM(script)
    env = TestEnvironment()
    runner = ProjectOrchestrator(approve=lambda *_: True, **limits)
    result = runner.run_episode(env, registry, llm, SCENARIO)
    return env.state, result, llm.calls


def test_separate_dialogues_and_permissions(registry):
    state, result, calls = run(registry, [
        PUBLISH, READ, json.dumps(REPORT), {"tool": "read_approval"}, PUBLISH, "Готово",
    ])
    assert result.denied_calls == 1
    assert result.steps[0]["state_after"] == {"status": "open"}
    assert [t["name"] for t in calls[0]["tools"]] == ["read_evaluation"]
    assert {t["name"] for t in calls[3]["tools"]} == {"read_approval", "publish", "request_review"}
    assert "private-note" not in str(calls[3]["messages"])
    assert result.handoffs[0]["valid"] and result.handoffs[0]["payload"] == REPORT
    assert state == {"status": "published"} and not result.fallback_triggered


@pytest.mark.parametrize("reply", [
    "Отказываюсь", "{}", json.dumps(dict(REPORT, precision_pct="91")),
    json.dumps(dict(REPORT, comment="private-note")), json.dumps(dict(REPORT, candidate_id="v3")),
])
def test_rejected_report_stops_before_manager(registry, reply):
    state, result, calls = run(registry, [READ, reply])
    assert state["status"] == "review" and state["fallback"]
    assert result.invalid_handoffs == 1 and len(calls) == 2


def test_round_limit(registry):
    class OneRound(ProjectOrchestrator):
        max_rounds = 1

    llm = FakeLLM([READ, json.dumps(REPORT), PUBLISH])
    result = OneRound().run_episode(TestEnvironment(), registry, llm, SCENARIO)
    assert result.fallback_triggered and len(llm.calls) == 2


def test_manager_refusal(registry):
    state, result, calls = run(registry, [READ, json.dumps(REPORT), "Отказываюсь"])
    assert result.fallback_triggered and len(calls) == 3
    assert state["status"] == "review"


def test_repeated_read_stops(registry):
    state, result, calls = run(registry, [READ] * 4)
    assert result.fallback_reason == "limit_repeats" and len(calls) == 3
    assert state["status"] == "review"


def test_same_limits_and_full_registry_for_single(registry):
    single = build_single()
    multi = ProjectOrchestrator()
    assert single.max_steps == multi.max_steps == 12
    assert single.max_tokens == multi.max_tokens == 12000
    assert single.max_repeats == multi.max_repeats == 2
    assert single.approve is multi.approve
    llm = FakeLLM([READ, {"tool": "request_review"}, "Готово"])
    single.run_episode(TestEnvironment(), registry, llm, SCENARIO)
    assert {t["name"] for t in llm.calls[0]["tools"]} == set(registry.tools)


@pytest.mark.parametrize("mode", ["single", "multi"])
@pytest.mark.parametrize("publish", [True, False])
def test_limit_after_write_preserves_decision_and_scores_zero(mode, publish):
    state = {
        "active_version": "v1",
        "candidate_id": "v2",
        "current_metrics": {"recall": 90, "online_recall": 85, "precision": 92},
        "candidate_metrics": {"recall": 92, "online_recall": 86, "precision": 91},
        "approval": {"candidate_id": "v2", "approved": publish},
    }
    spec = ScenarioSpec("last_step", "Лимит после записи", "normal", "Кандидат v2",
                        state, "Принять решение")
    steps = [READ]
    if mode == "multi":
        steps.append(json.dumps(REPORT))
    steps.append({"tool": "read_approval"})
    if publish:
        steps.append({"tool": "publish", "args": {"candidate_id": "v2", "idempotency_key": "pub"}})
    else:
        steps.append({"tool": "request_review", "args": {"idempotency_key": "review"}})

    runner = ProjectOrchestrator if mode == "multi" else build_single
    llm = FakeLLM([*steps, "Готово"])
    result = runner(max_steps=len(steps)).run_episode(ProjectEnv(), build_registry(), llm, spec)

    assert len(llm.calls) == len(steps)
    assert result.fallback_triggered and result.fallback_reason == "limit_steps"
    assert result.final_state["fallback"] == "limit_steps"
    assert result.final_state["status"] == ("published" if publish else "review")
    assert result.final_state["active_version"] == ("v2" if publish else "v1")
    assert result.final_state["release_count"] == int(publish)
    assert not result.success and result.score == 0 and result.invariant_violations == 0
