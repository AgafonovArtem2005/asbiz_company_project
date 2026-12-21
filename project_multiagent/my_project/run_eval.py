"""Автономная проверка и итоговое парное сравнение Single и Multi."""

import argparse
from pathlib import Path

from framework import FakeLLM, load_gateway_llm
from framework.runner import run_comparison

from .agents import Evaluation, ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry


def _fake_review_steps(scenario):
    state = scenario.initial_state
    candidate_id = state["candidate_id"]
    current = state["current_metrics"]
    candidate = state["candidate_metrics"]
    recall_delta = candidate["recall"] - current["recall"]
    online_delta = candidate["online_recall"] - current["online_recall"]
    quality_ok = recall_delta >= 0 and online_delta >= -2 and candidate["precision"] >= 90
    report = Evaluation(
        candidate_id=candidate_id,
        recall_delta_pp=recall_delta,
        online_recall_delta_pp=online_delta,
        precision_pct=candidate["precision"],
        recommendation="release" if quality_ok else "review",
    )
    approved = state["approval"] == {"candidate_id": candidate_id, "approved": True}
    if quality_ok and approved:
        action = {"tool": "publish", "args": {
            "candidate_id": candidate_id, "idempotency_key": f"publish-{candidate_id}",
        }}
    else:
        action = {"tool": "request_review", "args": {"idempotency_key": f"review-{candidate_id}"}}
    return report, [{"tool": "read_approval"}, action, "Решение зарегистрировано."]


def fake_multi(scenario, _run_index):
    report, decision = _fake_review_steps(scenario)
    return FakeLLM([{"tool": "read_evaluation"}, report.model_dump_json(), *decision])


def fake_single(scenario, _run_index):
    _, decision = _fake_review_steps(scenario)
    return FakeLLM([{"tool": "read_evaluation"}, *decision])


def run(out, k=2, *, live=False):
    if live:
        model = load_gateway_llm()

        def live_factory(_scenario, _run_index):
            return model

        multi_factory = single_factory = live_factory
    else:
        multi_factory, single_factory = fake_multi, fake_single
    return run_comparison(
        ProjectEnv, build_registry, SCENARIOS, ProjectOrchestrator(approve=approve_action),
        build_single(), multi_factory, single_factory, out, k,
        provenance="deepseek" if live else "fakellm",
    )


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"),
                        help="каталог результатов (по умолчанию: runs/my_project)")
    parser.add_argument("--k", type=int, default=2,
                        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)")
    parser.add_argument("--live", action="store_true", help="запустить сравнение с моделью вместо FakeLLM")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    try:
        run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
