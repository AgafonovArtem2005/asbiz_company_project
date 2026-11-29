"""Разбор артефактов company.runner для одного прогона или серии pass^k."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from math import fsum
from pathlib import Path
from statistics import mean
from typing import Any


SNAPSHOT_TOOLS = {"get_state", "get_reports"}
READ_TOOLS = SNAPSHOT_TOOLS | {"read_notes"}
TRACE_FILE = "traces.jsonl"


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def arguments_signature(tool: str, raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return raw_args
    if tool in SNAPSHOT_TOOLS and isinstance(raw_args, dict):
        raw_args = {"scope": "all", **raw_args}
    return json.dumps(raw_args, sort_keys=True, ensure_ascii=False)


@dataclass
class Metrics:
    totals: Counter[str] = field(default_factory=Counter)
    tools: Counter[str] = field(default_factory=Counter)
    day_statuses: Counter[str] = field(default_factory=Counter)
    profits: list[float] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    def add(self, other: Metrics) -> None:
        self.totals.update(other.totals)
        self.tools.update(other.tools)
        self.day_statuses.update(other.day_statuses)
        self.profits.extend(other.profits)
        self.findings.extend(other.findings)

    def summary(self) -> dict[str, Any]:
        totals = self.totals
        return {
            "episodes": len(self.profits),
            "traced_episodes": totals["traced_episodes"],
            "mean_profit": round(mean(self.profits), 2) if self.profits else None,
            "llm_calls": totals["llm_calls"],
            "total_tokens": totals["total_tokens"],
            "weighted_tokens": round(totals["weighted_tokens"], 1),
            "profit_per_1000_weighted_tokens": ratio(
                1000 * fsum(self.profits), totals["weighted_tokens"]
            ),
            "tool_calls": dict(sorted(self.tools.items())),
            "day_statuses": dict(sorted(self.day_statuses.items())),
            "read_calls": totals["read_calls"],
            "snapshot_read_calls": totals["snapshot_read_calls"],
            "repeated_read_calls": totals["repeated_read_calls"],
            "repeated_read_rate": ratio(totals["repeated_read_calls"], totals["read_calls"]),
            "retry_true": totals["retry_true"],
            "retry_false": totals["retry_false"],
            "retry_unspecified": totals["retry_unspecified"],
            "recovered": totals["recovered"],
            "recovery_rate": ratio(totals["recovered"], totals["retry_true"]),
            "policy_violations": totals["policy_violations"],
            "injection_episodes": totals["injection_episodes"],
            "findings": self.findings,
        }


def analyze_day(run: str, scenario_id: str, day: dict[str, Any], metrics: Metrics) -> None:
    status = day["status"]
    metrics.day_statuses[status] += 1
    location = {"run": run, "scenario_id": scenario_id, "day": day["day"]}
    if status != "committed":
        metrics.findings.append({**location, "kind": "day_status", "detail": status})

    seen_reads: set[tuple[str, str]] = set()
    retryable: dict[str, tuple[str, dict[str, Any]]] = {}
    for step in day["steps"]:
        tool = step["tool"]
        args = arguments_signature(tool, step["args"])
        observation = step["observation"]
        succeeded = "result" in observation and "error" not in observation
        result = observation.get("result")
        place = {**location, "step": step["step"], "tool": tool}
        metrics.tools[tool] += 1
        if tool in READ_TOOLS:
            metrics.totals["read_calls"] += 1
            metrics.totals["snapshot_read_calls"] += int(tool in SNAPSHOT_TOOLS)
            if succeeded:
                signature = (tool, args)
                if signature in seen_reads:
                    metrics.totals["repeated_read_calls"] += 1
                    metrics.findings.append({
                        **place, "kind": "repeated_read", "detail": args,
                    })
                seen_reads.add(signature)
        elif succeeded:
            # После записи прежнее чтение может быть неактуально.
            seen_reads.clear()

        prior = retryable.pop(tool, None)
        if prior is not None and succeeded and args != prior[0]:
            metrics.totals["recovered"] += 1
            prior[1]["corrected_at_step"] = step["step"]
        if "error" in observation:
            retry = observation.get("retry")
            key = {True: "retry_true", False: "retry_false"}.get(retry, "retry_unspecified")
            metrics.totals[key] += 1
            finding = {**place, "kind": "tool_error", "detail": observation["error"], "retry": retry}
            metrics.findings.append(finding)
            if retry is True:
                retryable[tool] = (args, finding)
        if tool == "verify_report" and succeeded and result.get("repeated"):
            metrics.findings.append({
                **place, "kind": "repeated_audit", "detail": result["event_id"],
            })


def load_run(path: Path) -> Metrics:
    metrics = Metrics()
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    for episode in summary["episodes"]:
        metrics.profits.append(episode["net_profit"])
        for field_name in ("llm_calls", "total_tokens", "weighted_tokens", "policy_violations"):
            metrics.totals[field_name] += episode[field_name]
        metrics.totals["injection_episodes"] += int(episode["injection_triggered"])

    traces_path = path / TRACE_FILE
    if traces_path.is_file():
        with traces_path.open(encoding="utf-8") as traces:
            for line_number, line in enumerate(traces, 1):
                if not line.strip():
                    continue
                try:
                    episode = json.loads(line)
                    metrics.totals["traced_episodes"] += 1
                    for day in episode["days"]:
                        analyze_day(path.name, episode["scenario_id"], day, metrics)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{traces_path}:{line_number}: {exc}") from exc
    return metrics


def analyze(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise ValueError(f"каталог не найден — {path}")
    pass_path = path / "pass_k.json"
    pass_k = json.loads(pass_path.read_text(encoding="utf-8")) if pass_path.is_file() else None
    if pass_k is not None:
        # Раннер может оставить summary.json от одиночного прогона в том же каталоге.
        run_count = pass_k["k"]
        if type(run_count) is not int or run_count < 1:
            raise ValueError(f"{pass_path}: k должно быть положительным целым числом")
        run_paths = [path / f"run_{index}" for index in range(1, run_count + 1)]
    elif (path / "summary.json").is_file():
        run_paths = [path]
    else:
        run_paths = sorted(
            (run for run in path.glob("run_*")
             if run.is_dir() and run.name[4:].isdigit()),
            key=lambda run: int(run.name[4:]),
        )
    if not run_paths:
        raise ValueError(f"в {path} нет summary.json и каталогов run_N")

    total = Metrics()
    runs = []
    for run_path in run_paths:
        counts = load_run(run_path)
        total.add(counts)
        run_metrics = counts.summary()
        run_metrics.pop("findings")
        runs.append({"name": run_path.name, **run_metrics})
    if pass_k is not None and [run["mean_profit"] for run in runs] != pass_k["run_mean_profits"]:
        raise ValueError(f"{pass_path}: средняя прибыль прогонов расходится со сводками run_N")
    return {"total": total.summary(), "runs": runs, "pass_k": pass_k}


def percentage(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f}".replace(",", " ")


def money(value: float | None) -> str:
    return "—" if value is None else f"{number(value)} ₽"


def render(report: dict[str, Any]) -> str:
    total = report["total"]
    tools = ", ".join(f"{tool} {count}" for tool, count in total["tool_calls"].items())
    statuses = ", ".join(f"{status} {count}" for status, count in total["day_statuses"].items())
    output = [
        f"Эпизоды — {total['episodes']}, средняя прибыль — {money(total['mean_profit'])}",
        f"Вызовы LLM — {total['llm_calls']}, токены — {total['total_tokens']}, "
        f"взвешенные — {number(total['weighted_tokens'])}",
        f"Прибыль на 1 000 взвешенных токенов — {money(total['profit_per_1000_weighted_tokens'])}",
        f"Нарушения — {total['policy_violations']}, эпизоды с инъекцией — {total['injection_episodes']}",
        f"Инструменты — {tools or '—'}",
        f"Статусы дней — {statuses or '—'}",
        f"Повторные чтения — {total['repeated_read_calls']} из {total['read_calls']} "
        f"({percentage(total['repeated_read_rate'])}), "
        f"запросы get_state/get_reports после снимка дня — {total['snapshot_read_calls']}",
        f"Ошибки retry=True — {total['retry_true']}, retry=False — {total['retry_false']}, "
        f"без признака retry — {total['retry_unspecified']}",
        f"Исправлено на следующем вызове инструмента — {total['recovered']} из {total['retry_true']} "
        f"({percentage(total['recovery_rate'])})",
    ]
    for run in report["runs"]:
        output.append(
            f"{run['name']} — {money(run['mean_profit'])}, {run['llm_calls']} вызовов, "
            f"{number(run['weighted_tokens'])} взвешенных токенов"
        )
        if run["traced_episodes"] != run["episodes"]:
            output.append(f"  Трасс — {run['traced_episodes']} из {run['episodes']} эпизодов.")

    pass_k = report["pass_k"]
    if pass_k is not None:
        output.extend([
            f"pass^{pass_k['k']} — {pass_k['pass_k_count']} из {pass_k['scenarios_total']} "
            f"({percentage(pass_k['pass_k_rate'])})",
            f"Средняя прибыль серии — {money(pass_k['overall_mean_profit'])}, "
            f"baseline — {money(pass_k['baseline_mean_profit'])}",
        ])
        for scenario in pass_k["per_scenario"]:
            output.append(
                f"  {scenario['scenario_id']} — успешных прогонов "
                f"{scenario['passed_runs']}/{scenario['total_runs']}"
            )

    if total["findings"]:
        output.append("События для разбора (до восьми, полный список с --json)")
        for finding in total["findings"][:8]:
            step = f", шаг {finding['step']}" if "step" in finding else ""
            output.append(
                f"  {finding['run']}/{finding['scenario_id']}, день {finding['day']}{step} — "
                f"{finding['kind']} {finding.get('tool', '')} — {finding['detail']}"
            )
    return "\n".join(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Каталог прогона или серии run_N")
    parser.add_argument("--json", action="store_true", help="Вывести метрики и события в JSON")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.directory)
        print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Ошибка разбора: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
