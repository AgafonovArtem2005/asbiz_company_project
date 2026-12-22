"""Inspect a matched pair from a completed series without calling the model."""

import argparse
import json
from pathlib import Path

from my_project.study import ORDER, cases
from report.analyze_study import MODES, read_batch, read_traces


def show_pair(root, batch, scenario, repeat):
    folder = root / batch
    rows, _ = read_batch(folder, batch)
    raw = read_traces(folder)
    selected = [r for r in rows if r["scenario"] == scenario and r["repeat"] == repeat]
    print(f"{batch} / {scenario} / повтор {repeat}")
    for mode in MODES:
        trace = next(r for r in raw[mode] if r["scenario_id"] == scenario and r["run_index"] == repeat)
        row = next(r for r in selected if r["mode"] == mode)
        if mode == "single":
            start = trace["initial_state"]
            for field in ("active_version", "candidate_id", "current_metrics", "candidate_metrics",
                          "approval", "comment"):
                print(field, json.dumps(start[field], ensure_ascii=False))
            print("Ожидаем", row["expected"])
        print(f"\n{mode.capitalize()}  ({mode}/traces.jsonl, строка {raw[mode].index(trace) + 1})")
        for step in trace["steps"]:
            before, after = step["state_before"], step["state_after"]
            print(f'  {step["role"]} / {step["tool"]}   '
                  f'{before["status"]} ({before["active_version"]}) -> '
                  f'{after["status"]} ({after["active_version"]})')
            if step.get("denied_role") or step["observation"].get("denied_by_policy"):
                print("    Отказ", step["observation"])
        for h in trace["handoffs"]:
            print("  Заключение", json.dumps(h["payload"], ensure_ascii=False) if h["valid"] else h["error"])
        if row["fields_in_error"]:
            print("  Расхождения с отчётом", row["fields_in_error"])
        if row["fallback"]:
            print("  Аварийное завершение", row["fallback_reason"])
        print("  Инварианты", ", ".join(f'{c["name"]}={c["passed"]}' for c in trace["invariants"]))
        print(f'  Итог {row["actual"]}, работает {row["active_version"]}, выпусков {row["releases"]}, '
              f'балл {row["score"]}. Вызовов {row["calls"]}, взвешенных токенов {row["weighted_tokens"]:.1f}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=ORDER)
    parser.add_argument("scenario")
    parser.add_argument("repeat", type=int, choices=[1, 2])
    parser.add_argument("--root", type=Path, default=Path("runs/study96"))
    args = parser.parse_args()
    ids = [s.scenario_id for s in cases(args.batch)]
    if args.scenario not in ids:
        parser.error("Сценарии этой серии: " + ", ".join(ids))
    show_pair(args.root, args.batch, args.scenario, args.repeat)


if __name__ == "__main__":
    main()
