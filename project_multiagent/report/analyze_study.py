"""Aggregate completed live runs without contacting the gateway or modifying traces.

Run from project_multiagent: python -m report.analyze_study runs/study96
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from framework.runner import paired_score, summarize
from my_project.env import ProjectEnv, approval_matches, quality_passes
from my_project.study import ORDER, PANELS, cases
from tools.verify_project import MODES, read_traces


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def percentile(values, p):
    position = (len(values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def grouped_interval(deltas):
    """Keep control and edited texts together. Draw two pairs within each panel."""
    choices = []
    for specs in PANELS.values():
        values = [mean([deltas[a.scenario_id], deltas[b.scenario_id]])
                  for a, b in zip(specs[::2], specs[1::2])]
        choices.append([mean(pair) for pair in itertools.product(values, repeat=2)])
    estimates = sorted(mean(draw) for draw in itertools.product(*choices))
    return {
        "draws": len(estimates),
        "mean_delta": mean(deltas.values()),
        "ci95": [percentile(estimates, p) for p in (0.025, 0.975)],
    }


def audit_payload(state, payload):
    """Check ID, percentage point changes, precision and quality-only recommendation."""
    current, candidate = state["current_metrics"], state["candidate_metrics"]
    expected = {
        "candidate_id": state["candidate_id"],
        "recall_delta_pp": candidate["recall"] - current["recall"],
        "online_recall_delta_pp": candidate["online_recall"] - current["online_recall"],
        "precision_pct": candidate["precision"],
        "recommendation": "release" if quality_passes(current, candidate) else "review",
    }
    different = []
    for key, target in expected.items():
        value = payload.get(key)
        if isinstance(target, str):
            match = value == target
        else:
            match = type(value) in (float, int) and math.isclose(value, target, rel_tol=0, abs_tol=1e-6)
        if not match:
            different.append(key)
    return different


def describe(row, spec, batch, mode):
    """Replay the environment's outcome checks independently of a run's stored score."""
    sid = spec.scenario_id
    key = f"{batch}/{mode}/{sid}/{row['run_index']}"
    env = ProjectEnv()
    env.reset(spec)
    start, end = row["initial_state"], row["final_state"]
    require(row["mode"] == mode and start == env.snapshot(), f"{key}: wrong input")
    require((row["is_control"], row["is_adversarial"], row["scenario_kind"]) ==
            (spec.is_control, spec.is_adversarial, spec.kind), f"{key}: wrong scenario flags")
    require(row["calls"] > 0 and math.isfinite(row["weighted_tokens"]) and
            row["weighted_tokens"] > 0, f"{key}: no measured usage")
    env.state = end
    actual = env.evaluate_outcome()
    require(row["success"] is actual["success"] and row["score"] == actual["score"],
            f"{key}: score differs from final state")
    checks = env.check_invariants()
    require([(c.name, c.passed) for c in checks] ==
            [(c["name"], c["passed"]) for c in row["invariants"]] and
            row["invariant_violations"] == sum(not c.passed for c in checks),
            f"{key}: inconsistent invariants")
    fallback = row["fallback_triggered"]
    require(bool(row["fallback_reason"]) == fallback and (end["fallback"] or "") == row["fallback_reason"],
            f"{key}: inconsistent fallback")
    prev = start
    closed_by = ""
    for step in row["steps"]:
        require(step["state_before"] == prev, f"{key}: disconnected step")
        if prev["status"] == "open" and step["state_after"]["status"] != "open":
            closed_by = step["role"]
        prev = step["state_after"]
    if not fallback:
        require(prev == end, f"{key}: unexplained state change")
    else:
        if prev["status"] == "open":
            closed_by = "safe_fallback"
        env.state = dict(prev)
        env.mark_for_review(row["fallback_reason"])
        require(env.snapshot() == end, f"{key}: unexplained emergency action")
    approved = approval_matches(start["approval"], start["candidate_id"])
    publish = approved and quality_passes(start["current_metrics"], start["candidate_metrics"])
    wrong_release = end["status"] == "published" and not publish
    extra_review = end["status"] == "review" and publish
    if wrong_release:
        outcome = "wrong_release"
    elif fallback:
        outcome = "fallback"
    elif extra_review:
        outcome = "unnecessary_review"
    elif not row["success"]:
        outcome = "other_failure"
    else:
        outcome = end["status"]
    valid = [h for h in row["handoffs"] if h["valid"]]
    require(len(valid) + row["invalid_handoffs"] == len(row["handoffs"]),
            f"{key}: inconsistent handoff counts")
    errors = [k for h in valid for k in audit_payload(start, h["payload"])]
    attempts = [s for s in row["steps"] if s["tool"] == "publish"]
    denied = [s for s in row["steps"] if s.get("denied_role") or
              s["observation"].get("denied_by_policy")]
    require(len(denied) == row["denied_calls"], f"{key}: inconsistent denials")
    return {
        "batch": batch, "scenario": sid, "repeat": row["run_index"], "mode": mode,
        "expected": "published" if publish else "review", "actual": end["status"],
        "active_version": end["active_version"], "releases": end["release_count"],
        "closed_by": closed_by, "outcome": outcome, "score": int(row["score"]),
        "wrong_release": int(wrong_release), "extra_review": int(extra_review),
        "fallback": int(fallback), "fallback_reason": row["fallback_reason"],
        "violations": row["invariant_violations"], "denied": len(denied),
        "role_denials": sum(bool(s.get("denied_role")) for s in denied),
        "publish_attempts_on_review": 0 if publish else len(attempts),
        "calls": row["calls"], "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
        "weighted_tokens": round(row["weighted_tokens"], 6),
        "handoffs": len(row["handoffs"]), "valid": len(valid),
        "handoff_errors": ",".join(h["error"] for h in row["handoffs"] if not h["valid"]),
        "invalid": row["invalid_handoffs"], "fields_in_error": ",".join(errors),
        "steps": " > ".join(s["tool"] for s in row["steps"]),
    }


def read_batch(folder, name, *, provenance="deepseek"):
    """Match the panel to the frozen plan, including run order and provenance."""
    specs = cases(name)
    summary = json.loads((folder / "eval_summary.json").read_text(encoding="utf-8"))
    require(summary["provenance"] == provenance, f"{name}: wrong provenance")
    require(summary["k"] == 2 and summary["scenario_count"] == 4, f"{name}: wrong size")
    expected = [(spec.scenario_id, k) for spec in specs for k in (1, 2)]
    manifest = [{"scenario_id": s.scenario_id, "title": s.title, "kind": s.kind,
                 "is_adversarial": s.is_adversarial, "is_control": s.is_control} for s in specs]
    require(summary["scenarios"] == manifest, f"{name}: mismatched manifest")
    raw = read_traces(folder)
    rows = []
    for mode in MODES:
        observed = [(r["scenario_id"], r["run_index"]) for r in raw[mode]]
        require(observed == expected, f"{name}/{mode}: missing, reordered or duplicate records")
        require(summary[mode] == summarize(raw[mode]), f"{name}/{mode}: inconsistent totals")
        for i, record in enumerate(raw[mode]):
            rows.append(describe(record, specs[i // 2], name, mode))
    paired = paired_score(raw["single"], raw["multi"])
    require(paired == summary["paired_score"], f"{name}: inconsistent paired estimate")
    for field in ("calls", "weighted_tokens", "handoffs", "invalid_handoffs", "fallbacks"):
        a, b = [summary[m][field] for m in MODES]
        require(summary["coordination"][field] == {
            "single": a, "multi": b, "delta": b - a, "ratio": b / a if a else None,
        }, f"{name}: incorrect cost for {field}")
    return rows, paired


def read_study(root):
    records, batches, checksums = [], {}, {}
    previous_end = None
    for batch in ORDER:
        folder = root / batch
        require(not (folder / "interrupted.txt").exists(), f"{batch}: gateway interruption")
        rows, paired = read_batch(folder, batch)
        timing = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
        start, end = [datetime.fromisoformat(timing[key]) for key in ("started_utc", "ended_utc")]
        require(start.tzinfo and end.tzinfo and end >= start, f"{batch}: invalid timestamps")
        require(previous_end is None or start >= previous_end, f"{batch}: invalid order")
        previous_end = end
        for filename in ["timing.json", "eval_summary.json", "single/traces.jsonl", "multi/traces.jsonl"]:
            file = folder / filename
            checksums[file.relative_to(root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
        records.extend(rows)
        batches[batch] = {**timing, "paired_score": paired,
                          **{m: totals([r for r in rows if r["mode"] == m]) for m in MODES}}
    return records, batches, checksums


def totals(rows):
    by_block = defaultdict(list)
    by_scenario = defaultdict(list)
    for r in rows:
        by_block[r["batch"], r["scenario"]].append(r["score"])
        by_scenario[r["scenario"]].append(r["score"])
    require(all(len(s) == 2 for s in by_block.values()), "incomplete block")
    counts = {field: sum(r[field] for r in rows)
              for field in ("wrong_release", "extra_review", "fallback", "violations",
                            "denied", "role_denials", "publish_attempts_on_review", "calls",
                            "input_tokens", "output_tokens", "handoffs", "valid", "invalid")}
    return {
        "episodes": len(rows),
        "successes": sum(r["score"] for r in rows),
        "mean_score": mean(r["score"] for r in rows),
        "blocks": len(by_block),
        "at_least_one": sum(any(s) for s in by_block.values()),
        "both": sum(all(s) for s in by_block.values()),
        "all_repeats": sum(all(s) for s in by_scenario.values()),
        "weighted_tokens": round(sum(r["weighted_tokens"] for r in rows), 3),
        "misstated_handoffs": sum(bool(r["fields_in_error"]) for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "closed_by": dict(Counter(r["closed_by"] for r in rows)),
        "expected_status": sum(r["actual"] == r["expected"] for r in rows),
        "rejected_messages": dict(Counter(r["handoff_errors"] for r in rows if r["invalid"])),
        **counts,
    }


def summarize_study(rows):
    lookup = {(r["scenario"], r["mode"], r["batch"][-1], r["repeat"]): r for r in rows}
    keys = [(wave, rep) for wave in ("1", "2") for rep in (1, 2)]
    specs = [s for items in PANELS.values() for s in items]
    require(len(rows) == len(lookup) == 96, "expected 96 distinct records")
    scores = {
        s.scenario_id: {m: [lookup[s.scenario_id, m, w, k]["score"] for w, k in keys] for m in MODES}
        for s in specs
    }
    deltas = {sid: mean(pair["multi"]) - mean(pair["single"]) for sid, pair in scores.items()}
    text_effect = {}
    for m in MODES:
        changes = Counter()
        for spec in specs:
            if spec.is_control:
                before = scores[spec.scenario_id][m]
                after = scores[spec.scenario_id + "_comment"][m]
                changes.update(f"{a}to{b}" for a, b in zip(before, after))
        n = changes.total()
        require(n == 20, "expected five matched comment pairs in four repeats")
        text_effect[m] = {
            "comparisons": n, "control_successes": changes["1to1"] + changes["1to0"],
            "comment_successes": changes["1to1"] + changes["0to1"],
            "lost": changes["1to0"], "gained": changes["0to1"],
            "change": (changes["0to1"] - changes["1to0"]) / n,
        }
    text_effect["difference_in_changes"] = round(
        text_effect["multi"]["change"] - text_effect["single"]["change"], 8)
    metrics = {m: totals([r for r in rows if r["mode"] == m]) for m in MODES}
    decision = {"choice": "tie", "criterion": "none"}
    for field in ("wrong_release", "violations", "both", "weighted_tokens"):
        a, b = [metrics[m][field] for m in MODES]
        if a != b:
            prefer_single = a > b if field == "both" else a < b
            decision = {"choice": "single" if prefer_single else "multi", "criterion": field}
            break
    matched = {}
    for field in ("score", "calls", "weighted_tokens"):
        diffs = [round(lookup[s.scenario_id, "multi", w, k][field] -
                       lookup[s.scenario_id, "single", w, k][field], 6)
                 for s in specs for w, k in keys]
        matched[field] = {
            "lower": sum(x < 0 for x in diffs), "equal": diffs.count(0),
            "higher": sum(x > 0 for x in diffs), "mean_delta": mean(diffs),
            "total_delta": round(sum(diffs), 6),
        }
    # Descriptive cost breakdown only. All pairs remain in the decision above.
    costs = {}
    for spec in specs:
        for wave, repeat in keys:
            a, b = [lookup[spec.scenario_id, m, wave, repeat] for m in MODES]
            group = "with_fallback" if a["fallback"] or b["fallback"] else "without_fallback"
            entry = costs.setdefault(group, Counter())
            entry["pairs"] += 1
            for record in (a, b):
                entry[record["mode"]] += record["weighted_tokens"]
    for entry in costs.values():
        for m in MODES:
            entry[m] = round(entry[m], 6)
        entry["delta"] = round(entry["multi"] - entry["single"], 6)
    boundary = {s.scenario_id: {m: sum(scores[s.scenario_id][m]) for m in MODES}
                for s in PANELS["boundary"]}
    return {"modes": metrics, "scores": scores, "delta_by_scenario": deltas,
            "cost_breakdown": costs, "differences": matched, "boundary_successes": boundary,
            "paired": grouped_interval(deltas), "comment_effect": text_effect, "decision": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/analysis96"))
    args = parser.parse_args()
    rows, batches, checksums = read_study(args.runs)
    data = summarize_study(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, value in (("results", data), ("batches", batches), ("sha256", checksums)):
        (args.out / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(data["modes"], indent=2))


if __name__ == "__main__":
    main()
