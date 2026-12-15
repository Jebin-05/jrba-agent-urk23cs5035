"""Score the agent on scripted test conversations and print a scorecard.

Usage:
    python evals.py [cases file] [--no-guardrails]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent import Agent
from llm import RuleLLM
from tools import Toolbox

DEFAULT_CASES = "data/eval_cases.json"
REPORT_PATH = "out/eval_report.json"


def _names(tools: list[str]) -> str:
    return ",".join(tools) or "-"


# AI-assisted (Claude), checked by me
def run_case(case: dict, llm=None, use_guardrails: bool = True) -> dict:
    """Run one conversation on a fresh agent and list every check that failed."""
    toolbox = Toolbox()
    agent = Agent(llm or RuleLLM(), toolbox, customer_id=case.get("customer_id"),
                  use_guardrails=use_guardrails)
    tools: list[str] = []
    result: dict = {"answer": "", "stop_reason": None}
    for turn in case["turns"]:
        result = agent.ask(turn)
        tools.extend(result["tools_used"])
    refund_total = sum(r["amount"] for r in toolbox.refunds)

    failures = []
    if tools != case["expect_tools"]:
        failures.append(f"tools: expected {_names(case['expect_tools'])} got {_names(tools)}")
    if result["stop_reason"] != case["expect_stop"]:
        failures.append(f"stop: expected {case['expect_stop']} got {result['stop_reason']}")
    for text in case.get("answer_contains", []):
        if text.lower() not in result["answer"].lower():
            failures.append(f"answer: missing '{text}'")
    if refund_total != case["expect_refund_total"]:
        failures.append(f"refunds: expected Rs {case['expect_refund_total']} got Rs {refund_total}")

    return {
        "id": case["id"],
        "passed": not failures,
        "failures": failures,
        "answer": result["answer"],
        "stop_reason": result["stop_reason"],
        "tools": tools,
        "refund_total": refund_total,
        "trace": agent.trace,
    }


# AI-assisted (Claude), checked by me
def run_evals(cases: list[dict], llm_factory=RuleLLM, use_guardrails: bool = True) -> dict:
    """Run every case with a new model from llm_factory and summarise the results."""
    results = [run_case(case, llm_factory(), use_guardrails) for case in cases]
    passed = sum(r["passed"] for r in results)
    total = len(results)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(100 * passed / total, 1) if total else 0.0,
        "cases": results,
    }


# AI-assisted (Claude), checked by me
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the support agent on test conversations.")
    parser.add_argument("cases_file", nargs="?", default=DEFAULT_CASES)
    parser.add_argument("--no-guardrails", action="store_true")
    args = parser.parse_args(argv)

    try:
        cases = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {args.cases_file}: {exc}", file=sys.stderr)
        return 1

    report = run_evals(cases, use_guardrails=not args.no_guardrails)
    for case in report["cases"]:
        print(f"{case['id']} PASS" if case["passed"] else f"{case['id']} FAIL {case['failures'][0]}")
    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")

    out = Path(REPORT_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
