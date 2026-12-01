"""
eval.py - run scripted questions with known answers through the agent.

Run:
    python eval.py                       # prompt v1, each question once
    python eval.py --prompt v2 --repeat 3
    python eval.py --model openai/gpt-4o --quiet

Each question runs in a brand-new sandbox with a fresh agent, so no variables,
chat history or file edits leak from one question into the next.
Results are saved to logs/eval_<prompt>_<time>.csv. Read the session log too:
automatic checks are crude (see notes in check()).
"""

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

from agent import DEFAULT_CSV, DEFAULT_MODEL, Agent
from prompts import PROMPTS
from tools import SandboxTools

# Add your own cases once ground_truth.py has given you verified answers.
TEST_CASES = [
    {"id": "dhaka_cost_sum", "type": "number", "expected": 15484022,
     "question": "What is the sum of all the student costs without fees in Dhaka?"},
    {"id": "highest_avg_spending", "type": "text", "expected": "Khulna",
     "question": "What home division has the highest average student spending?"},
    {"id": "lowest_cgpa", "type": "text", "expected": "Sylhet",
     "question": "What home division has the least CGPA?"},
]


def check(case: dict, answer: str) -> bool:
    """Crude automatic check on the FIRST line of the answer only.
    Prompt v2 puts the direct answer on line 1 and supporting tables below;
    searching the whole answer would pass falsely whenever the table lists
    every division. Still skim the actual answers."""
    lines = [l for l in answer.splitlines() if l.strip()
             and not l.startswith("WARNING: stopped")]
    first = lines[0] if lines else ""
    if case["type"] == "number":
        numbers = [float(n.replace(",", ""))
                   for n in re.findall(r"-?\d[\d,]*\.?\d*", first) if n.strip(",")]
        exp = float(case["expected"])
        return any(abs(n - exp) <= max(0.01, abs(exp) * 0.001) for n in numbers)
    return case["expected"].lower() in first.lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="v1", choices=list(PROMPTS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    if PROMPTS[args.prompt] is None:
        sys.exit(f"Prompt {args.prompt} has not been written yet in prompts.py")

    rows = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("logs").mkdir(exist_ok=True)
    session_log = Path("logs") / f"eval_session_{args.prompt}_{stamp}.jsonl"

    for case in TEST_CASES:
        for run in range(1, args.repeat + 1):
            # FIX (eval run 1): the old version cleared the kernel with %reset -f.
            # That also deleted `sys`, which E2B's own display formatter needs, so every
            # cell ending in a bare expression failed with NameError. A brand-new sandbox
            # per case gives real isolation with nothing to clean up.
            sandbox = Sandbox.create(timeout=600)
            try:
                tools = SandboxTools(sandbox)
                tools.upload_csv(args.csv)
                agent = Agent(tools, PROMPTS[args.prompt], model=args.model,
                              verbose=not args.quiet, log_path=str(session_log))
                print(f"\n========== {case['id']} (run {run}) ==========")
                res = agent.run(case["question"])
            finally:
                sandbox.kill()
            ok = check(case, res.answer)
            print(f"\nANSWER: {res.answer}\nEXPECTED: {case['expected']} -> {'PASS' if ok else 'FAIL'}")
            rows.append({"id": case["id"], "run": run, "pass": ok,
                         "stop_reason": res.stop_reason, "steps": res.steps_used,
                         "tool_calls": res.tool_calls,
                         "tokens": res.prompt_tokens + res.completion_tokens,
                         "seconds": res.seconds, "expected": case["expected"],
                         "answer": res.answer.replace("\n", " ")})

    out = Path("logs") / f"eval_{args.prompt}_{stamp}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== SUMMARY ===")
    print(f"{'id':<24}{'run':>4}  {'result':<6}{'stop':<14}{'steps':>5}{'tokens':>8}{'secs':>7}")
    for r in rows:
        print(f"{r['id']:<24}{r['run']:>4}  {'PASS' if r['pass'] else 'FAIL':<6}"
              f"{r['stop_reason']:<14}{r['steps']:>5}{r['tokens']:>8}{r['seconds']:>7}")
    print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} passed | prompt={args.prompt} "
          f"| model={args.model} | saved {out} | session log {session_log}")


if __name__ == "__main__":
    main()
