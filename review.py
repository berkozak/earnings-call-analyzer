"""
Print eval results in readable format.
Usage: python review.py
       python review.py TC1        (single test case)
       python review.py --answers  (include full answers)
"""

import os
import sys
import json

sys.stdout.reconfigure(encoding="utf-8")

CHECKPOINT_FILE = os.path.join(os.path.dirname(__file__), "eval_checkpoint.json")

if not os.path.exists(CHECKPOINT_FILE):
    print("No checkpoint file found. Run evals.py first.")
    sys.exit(1)

with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

show_answers = "--answers" in sys.argv
filter_id = next((a for a in sys.argv[1:] if not a.startswith("--")), None)

ids = [filter_id] if filter_id else sorted(data.keys())

for tc_id in ids:
    if tc_id not in data:
        print(f"{tc_id} not found in checkpoint.")
        continue

    r = data[tc_id]
    score = r.get("score", "?")
    bar = "#" * score + "-" * (5 - score) if isinstance(score, int) else "?"
    cost = f"${r['cost_usd']:.4f}" if r.get("cost_usd") else "n/a"
    tokens = r.get("workflow_tokens", {})
    token_str = f"{tokens.get('input', 0):,} in / {tokens.get('output', 0):,} out" if tokens else "n/a"

    print(f"\n{'='*60}")
    print(f"  {tc_id}: {r.get('name', '')}")
    print(f"  Score:     {score}/5  [{bar}]")
    print(f"  Cost:      {cost}  ({token_str})")
    print(f"  Model:     {r.get('model', 'unknown')}")
    print(f"  Timestamp: {r.get('timestamp', 'unknown')}")
    print(f"{'='*60}")
    print(f"\nRATIONALE\n{r.get('rationale', '')}")
    if r.get("key_gap") and r.get("key_gap") != "none":
        print(f"\nKEY GAP\n{r.get('key_gap', '')}")
    if show_answers:
        print(f"\nANSWER\n{r.get('answer', '(not saved)')}")
    print()
