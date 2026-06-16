"""
LLM-as-judge eval framework for the earnings call analyzer.

Each test case runs a question through the agentic workflow, then a judge
Claude call scores the answer on a 1-5 rubric. Results are printed as a
summary table and saved to checkpoint.
"""

import os
import sys
import json
import argparse
import anthropic
from datetime import datetime, timezone
from dotenv import load_dotenv
import mcp_server
from workflow import run_analysis, PRICING, calculate_cost

sys.stdout.reconfigure(encoding="utf-8")

CHECKPOINT_FILE = os.path.join(os.path.dirname(__file__), "eval_checkpoint.json")

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

SHARED_RUBRIC = (
    "Evaluate synthesis quality on a 1-5 scale.\n"
    "Score 5: covers 4+ named companies with verbatim or near-verbatim quotes attributed to "
    "a specific speaker, company, and quarter; identifies patterns that span multiple companies "
    "(not just a per-company list); contains no fabricated details — every claim is traceable "
    "to a real transcript; ends with an actionable insight a PM or investor could use.\n"
    "Score 4: covers 4+ companies with specific evidence and cross-company patterns, but "
    "relies on paraphrase rather than verbatim quotes for most claims, or is missing one of "
    "the Score 5 criteria.\n"
    "Score 3: covers 2-3 companies with specific evidence; makes at least one cross-company "
    "observation; mostly accurate with no major fabrications.\n"
    "Score 2: covers only one company in depth, or makes generalizations without company-specific "
    "evidence, or includes 1-2 claims that appear fabricated.\n"
    "Score 1: gives a vague or generic answer that could apply to any industry; or includes "
    "multiple fabricated details not traceable to any transcript."
)

TARGETED_RUBRIC = (
    "Evaluate single-company depth on a 1-5 scale.\n"
    "Score 5: answers the specific question with verbatim quotes from the correct company and "
    "quarter, attributed to the right speaker; includes specific numbers, product names, or "
    "customer examples; no fabricated details.\n"
    "Score 4: correct company and quarter, specific evidence, but relies on paraphrase rather "
    "than verbatim quotes, or is missing minor detail.\n"
    "Score 3: correct company and quarter, some specific detail, but thin on evidence or missing "
    "the most relevant part of the answer.\n"
    "Score 2: answers about the wrong quarter, or mixes up companies, or gives mostly generic "
    "information rather than transcript-specific detail.\n"
    "Score 1: fabricated, vague, or completely off-topic."
)

MULTI_SECTION_RUBRIC = (
    "Evaluate cross-signal synthesis on a 1-5 scale.\n"
    "Score 5: draws on at least two distinct types of evidence (e.g. financial metrics AND "
    "customer behavior signals AND deal cycle data); covers 4+ companies; makes a specific "
    "comparative judgment (not just 'some are up, some are down'); all claims verbatim or "
    "near-verbatim from transcripts; ends with a clear directional conclusion.\n"
    "Score 4: two types of evidence, 3+ companies, comparative judgment, but some claims are "
    "paraphrase or one signal type dominates.\n"
    "Score 3: one primary signal type, 2-3 companies, some comparison.\n"
    "Score 2: mostly descriptive with little comparison across companies or signal types.\n"
    "Score 1: vague, fabricated, or single-company answer."
)

TEST_CASES = [
    {
        "id": "TC1",
        "name": "CEO themes",
        "question": (
            "What themes came up most often across CEO prepared remarks in these transcripts? "
            "Look across all companies and identify what leadership is collectively focused on."
        ),
        "criteria": SHARED_RUBRIC,
    },
    {
        "id": "TC2",
        "name": "Customer spending pressure",
        "question": (
            "Which companies mentioned budget scrutiny, longer deal cycles, or customers pushing "
            "back on spending? What did executives say about it and how are they responding?"
        ),
        "criteria": SHARED_RUBRIC,
    },
    {
        "id": "TC3",
        "name": "AI business impact",
        "question": (
            "What are companies saying about how AI is affecting their business — on deals, "
            "customer behavior, products, or competition? Synthesize across all companies."
        ),
        "criteria": SHARED_RUBRIC,
    },
    {
        "id": "TC4",
        "name": "Guidance direction",
        "question": (
            "Which companies raised or cut their full-year guidance and what reasons did "
            "executives give? What does the overall picture suggest about market confidence?"
        ),
        "criteria": SHARED_RUBRIC,
    },
    {
        "id": "TC5",
        "name": "Pricing and GTM shifts",
        "question": (
            "What pricing changes or go-to-market shifts did any company discuss, and how did "
            "executives justify them? Are there common patterns across companies?"
        ),
        "criteria": SHARED_RUBRIC,
    },
    {
        "id": "TC6",
        "name": "Targeted single-company depth",
        "question": (
            "What specific customer wins, product milestones, or growth metrics did Datadog "
            "highlight in their most recent quarter? Be specific about numbers and product names."
        ),
        "criteria": TARGETED_RUBRIC,
    },
    {
        "id": "TC7",
        "name": "Multi-signal macro read",
        "question": (
            "Is the enterprise software market in expansion or contraction right now? "
            "Use both financial signals (revenue growth, guidance) and customer behavior signals "
            "(deal cycles, budget scrutiny, expansion rates) to make a specific directional judgment."
        ),
        "criteria": MULTI_SECTION_RUBRIC,
    },
]


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are a strict evaluator of AI-generated research outputs. "
    "You score answers on a 1-5 integer scale based on the provided rubric. "
    "Be rigorous: only award a 5 if the answer fully satisfies every criterion listed. "
    "Return your response as JSON with keys: score (integer 1-5), "
    "rationale (2-3 sentences explaining the score), "
    "and key_gap (the single most important thing the answer missed, or 'none' if score is 5)."
)


def judge_answer(question: str, answer: str, criteria: str) -> tuple:
    """Returns (verdict_dict, input_tokens, output_tokens)."""
    prompt = (
        f"QUESTION ASKED:\n{question}\n\n"
        f"ANSWER TO EVALUATE:\n{answer}\n\n"
        f"SCORING RUBRIC:\n{criteria}\n\n"
        "Return JSON only. No markdown fences."
    )
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        verdict = {"score": 0, "rationale": f"Judge parse error: {raw[:200]}", "key_gap": "parse failure"}
    return verdict, response.usage.input_tokens, response.usage.output_tokens


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(checkpoint: dict) -> None:
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)


def run_evals(verbose: bool = True, reset: bool = False, model: str = "claude-sonnet-4-6", only_tc: str = None, hybrid: bool = False) -> None:
    if reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print("Checkpoint cleared.\n")

    checkpoint = load_checkpoint()
    results = []
    total_cost = 0.0

    for tc in TEST_CASES:
        if only_tc and tc["id"] != only_tc:
            continue
        if tc["id"] in checkpoint:
            cached = checkpoint[tc["id"]]
            cost_str = f"${cached.get('cost_usd', 0):.4f}" if cached.get("cost_usd") else "n/a"
            print(f"\nSKIP {tc['id']} (already complete — score {cached['score']}/5, cost {cost_str})")
            results.append(cached)
            total_cost += cached.get("cost_usd", 0)
            continue

        print(f"\n{'='*60}")
        print(f"Running {tc['id']}: {tc['name']}")
        print(f"{'='*60}")

        workflow_result = run_analysis(tc["question"], verbose=verbose, model=model, hybrid=hybrid)
        answer = workflow_result["answer"]
        workflow_cost = workflow_result["cost_usd"]

        if verbose:
            print(f"\n--- Answer (first 800 chars) ---")
            print(f"{answer[:800]}{'...' if len(answer) > 800 else ''}")

        print(f"\nJudging...")
        verdict, judge_in, judge_out = judge_answer(tc["question"], answer, tc["criteria"])
        judge_cost = calculate_cost(judge_in, judge_out, "claude-sonnet-4-6")
        tc_cost = workflow_cost + judge_cost

        result = {
            "id": tc["id"],
            "name": tc["name"],
            "question": tc["question"],
            "answer": answer,
            "score": verdict.get("score", 0),
            "rationale": verdict.get("rationale", ""),
            "key_gap": verdict.get("key_gap", ""),
            "model": model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cost_usd": tc_cost,
            "workflow_tokens": {
                "input": workflow_result["input_tokens"],
                "output": workflow_result["output_tokens"],
            },
        }
        results.append(result)
        checkpoint[tc["id"]] = result
        save_checkpoint(checkpoint)
        total_cost += tc_cost

        print(f"Score: {verdict.get('score')}/5")
        print(f"Rationale: {verdict.get('rationale')}")
        print(f"Key gap: {verdict.get('key_gap')}")
        print(f"Cost this TC: ${tc_cost:.4f}  (workflow ${workflow_cost:.4f} + judge ${judge_cost:.4f})")

    # Summary table
    print(f"\n{'='*60}")
    print(f"EVAL SUMMARY  (model: {model})")
    print(f"{'='*60}")
    print(f"{'ID':<6} {'Score':<7} {'Cost':<10} {'Name':<35} Key Gap")
    print(f"{'-'*6} {'-'*7} {'-'*10} {'-'*35} {'-'*30}")
    total_score = 0
    for r in results:
        total_score += r["score"]
        gap_preview = (r["key_gap"] or "none")[:30]
        cost_str = f"${r.get('cost_usd', 0):.4f}"
        print(f"{r['id']:<6} {r['score']}/5    {cost_str:<10} {r['name']:<35} {gap_preview}")

    avg = total_score / len(results) if results else 0
    print(f"\nOverall: {total_score}/{len(results) * 5} ({avg:.1f}/5.0 average)")
    print(f"Total cost: ${total_cost:.4f}")

    # Backfill question field for cached results that predate question storage
    tc_question_map = {tc["id"]: tc["question"] for tc in TEST_CASES}
    for r in results:
        if not r.get("question"):
            r["question"] = tc_question_map.get(r["id"], "")

    # Write markdown report
    report_path = os.path.join(os.path.dirname(__file__), "eval_report.md")
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Eval Report",
        f"",
        f"**Date:** {run_date}  ",
        f"**Model:** {model}  ",
        f"**Overall:** {total_score}/{len(results) * 5} ({avg:.1f}/5.0)  ",
        f"**Total cost:** ${total_cost:.4f}",
        f"",
        f"## Summary",
        f"",
        f"| TC | Name | Score | Cost | Key Gap |",
        f"|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['name']} | {r['score']}/5 | ${r.get('cost_usd', 0):.4f} | {r.get('key_gap') or 'none'} |"
        )
    lines.append("")
    for r in results:
        lines += [
            f"---",
            f"",
            f"## {r['id']}: {r['name']}",
            f"",
            f"**Score:** {r['score']}/5  ",
            f"**Cost:** ${r.get('cost_usd', 0):.4f}  ",
            f"**Judge rationale:** {r.get('rationale', '')}  ",
            f"**Key gap:** {r.get('key_gap') or 'none'}",
            f"",
            f"**Question:** {r.get('question', '')}",
            f"",
            f"### Answer",
            f"",
            r["answer"],
            f"",
        ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nReport written to eval_report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Clear checkpoint and re-run all test cases")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Model to use for analysis")
    parser.add_argument("--quiet", action="store_true", help="Suppress step-by-step tool call output")
    parser.add_argument("--hybrid", action="store_true", help="Use Haiku for research steps, Sonnet for final synthesis")
    parser.add_argument("--test", action="store_true", help="Use transcripts_test/ (5 fake files) instead of transcripts/")
    parser.add_argument("--tc", default=None, help="Run only this test case ID (e.g. TC1). Clears that TC from checkpoint first.")
    args = parser.parse_args()

    if args.test:
        mcp_server.set_transcripts_dir("transcripts_test")

    # Verification block: show exactly which files will be used BEFORE any API calls.
    _files = sorted(f for f in os.listdir(mcp_server.TRANSCRIPTS_DIR) if f.endswith(".txt"))
    _mode = "TEST MODE (fake transcripts)" if args.test else "PRODUCTION MODE (real transcripts)"
    print(f"\n{'='*56}")
    print(f"  {_mode}")
    print(f"  Directory: {mcp_server.TRANSCRIPTS_DIR}")
    print(f"  Files ({len(_files)}):")
    for _f in _files:
        print(f"    - {_f}")
    print(f"{'='*56}\n")

    if args.tc:
        # Remove just this TC from checkpoint so it re-runs, leave others intact.
        if os.path.exists(CHECKPOINT_FILE):
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                cp = json.load(f)
            if args.tc in cp:
                del cp[args.tc]
                with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
                    json.dump(cp, f, indent=2, ensure_ascii=False)
                print(f"{args.tc} removed from checkpoint — will re-run.\n")

    run_evals(verbose=not args.quiet, reset=args.reset, model=args.model, only_tc=args.tc, hybrid=args.hybrid)
