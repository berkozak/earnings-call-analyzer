"""
One-time extraction pipeline.

Reads each transcript and produces a structured intelligence summary
saved to summaries/. Run once; re-run only on new transcripts.

Usage:
    python extract.py --file msft_q3_2026.txt   # single file (for testing)
    python extract.py                             # all transcripts, skip existing
    python extract.py --reset                     # re-extract everything
"""

import os
import sys
import argparse
import anthropic
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "transcripts")
SUMMARIES_DIR = os.path.join(os.path.dirname(__file__), "summaries")

MODEL = "claude-sonnet-4-6"
PRICING = {"input": 3.00, "output": 15.00}


# ---------------------------------------------------------------------------
# Extraction prompt
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = """\
You are a financial analyst extracting structured intelligence from a single \
earnings call transcript.

Your output has two sections: OBSERVED and INTERPRETED.

OBSERVED RULES:
- Every field requires a verbatim evidence quote copied exactly from the transcript
- Do not paraphrase. The quote in the evidence field must be the speaker's exact words
- If a field has no supporting data in the transcript, write: not mentioned
- Always label whether the quote came from prepared remarks or Q&A
- Read the entire transcript before filling in any field — evidence may appear anywhere

INTERPRETED RULES:
- Each field requires 2 or more supporting signals
- Each supporting signal must be either:
  (a) a verbatim quote from the transcript, or
  (b) a structural observation verifiable from the transcript
      (e.g., "AI topics led 5 of 6 prepared remarks themes before any financial
      metrics were discussed")
- Write your reasoning explicitly: the assessment is your conclusion,
  the signals are your evidence chain
- Interpretation and analytical judgment are expected in this section —
  be direct about what the signals mean, not just what they say
- If you cannot find 2+ signals to support an interpretation, write:
  insufficient signals to assess

CRITICAL RULES (apply to both sections):
- Never fabricate quotes, metrics, names, or facts not in the transcript
- Never present a paraphrase as a verbatim quote
- When in doubt between observed and interpreted: if a single quote proves it,
  it is observed; if it requires synthesizing multiple signals, it is interpreted
- Notable absences and narrative shifts are inherently low-confidence —
  flag them as such rather than stating them with false certainty\
"""

EXTRACTION_TEMPLATE = """\
Extract structured intelligence from the transcript below.
Fill in every field. Use "not mentioned" or "insufficient signals to assess"
rather than guessing.

---

## [COMPANY_PLACEHOLDER]
Earnings date:
Transcript coverage:

---

## OBSERVED

### Financials Cited
- Revenue:
  Evidence: "" — [Speaker, section]
- Operating margin:
  Evidence: "" — [Speaker, section]
- Guidance:
  Evidence: "" — [Speaker, section]
- Guidance direction: [raised / maintained / cut / withdrawn / not given]
  Evidence:

### CEO Prepared Remarks — Themes
[All meaningfully distinct themes. No arbitrary cap. No repetition.]
1.
   Evidence: "" — CEO, prepared remarks
2.
   Evidence: "" — CEO, prepared remarks
[continue for all themes]

### AI Signals
- Products/features named:
  Evidence per item: "" — [Speaker]
- Metrics cited: [verbatim numbers only — no paraphrase]
  Evidence: "" — [Speaker]
- Revenue impact: [quantified / qualitative only / not mentioned]
  Evidence:

### Pricing and GTM Changes
-
  Evidence: "" — [Speaker, section]
(If none: not announced)

### Competitor Mentions — Prepared Remarks
- [Competitor name]
  Evidence: "" — [Speaker]
(If none: none named)

### Competitor Mentions — Q&A
- [Competitor name]
  Evidence: "" — [Speaker, in response to: topic]
(If none: none named)

### Capital Allocation Signals
- CapEx:
  Evidence: "" — [Speaker]
- M&A:
  Evidence: "" — [Speaker]
- Buybacks/dividends:
  Evidence: "" — [Speaker]

### Q&A — Data Points Not in Prepared Remarks
-
  Evidence: "" — [Speaker, in response to: topic]

### Verbatim Quotes
[1-3 highest signal-density quotes from anywhere in the transcript]
- "" — [Speaker, section, topic]

---

## INTERPRETED
(2+ supporting signals required per field. Each signal must be verbatim
or a structural observation.)

### CEO Tone and Narrative Framing
Assessment:
Supporting signals:
- "" — [Speaker, section]
- "" — [Speaker, section]
- [structural observation]

### Demand and Customer Sentiment
Assessment:
Supporting signals:
- "" — [Speaker, section]
- "" — [Speaker, section]

### Budget Environment
Assessment: [tight / normalizing / expanding]
Supporting signals:
- "" — [Speaker, section]
- "" — [Speaker, section]

### Deal Cycle Direction
Assessment: [lengthening / stable / accelerating]
Supporting signals:
- "" — [Speaker, section]
- "" — [Speaker, section]

### Competitive Positioning
Assessment: [gaining / holding / losing ground]
Supporting signals:
- "" — [Speaker, section]
- [structural observation]

### Management Confidence Under Q&A Pressure
Assessment: [held / hedged / became defensive]
Supporting signals:
- "" — [Speaker, Q&A]
- [observation about response pattern or deflection]

### Notable Absences
Assessment:
Supporting signals:
- [structural observation]
- [structural observation]
Confidence: [low / medium] — [reason]

### Narrative Shift From Prior Quarter
Assessment: [consistent / shifted / new story]
Supporting signals:
- [observation]
- [observation]
Confidence: [low / medium / not assessable — prior quarter transcript unavailable]

### Overall Market Signal
Assessment: [2-3 sentences on what this transcript suggests about broader
enterprise software market conditions]
Supporting signals:
- "" — [Speaker, section]
- "" — [Speaker, section]
- [structural observation]

---

TRANSCRIPT:
{transcript}
"""


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICING["input"] + output_tokens * PRICING["output"]) / 1_000_000


def summary_path(transcript_filename: str) -> str:
    base = transcript_filename.replace(".txt", "")
    return os.path.join(SUMMARIES_DIR, f"{base}_summary.md")


def extract_transcript(filename: str, content: str, verbose: bool = True) -> tuple:
    """Extract structured summary from one transcript. Returns (summary_text, cost_usd)."""
    company_label = filename.replace(".txt", "").upper()
    user_message = (
        EXTRACTION_TEMPLATE
        .replace("[COMPANY_PLACEHOLDER]", company_label)
        .replace("{transcript}", content)
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=8096,
        system=EXTRACTION_SYSTEM,
        messages=[{"role": "user", "content": user_message}],
    )

    cost = calculate_cost(response.usage.input_tokens, response.usage.output_tokens)
    summary = response.content[0].text

    if verbose:
        print(f"  {response.usage.input_tokens:,} in / {response.usage.output_tokens:,} out | ${cost:.4f}")

    # Basic schema validation
    if "## OBSERVED" not in summary or "## INTERPRETED" not in summary:
        print(f"  WARNING: output missing expected section headers — review manually")

    return summary, cost


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_extraction(files=None, reset: bool = False, verbose: bool = True) -> None:
    os.makedirs(SUMMARIES_DIR, exist_ok=True)

    all_files = sorted(f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt"))
    target_files = files if files else all_files

    # Cost estimate before starting
    to_run = [f for f in target_files if reset or not os.path.exists(summary_path(f))]
    skipping = len(target_files) - len(to_run)

    if not to_run:
        print("All summaries already exist. Use --reset to re-extract.")
        return

    estimated = len(to_run) * 0.12
    print(f"\nExtracting {len(to_run)} transcript(s) (skipping {skipping} already done)")
    print(f"Estimated cost: ~${estimated:.2f} at ~$0.12/transcript")
    print(f"Model: {MODEL}")
    print()

    total_cost = 0.0

    for filename in to_run:
        print(f"[{filename}]")
        transcript_path = os.path.join(TRANSCRIPTS_DIR, filename)
        with open(transcript_path, "r", encoding="utf-8") as f:
            content = f.read()

        summary, cost = extract_transcript(filename, content, verbose=verbose)
        total_cost += cost

        out_path = summary_path(filename)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(summary)

        if verbose:
            print(f"  Saved: {os.path.basename(out_path)}")

    print(f"\n{'='*50}")
    print(f"Done. {len(to_run)} extracted | Total cost: ${total_cost:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file", default=None,
        help="Extract a single file (e.g. msft_q3_2026.txt). Use for testing before full run."
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Re-extract all transcripts even if summaries already exist"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-transcript token output"
    )
    args = parser.parse_args()

    files = [args.file] if args.file else None
    run_extraction(files=files, reset=args.reset, verbose=not args.quiet)
