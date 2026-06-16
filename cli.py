"""
Interactive chatbox for the earnings call analyzer.
Ask anything about the 32 earnings call transcripts.
"""

import os
import sys
from datetime import datetime, timezone
from workflow import run_analysis

sys.stdout.reconfigure(encoding="utf-8")

LOG_FILE = os.path.join(os.path.dirname(__file__), "session_log.md")

COMPANIES = "CRM, DDOG, HUBS, MSFT, NOW, SNOW, TEAM, WDAY"
QUARTERS = "Q2/Q3/Q4 FY2025 through Q1 FY2027 depending on company"

HELP_TEXT = f"""
Available data: {COMPANIES}
Coverage: {QUARTERS}

Example questions:
  - What are the market trends across these companies right now?
  - Which companies are seeing deal cycle acceleration vs elongation?
  - What AI revenue numbers did Microsoft and Salesforce report?
  - What did Datadog say about customer expansion in Q1 2026?
  - Which companies raised or cut full-year guidance and why?

Type 'quit' to exit.
"""


def log(question: str, answer: str, cost: float) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n---\n\n**{timestamp}** | Cost: ${cost:.4f}\n\n")
        f.write(f"**Q:** {question}\n\n")
        f.write(answer)
        f.write("\n")


def main():
    print("=" * 60)
    print("  Earnings Call Analyzer")
    print("=" * 60)
    print(HELP_TEXT)
    print(f"  Session log: session_log.md\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        if question.lower() in ("help", "?"):
            print(HELP_TEXT)
            continue

        print("\nAnalyzing...\n")
        try:
            def on_chunk(text):
                print(text, end="", flush=True)

            result = run_analysis(question, verbose=False, hybrid=True, stream_callback=on_chunk)
            print(f"\n\n[Cost: ${result['cost_usd']:.4f}]\n")
            log(question, result["answer"], result["cost_usd"])
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
