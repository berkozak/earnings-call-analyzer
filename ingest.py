"""
ingest.py - Pull real earnings call transcripts from Financial Modeling Prep API.

Free tier: 250 API calls/day — enough to pull the full manifest below in one run.
Sign up at: https://financialmodelingprep.com/developer/docs
Add FMP_API_KEY to your .env file.

Usage:
    python ingest.py              # fetch everything in MANIFEST not yet on disk
    python ingest.py --refresh    # re-fetch even if file already exists
"""

import os
import time
import argparse
import requests
from dotenv import load_dotenv

load_dotenv()
FMP_API_KEY = os.getenv("FMP_API_KEY")
TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "transcripts")

# ---------------------------------------------------------------------------
# Manifest: tickers + quarters to fetch
# Covers 4 recent quarters per company to enable trend analysis.
# Note: Notion (private), Intercom (private), Figma (private) are excluded —
# FMP only covers public companies.
# ---------------------------------------------------------------------------

MANIFEST = [
    # Microsoft
    {"ticker": "MSFT", "quarter": 2, "year": 2026},
    {"ticker": "MSFT", "quarter": 1, "year": 2026},
    {"ticker": "MSFT", "quarter": 4, "year": 2025},
    {"ticker": "MSFT", "quarter": 3, "year": 2025},
    # Salesforce
    {"ticker": "CRM", "quarter": 3, "year": 2026},
    {"ticker": "CRM", "quarter": 2, "year": 2026},
    {"ticker": "CRM", "quarter": 1, "year": 2026},
    {"ticker": "CRM", "quarter": 4, "year": 2025},
    # HubSpot
    {"ticker": "HUBS", "quarter": 3, "year": 2025},
    {"ticker": "HUBS", "quarter": 2, "year": 2025},
    {"ticker": "HUBS", "quarter": 1, "year": 2025},
    {"ticker": "HUBS", "quarter": 4, "year": 2024},
    # Atlassian
    {"ticker": "TEAM", "quarter": 1, "year": 2026},
    {"ticker": "TEAM", "quarter": 4, "year": 2025},
    {"ticker": "TEAM", "quarter": 3, "year": 2025},
    {"ticker": "TEAM", "quarter": 2, "year": 2025},
    # ServiceNow
    {"ticker": "NOW", "quarter": 3, "year": 2025},
    {"ticker": "NOW", "quarter": 2, "year": 2025},
    {"ticker": "NOW", "quarter": 1, "year": 2025},
    {"ticker": "NOW", "quarter": 4, "year": 2024},
    # Snowflake
    {"ticker": "SNOW", "quarter": 3, "year": 2025},
    {"ticker": "SNOW", "quarter": 2, "year": 2025},
    {"ticker": "SNOW", "quarter": 1, "year": 2025},
    {"ticker": "SNOW", "quarter": 4, "year": 2024},
    # Datadog
    {"ticker": "DDOG", "quarter": 3, "year": 2025},
    {"ticker": "DDOG", "quarter": 2, "year": 2025},
    {"ticker": "DDOG", "quarter": 1, "year": 2025},
    {"ticker": "DDOG", "quarter": 4, "year": 2024},
    # Workday
    {"ticker": "WDAY", "quarter": 3, "year": 2025},
    {"ticker": "WDAY", "quarter": 2, "year": 2025},
]


def filename_for(ticker: str, quarter: int, year: int) -> str:
    return f"{ticker.lower()}_q{quarter}_{year}.txt"


def fetch_transcript(ticker: str, quarter: int, year: int) -> str | None:
    url = (
        f"https://financialmodelingprep.com/api/v3/earning_call_transcript/{ticker}"
        f"?quarter={quarter}&year={year}&apikey={FMP_API_KEY}"
    )
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()

    if not data:
        return None

    entry = data[0]
    content = entry.get("content", "").strip()
    if not content:
        return None

    header = (
        f"{ticker} Earnings Call Transcript\n"
        f"Quarter: Q{quarter} {year}\n"
        f"Date: {entry.get('date', 'unknown')}\n"
        f"Source: Financial Modeling Prep\n"
        f"{'='*60}\n\n"
    )
    return header + content


def run(refresh: bool = False) -> None:
    if not FMP_API_KEY:
        print("ERROR: FMP_API_KEY not set in .env. Add it and re-run.")
        return

    fetched = skipped = failed = 0

    for entry in MANIFEST:
        ticker, quarter, year = entry["ticker"], entry["quarter"], entry["year"]
        fname = filename_for(ticker, quarter, year)
        fpath = os.path.join(TRANSCRIPTS_DIR, fname)

        if os.path.exists(fpath) and not refresh:
            print(f"  SKIP  {fname} (already on disk)")
            skipped += 1
            continue

        print(f"  FETCH {ticker} Q{quarter} {year} ...", end=" ", flush=True)
        try:
            content = fetch_transcript(ticker, quarter, year)
            if content:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"saved ({len(content):,} chars)")
                fetched += 1
            else:
                print("no transcript available (FMP returned empty)")
                failed += 1
        except requests.HTTPError as e:
            print(f"HTTP error: {e}")
            failed += 1
        except Exception as e:
            print(f"error: {e}")
            failed += 1

        # Polite rate limiting: FMP free tier is 250 calls/day, not per-second,
        # but a small delay avoids hammering the endpoint.
        time.sleep(0.3)

    print(f"\nDone. Fetched: {fetched} | Skipped: {skipped} | Failed: {failed}")
    print(f"Total transcripts on disk: {len([f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith('.txt')])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-fetch transcripts already on disk")
    args = parser.parse_args()
    run(refresh=args.refresh)
